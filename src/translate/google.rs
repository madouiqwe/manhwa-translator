//! Google Translate (free web endpoints, no API key) with automatic fallback
//! between endpoints and a keyless secondary service so a rate limit on one
//! endpoint (HTTP 429) does not fail the page.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde_json::Value;

use crate::net;
use crate::translate::{TranslateJob, Translator};
use crate::types::Lang;

/// Chrome-extension endpoint: accepts one `q` per segment and returns them in
/// order (`[[translation, detected], ...]` for auto source). It also sits on a
/// different rate-limit bucket than the `single` hosts, so it survives when
/// those answer 429.
const CLIENTS5_BASE: &str = "https://clients5.google.com/translate_a/t?client=dict-chrome-ex";

/// Classic `single` endpoints, tried when clients5 is unavailable. Both return
/// the same `[[[text, ...], ...]]` JSON shape.
const SINGLE_ENDPOINTS: &[&str] = &[
    "https://translate.googleapis.com/translate_a/single?client=gtx",
    "https://translate.google.com/translate_a/single?client=gtx",
];

/// How long a rate-limited endpoint is tried only after the healthy ones.
const COOLDOWN_SECS: u64 = 60;

/// Keep the multi-`q` GET URL comfortably below the usual 8 KB request-line
/// limit (encoded text is expanded by `urlencode`).
const CLIENTS5_URL_BUDGET: usize = 3500;

/// MyMemory caps `q` (documented as 500 bytes); leave margin for joins.
const MYMEMORY_CHUNK_BYTES: usize = 450;

pub struct GoogleTranslator {
    pub timeout_secs: u64,
    pub retries: u32,
}

impl Translator for GoogleTranslator {
    fn name(&self) -> &str {
        "google"
    }

    fn translate(&self, job: &TranslateJob) -> Result<Vec<String>> {
        let mut errors: Vec<String> = Vec::new();

        // 1. Chrome-extension endpoint with one `q` per segment: exact
        //    alignment, no newline splitting, separate rate-limit bucket.
        if job.items.iter().all(|t| !t.trim().is_empty()) {
            match self.batched_clients5(job) {
                Ok(out) => return Ok(out),
                Err(e) => {
                    log::warn!("google clients5 failed ({e}); trying single endpoint");
                    errors.push(format!("clients5: {e}"))
                }
            }
            // 2. Classic single endpoint, joined with newlines.
            match self.batched_single(job) {
                Ok(out) => return Ok(out),
                Err(e) => {
                    log::warn!("google single failed ({e}); falling back to MyMemory");
                    errors.push(format!("single: {e}"))
                }
            }
        }

        // 3. Independent keyless service (MyMemory).
        match self.mymemory_batch(job) {
            Ok(out) => {
                if !errors.is_empty() {
                    log::warn!(
                        "google endpoints failed ({}); MyMemory fallback used",
                        errors.join("; ")
                    );
                }
                return Ok(out);
            }
            Err(e) => errors.push(format!("mymemory: {e}")),
        }

        // 4. Last resort: per-segment single requests (handles pages with
        //    empty items or a segment that broke a batch).
        let mut out = Vec::with_capacity(job.items.len());
        for text in &job.items {
            if text.trim().is_empty() {
                out.push(String::new());
                continue;
            }
            match self.one(text, job.source, job.target) {
                Ok(translated) => out.push(translated),
                Err(e) => bail!("translation failed ({})", errors.join("; ") + &format!("; per-segment: {e}")),
            }
        }
        Ok(out)
    }
}

impl GoogleTranslator {
    fn batched_clients5(&self, job: &TranslateJob) -> Result<Vec<String>> {
        // After a 429, skip this endpoint for a while instead of spending a
        // request on it every page; the other routes take over meanwhile.
        if is_cooling(CLIENTS5_BASE) {
            bail!("cooling down after a rate limit");
        }
        let sl = job.source.iso();
        let tl = job.target.iso();
        let mut out = vec![String::new(); job.items.len()];
        let mut pending: Vec<(usize, String)> = Vec::new();
        let mut pending_len = 0usize;

        let flush = |pending: &mut Vec<(usize, String)>, out: &mut Vec<String>| -> Result<()> {
            if pending.is_empty() {
                return Ok(());
            }
            let translations = self.clients5_request(sl, tl, pending)?;
            for ((index, _), text) in pending.iter().zip(translations.into_iter()) {
                out[*index] = text;
            }
            pending.clear();
            Ok(())
        };

        for (index, item) in job.items.iter().enumerate() {
            if item.trim().is_empty() {
                continue;
            }
            let encoded = urlencode(item);
            let add = encoded.len() + 9; // "&q=" + payload
            if !pending.is_empty() && pending_len + add > CLIENTS5_URL_BUDGET {
                flush(&mut pending, &mut out)?;
                pending_len = 0;
            }
            pending_len += add;
            pending.push((index, encoded));
        }
        flush(&mut pending, &mut out)?;

        if out.iter().zip(job.items.iter()).any(|(t, src)| !src.trim().is_empty() && t.trim().is_empty()) {
            bail!("empty translation segment");
        }
        Ok(out)
    }

    fn clients5_request(&self, sl: &str, tl: &str, pending: &[(usize, String)]) -> Result<Vec<String>> {
        let mut url = format!("{CLIENTS5_BASE}&sl={sl}&tl={tl}");
        for (_, encoded) in pending {
            url.push_str("&q=");
            url.push_str(encoded);
        }
        let body = match net::get_text(&url, self.timeout_secs, 0) {
            Ok(body) => body,
            Err(e) => {
                if looks_rate_limited(&e.to_string()) {
                    cool_down(CLIENTS5_BASE);
                }
                return Err(e);
            }
        };
        if looks_rate_limited(&body) {
            cool_down(CLIENTS5_BASE);
            bail!("rate limited");
        }
        let translations = parse_clients5(&body)?;
        if translations.len() != pending.len() {
            bail!(
                "clients5 returned {} segments for {} inputs",
                translations.len(),
                pending.len()
            );
        }
        Ok(translations)
    }

    fn batched_single(&self, job: &TranslateJob) -> Result<Vec<String>> {
        let joined = job.items.join("\n");
        let translated = self.single_request(&joined, job.source, job.target)?;
        if translated.trim().is_empty() {
            bail!("empty batch translation");
        }
        let parts: Vec<String> = translated.split('\n').map(|s| s.to_string()).collect();
        if parts.len() != job.items.len() {
            bail!("batch line count mismatch");
        }
        Ok(parts)
    }

    fn single_request(&self, text: &str, source: Lang, target: Lang) -> Result<String> {
        let q = urlencode(text);
        let mut last = String::new();
        for endpoint in ordered_single_endpoints() {
            let url = format!("{endpoint}&sl={}&tl={}&dt=t&q={}", source.iso(), target.iso(), q);
            match net::get_text(&url, self.timeout_secs, 0) {
                Ok(body) => {
                    if looks_rate_limited(&body) {
                        cool_down(endpoint);
                        last = format!("{endpoint}: rate limited");
                        continue;
                    }
                    match parse_single(&body) {
                        Ok(translated) => return Ok(translated),
                        Err(e) => last = format!("{endpoint}: {e}"),
                    }
                }
                Err(e) => {
                    if looks_rate_limited(&e.to_string()) {
                        cool_down(endpoint);
                    }
                    last = format!("{endpoint}: {e}");
                }
            }
        }
        bail!("all single endpoints failed: {last}")
    }

    fn one(&self, text: &str, source: Lang, target: Lang) -> Result<String> {
        let translated = self.single_request(text, source, target)?;
        if translated.trim().is_empty() {
            // Never silently hand back the source text as its own
            // "translation": that drew English into Arabic bubbles and
            // reported success. Fail loudly so the caller warns and
            // keeps the original lettering.
            bail!("empty translation for segment");
        }
        Ok(translated)
    }

    fn mymemory_batch(&self, job: &TranslateJob) -> Result<Vec<String>> {
        let mut out = vec![String::new(); job.items.len()];
        for chunk in chunk_indices(&job.items, MYMEMORY_CHUNK_BYTES) {
            if chunk.len() == 1 && job.items[chunk[0]].trim().is_empty() {
                continue;
            }
            let items: Vec<&str> = chunk.iter().map(|&i| job.items[i].as_str()).collect();
            let translated = self.mymemory_chunk(&items, job.source, job.target)?;
            for (slot, text) in chunk.into_iter().zip(translated) {
                out[slot] = text;
            }
        }
        Ok(out)
    }

    fn mymemory_chunk(&self, items: &[&str], source: Lang, target: Lang) -> Result<Vec<String>> {
        let joined = items.join("\n");
        if let Ok(translated) = self.mymemory_request(&joined, source, target) {
            let parts: Vec<String> = translated.split('\n').map(|s| s.trim().to_string()).collect();
            if parts.len() == items.len() && parts.iter().all(|p| !p.is_empty()) {
                return Ok(parts);
            }
        }
        // The service mangled the line breaks: translate each item on its own.
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(self.mymemory_text(item, source, target)?);
        }
        Ok(out)
    }

    fn mymemory_text(&self, text: &str, source: Lang, target: Lang) -> Result<String> {
        let mut parts: Vec<String> = Vec::new();
        let mut current = String::new();
        for word in text.split_whitespace() {
            let add = if current.is_empty() { word.len() } else { word.len() + 1 };
            if !current.is_empty() && current.len() + add > MYMEMORY_CHUNK_BYTES {
                parts.push(std::mem::take(&mut current));
            }
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(word);
        }
        if !current.is_empty() {
            parts.push(current);
        }
        let mut out = Vec::with_capacity(parts.len());
        for part in parts {
            out.push(self.mymemory_request(&part, source, target)?);
        }
        Ok(out.join(" "))
    }

    fn mymemory_request(&self, text: &str, source: Lang, target: Lang) -> Result<String> {
        if text.len() > 500 {
            bail!("text exceeds MyMemory's per-request limit");
        }
        let src = if source == Lang::Auto { "autodetect" } else { source.iso() };
        let url = format!(
            "https://api.mymemory.translated.net/get?q={}&langpair={}|{}",
            urlencode(text),
            src,
            target.iso()
        );
        let body = net::get_text(&url, self.timeout_secs, 1)?;
        let v: Value = serde_json::from_str(&body)
            .with_context(|| format!("unexpected MyMemory response: {}", preview(&body)))?;
        let status = match v.get("responseStatus") {
            Some(Value::Number(n)) => n.as_u64().unwrap_or(0),
            Some(Value::String(s)) => s.parse().unwrap_or(0),
            _ => 0,
        };
        if status != 200 {
            let details = v.get("responseDetails").and_then(|d| d.as_str()).unwrap_or("");
            bail!("MyMemory status {status}: {details}");
        }
        let translated = v
            .get("responseData")
            .and_then(|d| d.get("translatedText"))
            .and_then(|t| t.as_str())
            .context("MyMemory response has no translatedText")?;
        if translated.trim().is_empty() {
            bail!("empty MyMemory translation");
        }
        Ok(translated.to_string())
    }
}

fn preview(body: &str) -> String {
    body.chars().take(200).collect()
}

fn looks_rate_limited(text: &str) -> bool {
    text.contains(" 429")
        || text.contains("429 Too")
        || text.contains("/sorry/")
        || text.contains("Sorry...")
        || text.contains("unusual traffic")
}

fn cooldowns() -> &'static Mutex<HashMap<&'static str, Instant>> {
    static MAP: OnceLock<Mutex<HashMap<&'static str, Instant>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cool_down(endpoint: &'static str) {
    if let Ok(mut map) = cooldowns().lock() {
        map.insert(endpoint, Instant::now() + Duration::from_secs(COOLDOWN_SECS));
    }
}

fn is_cooling(endpoint: &'static str) -> bool {
    cooldowns()
        .lock()
        .ok()
        .and_then(|map| map.get(endpoint).copied())
        .map(|until| until > Instant::now())
        .unwrap_or(false)
}

fn ordered_single_endpoints() -> Vec<&'static str> {
    let mut endpoints = SINGLE_ENDPOINTS.to_vec();
    endpoints.sort_by_key(|e| is_cooling(e));
    endpoints
}

/// Parses the clients5 response. With an auto source each segment is
/// `[translation, detectedLanguage]`; with an explicit source it is a plain
/// string. Both shapes are accepted.
fn parse_clients5(body: &str) -> Result<Vec<String>> {
    let v: Value = serde_json::from_str(body)
        .with_context(|| format!("unexpected Google response: {}", preview(body)))?;
    let array = v.as_array().context("Google response is not an array")?;
    let mut out = Vec::with_capacity(array.len());
    for entry in array {
        match entry {
            Value::Array(pair) => {
                let text = pair.first().and_then(|t| t.as_str()).unwrap_or("");
                out.push(text.to_string());
            }
            Value::String(text) => out.push(text.clone()),
            _ => bail!("unexpected Google segment"),
        }
    }
    Ok(out)
}

fn parse_single(body: &str) -> Result<String> {
    let v: Value = serde_json::from_str(body)
        .with_context(|| format!("unexpected Google response: {}", preview(body)))?;
    let segments = v
        .get(0)
        .and_then(|s| s.as_array())
        .context("Google response has no translation segments")?;
    let mut translated = String::new();
    for seg in segments {
        if let Some(t) = seg.get(0).and_then(|t| t.as_str()) {
            translated.push_str(t);
        }
    }
    Ok(translated)
}

/// Groups item indices into chunks whose joined UTF-8 length stays within
/// `limit` (newline included). Empty items always stand alone.
fn chunk_indices(items: &[String], limit: usize) -> Vec<Vec<usize>> {
    let mut chunks: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut used = 0usize;
    for (index, item) in items.iter().enumerate() {
        if item.trim().is_empty() {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
                used = 0;
            }
            chunks.push(vec![index]);
            continue;
        }
        let len = item.len();
        if !current.is_empty() && used + 1 + len > limit {
            chunks.push(std::mem::take(&mut current));
            used = 0;
        }
        current.push(index);
        used += len + if current.len() > 1 { 1 } else { 0 };
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

pub fn urlencode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_unicode_and_spaces() {
        assert_eq!(urlencode("a b"), "a%20b");
        assert_eq!(urlencode("مرحبا"), "%D9%85%D8%B1%D8%AD%D8%A8%D8%A7");
        assert_eq!(urlencode("100%"), "100%25");
    }

    #[test]
    fn parses_clients5_auto_shape() {
        let body = r#"[["مرحبا بالعالم","en"],["كيف حالك","en"]]"#;
        let out = parse_clients5(body).unwrap();
        assert_eq!(out, vec!["مرحبا بالعالم", "كيف حالك"]);
    }

    #[test]
    fn parses_clients5_explicit_shape() {
        let body = r#"["مرحبا بالعالم","عالم"]"#;
        let out = parse_clients5(body).unwrap();
        assert_eq!(out, vec!["مرحبا بالعالم", "عالم"]);
    }

    #[test]
    fn parses_single_shape() {
        let body = r#"[[["مرحبا","hello",null,null,1],[" بالعالم"," world",null,null,1]],null,"en"]"#;
        assert_eq!(parse_single(body).unwrap(), "مرحبا بالعالم");
    }

    #[test]
    fn rejects_html_instead_of_json() {
        let body = "<html><head><title>Sorry...</title></head></html>";
        assert!(parse_clients5(body).is_err());
        assert!(looks_rate_limited(body));
    }

    #[test]
    fn chunks_respect_byte_limit_and_preserve_order() {
        let items = vec![
            "aaaa".to_string(),
            "bbbb".to_string(),
            "".to_string(),
            "cccc".to_string(),
        ];
        // "aaaa" + "\n" + "bbbb" = 9 bytes fits; cccc must start a new chunk.
        let chunks = chunk_indices(&items, 9);
        assert_eq!(chunks, vec![vec![0, 1], vec![2], vec![3]]);
    }

    #[test]
    fn chunk_holds_long_item_alone() {
        let items = vec!["a".repeat(20), "b".to_string()];
        let chunks = chunk_indices(&items, 10);
        assert_eq!(chunks, vec![vec![0], vec![1]]);
    }

    /// Manual check against the live endpoints; run with `--ignored`.
    #[test]
    #[ignore]
    fn live_google_fallback_translates() {
        let t = GoogleTranslator {
            timeout_secs: 20,
            retries: 0,
        };
        let job = TranslateJob {
            source: Lang::Auto,
            target: Lang::Ar,
            items: vec![
                "Hello world".to_string(),
                "How are you?".to_string(),
                "안녕하세요 세계".to_string(),
            ],
            context: None,
        };
        let out = t.translate(&job).unwrap();
        println!("live translation: {out:?}");
        assert_eq!(out.len(), 3);
        assert!(out.iter().all(|s| !s.trim().is_empty()));
    }
}
