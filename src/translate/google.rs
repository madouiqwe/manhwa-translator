//! Google Translate (free web endpoint). No API key, ~100 ms per segment.

use anyhow::{bail, Context, Result};
use serde_json::Value;

use crate::net;
use crate::translate::{TranslateJob, Translator};

pub struct GoogleTranslator {
    pub timeout_secs: u64,
    pub retries: u32,
}

impl Translator for GoogleTranslator {
    fn name(&self) -> &str {
        "google"
    }

    fn translate(&self, job: &TranslateJob) -> Result<Vec<String>> {
        // One batched request per chunk when the endpoint preserves line
        // breaks (it normally does); falls back to per-segment requests.
        if job.items.iter().all(|t| !t.trim().is_empty()) {
            if let Ok(out) = self.batched(job) {
                if out.len() == job.items.len() {
                    return Ok(out);
                }
            }
        }
        let mut out = Vec::with_capacity(job.items.len());
        for text in &job.items {
            if text.trim().is_empty() {
                out.push(String::new());
                continue;
            }
            out.push(self.one(text, job.source, job.target)?);
        }
        Ok(out)
    }
}

impl GoogleTranslator {
    fn batched(&self, job: &TranslateJob) -> Result<Vec<String>> {
        let joined = job.items.join("\n");
        let translated = self.request(&joined, job.source, job.target)?;
        if translated.trim().is_empty() {
            bail!("empty batch translation");
        }
        let parts: Vec<String> = translated.split('\n').map(|s| s.to_string()).collect();
        if parts.len() != job.items.len() {
            bail!("batch line count mismatch");
        }
        Ok(parts)
    }

    fn one(&self, text: &str, source: crate::types::Lang, target: crate::types::Lang) -> Result<String> {
        let translated = self.request(text, source, target)?;
        if translated.trim().is_empty() {
            // Fall back to the source so a page never ends up blank.
            return Ok(text.to_string());
        }
        Ok(translated)
    }

    fn request(&self, text: &str, source: crate::types::Lang, target: crate::types::Lang) -> Result<String> {
        let url = format!(
            "https://translate.googleapis.com/translate_a/single?client=gtx&sl={}&tl={}&dt=t&q={}",
            source.iso(),
            target.iso(),
            urlencode(text)
        );
        let body = net::get_text(&url, self.timeout_secs, self.retries)?;
        let v: Value = serde_json::from_str(&body)
            .with_context(|| format!("unexpected Google response: {}", body.chars().take(200).collect::<String>()))?;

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
}
