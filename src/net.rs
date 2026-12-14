//! Thin HTTP helpers with retry/backoff, shared by OCR and translation
//! backends. Kept blocking: the pipeline is CPU-bound per page and every
//! caller runs on its own worker thread.

use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::de::DeserializeOwned;
use serde::Serialize;

fn client(timeout_secs: u64) -> Result<reqwest::blocking::Client> {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(timeout_secs.max(1)))
        .user_agent(concat!("manhwa-translator/", env!("CARGO_PKG_VERSION")))
        .build()
        .context("cannot build HTTP client")
}

fn backoff(attempt: u32) {
    let ms = 400u64 * 2u64.pow(attempt.min(4));
    std::thread::sleep(Duration::from_millis(ms));
}

fn brief(body: &str) -> String {
    let t = body.trim().replace('\n', " ");
    t.chars().take(400).collect()
}

/// Quota exhaustion and bad credentials never heal by retrying; fail fast so
/// callers can fall back to another engine immediately.
fn is_fatal_quota_or_auth(status: u16, body: &str) -> bool {
    (status == 401 || status == 403 || status == 429)
        && [
            "insufficient_quota",
            "credit_balance_exhausted",
            "invalid_api_key",
            "incorrect api key",
            "invalid x-api-key",
        ]
        .iter()
        .any(|marker| body.contains(marker))
}

pub fn post_json<B, R>(
    url: &str,
    bearer: Option<&str>,
    body: &B,
    timeout_secs: u64,
    retries: u32,
) -> Result<R>
where
    B: Serialize + ?Sized,
    R: DeserializeOwned,
{
    let c = client(timeout_secs)?;
    let mut last = String::new();
    for attempt in 0..=retries {
        let mut req = c.post(url).json(body);
        if let Some(token) = bearer {
            req = req.bearer_auth(token);
        }
        match req.send() {
            Ok(resp) => {
                let status = resp.status();
                let text = resp.text().unwrap_or_default();
                if status.is_success() {
                    return serde_json::from_str(&text)
                        .with_context(|| format!("invalid JSON from {url}: {}", brief(&text)));
                }
                last = format!("HTTP {status}: {}", brief(&text));
                if is_fatal_quota_or_auth(status.as_u16(), &text) {
                    bail!("{url} -> {last}");
                }
                if !(status.as_u16() == 429 || status.is_server_error()) {
                    bail!("{url} -> {last}");
                }
            }
            Err(e) => last = e.to_string(),
        }
        if attempt < retries {
            backoff(attempt);
        }
    }
    bail!("{url} failed after {} attempts: {last}", retries + 1)
}

pub fn post_form<R>(
    url: &str,
    bearer: Option<&str>,
    form: &[(String, String)],
    timeout_secs: u64,
    retries: u32,
) -> Result<R>
where
    R: DeserializeOwned,
{
    let c = client(timeout_secs)?;
    let mut last = String::new();
    for attempt in 0..=retries {
        let mut req = c.post(url).form(form);
        if let Some(token) = bearer {
            req = req.bearer_auth(token);
        }
        match req.send() {
            Ok(resp) => {
                let status = resp.status();
                let text = resp.text().unwrap_or_default();
                if status.is_success() {
                    return serde_json::from_str(&text)
                        .with_context(|| format!("invalid JSON from {url}: {}", brief(&text)));
                }
                last = format!("HTTP {status}: {}", brief(&text));
                if !(status.as_u16() == 429 || status.is_server_error()) {
                    bail!("{url} -> {last}");
                }
            }
            Err(e) => last = e.to_string(),
        }
        if attempt < retries {
            backoff(attempt);
        }
    }
    bail!("{url} failed after {} attempts: {last}", retries + 1)
}

pub fn get_text(url: &str, timeout_secs: u64, retries: u32) -> Result<String> {
    let c = client(timeout_secs)?;
    let mut last = String::new();
    for attempt in 0..=retries {
        match c.get(url).send() {
            Ok(resp) => {
                let status = resp.status();
                let text = resp.text().unwrap_or_default();
                if status.is_success() {
                    return Ok(text);
                }
                last = format!("HTTP {status}: {}", brief(&text));
                if !(status.as_u16() == 429 || status.is_server_error()) {
                    bail!("{url} -> {last}");
                }
            }
            Err(e) => last = e.to_string(),
        }
        if attempt < retries {
            backoff(attempt);
        }
    }
    bail!("{url} failed after {} attempts: {last}", retries + 1)
}

pub fn get_bytes(url: &str, timeout_secs: u64, retries: u32) -> Result<Vec<u8>> {
    let c = client(timeout_secs)?;
    let mut last = String::new();
    for attempt in 0..=retries {
        match c.get(url).send() {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    return resp.bytes().map(|b| b.to_vec()).map_err(Into::into);
                }
                last = format!("HTTP {status}");
                if !(status.as_u16() == 429 || status.is_server_error()) {
                    bail!("{url} -> {last}");
                }
            }
            Err(e) => last = e.to_string(),
        }
        if attempt < retries {
            backoff(attempt);
        }
    }
    bail!("{url} failed after {} attempts: {last}", retries + 1)
}
