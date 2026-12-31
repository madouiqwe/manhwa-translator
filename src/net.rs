//! Thin HTTP helpers with retry/backoff, shared by OCR and translation
//! backends. Kept blocking: the pipeline is CPU-bound per page and every
//! caller runs on its own worker thread.

use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::de::DeserializeOwned;
use serde::Serialize;

/// Shared client: its connection pool keeps the TLS session to the translation
/// endpoint alive between pages. Building a fresh client per page forced a TCP
/// and TLS handshake every time (hundreds of milliseconds on mobile).
fn client() -> Result<&'static reqwest::blocking::Client> {
    static CLIENT: OnceLock<reqwest::blocking::Client> = OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c);
    }
    let built = reqwest::blocking::Client::builder()
        .user_agent(concat!("manhwa-translator/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .pool_idle_timeout(Duration::from_secs(90))
        .build()
        .context("cannot build HTTP client")?;
    let _ = CLIENT.set(built);
    CLIENT.get().context("cannot build HTTP client")
}

fn backoff(attempt: u32) {
    let ms = 400u64 * 2u64.pow(attempt.min(4));
    std::thread::sleep(Duration::from_millis(ms));
}

fn brief(body: &str, secrets: &[&str]) -> String {
    let mut t = body.trim().replace('\n', " ");
    for secret in secrets {
        if !secret.is_empty() {
            t = t.replace(secret, "<redacted>");
        }
    }
    t.chars().take(400).collect()
}

/// Origin-only form of a URL for error messages. Query strings carry the
/// text being translated (Google/MyMemory `q=...`) and sometimes keys, and
/// userinfo/path segments can carry credentials too, so none of them are
/// ever echoed into logs or exception messages.
pub fn redact_url(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return "<redacted-url>".to_string();
    };
    let authority_end = rest
        .find(['/', '?', '#'])
        .unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    if scheme.is_empty() || host_port.is_empty() {
        return "<redacted-url>".to_string();
    }
    format!("{}://{host_port}/…", scheme.to_ascii_lowercase())
}

fn url_parts(url: &str) -> Option<(String, String)> {
    let (scheme, rest) = url.split_once("://")?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(stripped) = host_port.strip_prefix('[') {
        stripped.split(']').next().unwrap_or(stripped)
    } else {
        host_port.split(':').next().unwrap_or(host_port)
    };
    Some((scheme.to_ascii_lowercase(), host.to_ascii_lowercase()))
}

fn is_loopback_host(host: &str) -> bool {
    host == "localhost"
        || host.ends_with(".localhost")
        || host == "::1"
        || host
            .parse::<std::net::Ipv4Addr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false)
}

/// An endpoint that will receive an API key must be HTTPS, except for a
/// loopback service on the same machine (Ollama, self-hosted LibreTranslate).
pub fn ensure_secure_endpoint(url: &str, has_secret: bool) -> Result<()> {
    if !has_secret {
        return Ok(());
    }
    match url_parts(url) {
        Some((scheme, _)) if scheme == "https" => Ok(()),
        Some((scheme, host)) if scheme == "http" && is_loopback_host(&host) => Ok(()),
        _ => bail!(
            "refusing to send an API key to {}: use https:// (http:// is only allowed for localhost)",
            redact_url(url)
        ),
    }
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
    ensure_secure_endpoint(url, bearer.map(|t| !t.is_empty()).unwrap_or(false))?;
    let safe_url = redact_url(url);
    let secrets: Vec<&str> = bearer.into_iter().collect();
    let c = client()?;
    let timeout = Duration::from_secs(timeout_secs.max(1));
    let mut last = String::new();
    for attempt in 0..=retries {
        let mut req = c.post(url).timeout(timeout).json(body);
        if let Some(token) = bearer {
            req = req.bearer_auth(token);
        }
        match req.send() {
            Ok(resp) => {
                let status = resp.status();
                let text = resp.text().unwrap_or_default();
                if status.is_success() {
                    return serde_json::from_str(&text)
                        .with_context(|| format!("invalid JSON from {safe_url}: {}", brief(&text, &secrets)));
                }
                last = format!("HTTP {status}: {}", brief(&text, &secrets));
                if is_fatal_quota_or_auth(status.as_u16(), &text) {
                    bail!("{safe_url} -> {last}");
                }
                if !(status.as_u16() == 429 || status.is_server_error()) {
                    bail!("{safe_url} -> {last}");
                }
            }
            Err(e) => last = e.without_url().to_string(),
        }
        if attempt < retries {
            backoff(attempt);
        }
    }
    bail!("{safe_url} failed after {} attempts: {last}", retries + 1)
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
    let mut secrets: Vec<&str> = bearer.into_iter().collect();
    for (key, value) in form {
        let key = key.to_ascii_lowercase();
        if ["auth_key", "api_key", "apikey", "token", "password", "secret"]
            .iter()
            .any(|marker| key.contains(marker))
        {
            secrets.push(value.as_str());
        }
    }
    ensure_secure_endpoint(url, secrets.iter().any(|s| !s.is_empty()))?;
    let safe_url = redact_url(url);
    let c = client()?;
    let timeout = Duration::from_secs(timeout_secs.max(1));
    let mut last = String::new();
    for attempt in 0..=retries {
        let mut req = c.post(url).timeout(timeout).form(form);
        if let Some(token) = bearer {
            req = req.bearer_auth(token);
        }
        match req.send() {
            Ok(resp) => {
                let status = resp.status();
                let text = resp.text().unwrap_or_default();
                if status.is_success() {
                    return serde_json::from_str(&text)
                        .with_context(|| format!("invalid JSON from {safe_url}: {}", brief(&text, &secrets)));
                }
                last = format!("HTTP {status}: {}", brief(&text, &secrets));
                if !(status.as_u16() == 429 || status.is_server_error()) {
                    bail!("{safe_url} -> {last}");
                }
            }
            Err(e) => last = e.without_url().to_string(),
        }
        if attempt < retries {
            backoff(attempt);
        }
    }
    bail!("{safe_url} failed after {} attempts: {last}", retries + 1)
}

pub fn get_text(url: &str, timeout_secs: u64, retries: u32) -> Result<String> {
    let safe_url = redact_url(url);
    let secrets: Vec<&str> = Vec::new();
    let c = client()?;
    let timeout = Duration::from_secs(timeout_secs.max(1));
    let mut last = String::new();
    for attempt in 0..=retries {
        match c.get(url).timeout(timeout).send() {
            Ok(resp) => {
                let status = resp.status();
                let text = resp.text().unwrap_or_default();
                if status.is_success() {
                    return Ok(text);
                }
                last = format!("HTTP {status}: {}", brief(&text, &secrets));
                if !(status.as_u16() == 429 || status.is_server_error()) {
                    bail!("{safe_url} -> {last}");
                }
            }
            Err(e) => last = e.without_url().to_string(),
        }
        if attempt < retries {
            backoff(attempt);
        }
    }
    bail!("{safe_url} failed after {} attempts: {last}", retries + 1)
}

pub fn get_bytes(url: &str, timeout_secs: u64, retries: u32) -> Result<Vec<u8>> {
    let safe_url = redact_url(url);
    let c = client()?;
    let timeout = Duration::from_secs(timeout_secs.max(1));
    let mut last = String::new();
    for attempt in 0..=retries {
        match c.get(url).timeout(timeout).send() {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    return resp.bytes().map(|b| b.to_vec()).map_err(|e| anyhow::anyhow!(e.without_url()));
                }
                last = format!("HTTP {status}");
                if !(status.as_u16() == 429 || status.is_server_error()) {
                    bail!("{safe_url} -> {last}");
                }
            }
            Err(e) => last = e.without_url().to_string(),
        }
        if attempt < retries {
            backoff(attempt);
        }
    }
    bail!("{safe_url} failed after {} attempts: {last}", retries + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_are_redacted_to_origin_only() {
        assert_eq!(
            redact_url("https://translate.googleapis.com/translate_a/single?client=gtx&q=secret+text"),
            "https://translate.googleapis.com/…"
        );
        assert_eq!(
            redact_url("https://user:pass@api.example.com:8443/v1/chat?api_key=abc#frag"),
            "https://api.example.com:8443/…"
        );
        assert_eq!(redact_url("not a url with secret"), "<redacted-url>");
        assert!(!redact_url("https://api.mymemory.translated.net/get?q=hello")
            .contains("hello"));
    }

    #[test]
    fn secret_endpoints_require_https_except_loopback() {
        assert!(ensure_secure_endpoint("https://api.openai.com/v1", true).is_ok());
        assert!(ensure_secure_endpoint("http://localhost:11434/v1", true).is_ok());
        assert!(ensure_secure_endpoint("http://127.0.0.1:5000", true).is_ok());
        assert!(ensure_secure_endpoint("http://[::1]:5000", true).is_ok());
        assert!(ensure_secure_endpoint("http://api.example.com/v1", true).is_err());
        assert!(ensure_secure_endpoint("http://192.168.1.10:5000", true).is_err());
        assert!(ensure_secure_endpoint("ftp://api.example.com", true).is_err());
        // Keyless endpoints are untouched (self-hosted LAN services).
        assert!(ensure_secure_endpoint("http://192.168.1.10:5000", false).is_ok());
    }

    #[test]
    fn brief_redacts_secrets_from_bodies() {
        let out = brief("error: key sk-secret123 rejected", &["sk-secret123"]);
        assert!(!out.contains("sk-secret123"), "{out}");
        assert!(out.contains("<redacted>"), "{out}");
    }
}
