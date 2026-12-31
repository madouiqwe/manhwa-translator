//! Translation backends.
//!
//! * `google`  — free endpoint, no key, lowest latency (default on Android);
//! * `deepl`   — highest quality for European/Korean/Japanese pairs;
//! * `libre`   — self-hosted / privacy friendly;
//! * `openai`  — any OpenAI-compatible chat endpoint (OpenAI, Groq, Ollama…),
//!               the only backend that understands glossaries and context well;
//! * `none`    — pass-through.

use std::collections::BTreeMap;

use anyhow::{bail, Result};

use crate::config::{TranslateBackend, TranslateConfig};
use crate::net;
use crate::types::Lang;

pub mod cache;
pub mod deepl;
pub mod google;
pub mod libre;
pub mod openai;

#[derive(Debug, Clone)]
pub struct TranslateJob {
    pub source: Lang,
    pub target: Lang,
    pub items: Vec<String>,
    /// Optional context (previous lines, chapter title, style notes) used by
    /// prompt-driven backends.
    pub context: Option<String>,
}

pub trait Translator: Send + Sync {
    fn name(&self) -> &str;
    /// Whether the backend actually reads `TranslateJob::context` (the
    /// page's dialogue) instead of translating each segment in isolation.
    /// Only prompt-driven backends do; the pipeline falls back to
    /// context-free per-segment requests if a contextual request fails.
    fn supports_context(&self) -> bool {
        false
    }
    /// Translate every item, preserving order and count.
    fn translate(&self, job: &TranslateJob) -> Result<Vec<String>>;
}

pub struct Passthrough;

impl Translator for Passthrough {
    fn name(&self) -> &str {
        "none"
    }

    fn translate(&self, job: &TranslateJob) -> Result<Vec<String>> {
        Ok(job.items.clone())
    }
}

pub fn build(cfg: &TranslateConfig) -> Result<Box<dyn Translator>> {
    Ok(match cfg.backend {
        TranslateBackend::None => Box::new(Passthrough),
        TranslateBackend::Google => Box::new(google::GoogleTranslator {
            timeout_secs: cfg.timeout_secs,
            retries: cfg.retries,
        }),
        TranslateBackend::Deepl => Box::new(deepl::DeepLTranslator {
            api_key: cfg
                .deepl_api_key
                .clone()
                .or_else(|| std::env::var("DEEPL_API_KEY").ok())
                .ok_or_else(|| {
                    anyhow::anyhow!("DeepL needs an API key: set DEEPL_API_KEY or translate.deepl_api_key")
                })?,
            pro: cfg.deepl_pro,
            timeout_secs: cfg.timeout_secs,
            retries: cfg.retries,
        }),
        TranslateBackend::Libre => {
            let (endpoint, api_key) = resolve_endpoint_and_key(
                cfg.libre_endpoint.clone(),
                "http://localhost:5000",
                nonempty_env("LIBRE_ENDPOINT"),
                cfg.libre_api_key.clone(),
                nonempty_env("LIBRE_API_KEY"),
            );
            net::ensure_secure_endpoint(&endpoint, api_key.is_some())?;
            Box::new(libre::LibreTranslator {
                endpoint,
                api_key,
                timeout_secs: cfg.timeout_secs,
                retries: cfg.retries,
            })
        }
        TranslateBackend::Openai => {
            let (base_url, api_key) = resolve_endpoint_and_key(
                Some(cfg.openai_base_url.clone()),
                "https://api.openai.com/v1",
                nonempty_env("OPENAI_BASE_URL"),
                cfg.openai_api_key.clone(),
                nonempty_env("OPENAI_API_KEY"),
            );
            net::ensure_secure_endpoint(&base_url, api_key.is_some())?;
            Box::new(openai::OpenAiTranslator {
                base_url,
                api_key,
                model: std::env::var("OPENAI_MODEL")
                    .unwrap_or_else(|_| cfg.openai_model.clone()),
                temperature: cfg.temperature,
                glossary: cfg.glossary.clone(),
                style_prompt: cfg.style_prompt.clone(),
                timeout_secs: cfg.timeout_secs,
                retries: cfg.retries,
            })
        }
    })
}

fn nonempty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// Pair an endpoint with the key that belongs to it.
///
/// The endpoint and its key must come from the same source: previously an
/// `OPENAI_BASE_URL` from the environment silently received the API key
/// from the config file, sending a credential to an unintended host. So an
/// environment endpoint only ever pairs with the environment key, while a
/// config endpoint pairs with the config key (falling back to the
/// environment key, the documented way to keep the key out of the file).
fn resolve_endpoint_and_key(
    config_endpoint: Option<String>,
    default_endpoint: &str,
    env_endpoint: Option<String>,
    config_key: Option<String>,
    env_key: Option<String>,
) -> (String, Option<String>) {
    let clean = |key: Option<String>| key.filter(|k| !k.trim().is_empty());
    if let Some(endpoint) = env_endpoint {
        (endpoint, clean(env_key))
    } else {
        (
            config_endpoint.unwrap_or_else(|| default_endpoint.to_string()),
            clean(config_key).or_else(|| clean(env_key)),
        )
    }
}

/// Apply the glossary as literal replacements, so names stay identical even
/// with backends that ignore the glossary (Google, DeepL without a glossary
/// id, LibreTranslate). `Rowoon` in the config therefore always renders as
/// the configured Arabic form, in every bubble, instead of whatever
/// transliteration the provider improvised this time.
///
/// Matching rules:
/// * case-insensitive and Unicode-safe (a name next to `İ` cannot panic);
/// * longest source term wins, so `Rowoon Breck` beats `Rowoon`;
/// * one simultaneous pass: inserted targets are never re-scanned, so
///   glossary entries cannot cascade into each other;
/// * ASCII terms need a non-ASCII-alphanumeric boundary, which still allows
///   an Arabic conjunction glued to the name (`وBreck` -> `وبريك`) and
///   drops an English possessive when the target is non-Latin
///   (`Rowoon's sword` -> `راوون sword`, no stray `'s` breaking Bidi);
/// * non-ASCII terms (e.g. a wrong Arabic transliteration variant the user
///   maps to the canonical form, `روون` -> `راوون`) match anywhere, so
///   attached Arabic prefixes keep working (`وروون` -> `وراوون`).
pub fn apply_glossary(text: &str, glossary: &BTreeMap<String, String>) -> String {
    let mut entries: Vec<(&str, &str)> = glossary
        .iter()
        .map(|(source, target)| (source.trim(), target.as_str()))
        .filter(|(source, _)| !source.is_empty())
        .collect();
    if entries.is_empty() || text.is_empty() {
        return text.to_string();
    }
    entries.sort_by(|a, b| {
        b.0.chars()
            .count()
            .cmp(&a.0.chars().count())
            .then_with(|| a.0.cmp(b.0))
    });

    let positions: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < positions.len() {
        let ch = positions[i].1;
        let prev = if i == 0 { None } else { Some(positions[i - 1].1) };
        let mut replaced = false;
        for (source, target) in &entries {
            let Some(consumed) = match_glossary_term(&positions, i, source, target, prev) else {
                continue;
            };
            out.push_str(target);
            i += consumed;
            replaced = true;
            break;
        }
        if !replaced {
            out.push(ch);
            i += 1;
        }
    }
    out
}

/// If `source` matches at char position `start`, return how many chars of
/// the text it consumes (including a dropped English possessive).
fn match_glossary_term(
    positions: &[(usize, char)],
    start: usize,
    source: &str,
    target: &str,
    prev: Option<char>,
) -> Option<usize> {
    let source_chars: Vec<char> = source.chars().collect();
    if start + source_chars.len() > positions.len() {
        return None;
    }
    for (offset, expected) in source_chars.iter().enumerate() {
        let actual = positions[start + offset].1;
        if actual != *expected
            && !actual
                .to_lowercase()
                .eq(expected.to_lowercase())
        {
            return None;
        }
    }
    let ascii_term = source_chars
        .iter()
        .all(|c| c.is_ascii_alphanumeric() || *c == ' ' || *c == '-' || *c == '\'');
    if ascii_term {
        if prev.map(|c| c.is_ascii_alphanumeric()).unwrap_or(false) {
            return None;
        }
        let mut consumed = source_chars.len();
        let after = |n: usize| positions.get(start + n).map(|(_, c)| *c);
        // Drop `'s` / `’s` when the replacement is non-Latin: keeping it
        // would strand Latin punctuation inside the Arabic run. A Latin
        // target keeps its possessive (`Rowoon's` -> `Rowan's` would lose
        // meaning, so only the boundary check below applies then).
        let target_is_non_latin = target
            .chars()
            .any(|c| c.is_alphabetic() && !c.is_ascii());
        if target_is_non_latin
            && matches!(after(consumed), Some('\'') | Some('\u{2019}'))
            && matches!(after(consumed + 1), Some('s') | Some('S'))
            && !after(consumed + 2)
                .map(|c| c.is_ascii_alphanumeric())
                .unwrap_or(false)
        {
            consumed += 2;
        }
        if after(consumed)
            .map(|c| c.is_ascii_alphanumeric())
            .unwrap_or(false)
        {
            return None;
        }
        Some(consumed)
    } else {
        Some(source_chars.len())
    }
}

pub fn require_target(target: Lang) -> Result<()> {
    if target == Lang::Auto {
        bail!("target language must be concrete");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glossary_respects_word_boundaries() {
        let mut g = BTreeMap::new();
        g.insert("Shin".to_string(), "شين".to_string());
        assert_eq!(apply_glossary("Shin is here", &g), "شين is here");
        assert_eq!(apply_glossary("Shining star", &g), "Shining star");
        assert_eq!(apply_glossary("shin", &g), "شين");
    }

    #[test]
    fn env_endpoint_never_receives_config_key() {
        // The leak: OPENAI_BASE_URL from the environment used to be paired
        // with the config file's key.
        let (endpoint, key) = resolve_endpoint_and_key(
            Some("https://api.openai.com/v1".into()),
            "https://api.openai.com/v1",
            Some("https://other.example.com/v1".into()),
            Some("config-key".into()),
            None,
        );
        assert_eq!(endpoint, "https://other.example.com/v1");
        assert_eq!(key, None);

        // Env endpoint + env key pair together.
        let (_, key) = resolve_endpoint_and_key(
            Some("https://api.openai.com/v1".into()),
            "https://api.openai.com/v1",
            Some("https://other.example.com/v1".into()),
            Some("config-key".into()),
            Some("env-key".into()),
        );
        assert_eq!(key.as_deref(), Some("env-key"));

        // Config endpoint: config key wins, env key is the fallback.
        let (endpoint, key) = resolve_endpoint_and_key(
            Some("https://api.openai.com/v1".into()),
            "https://api.openai.com/v1",
            None,
            Some("config-key".into()),
            Some("env-key".into()),
        );
        assert_eq!(endpoint, "https://api.openai.com/v1");
        assert_eq!(key.as_deref(), Some("config-key"));
        let (_, key) = resolve_endpoint_and_key(
            Some("https://api.openai.com/v1".into()),
            "https://api.openai.com/v1",
            None,
            None,
            Some("env-key".into()),
        );
        assert_eq!(key.as_deref(), Some("env-key"));

        // Default endpoint (Libre) with no config endpoint.
        let (endpoint, key) = resolve_endpoint_and_key(
            None,
            "http://localhost:5000",
            None,
            Some("config-key".into()),
            None,
        );
        assert_eq!(endpoint, "http://localhost:5000");
        assert_eq!(key.as_deref(), Some("config-key"));
    }

    #[test]
    fn glossary_handles_arabic_keys() {
        let mut g = BTreeMap::new();
        g.insert("المدير".to_string(), "الرئيس".to_string());
        assert_eq!(apply_glossary("قال المدير", &g), "قال الرئيس");
    }

    #[test]
    fn glossary_arabises_names_consistently() {
        let mut g = BTreeMap::new();
        g.insert("Rowoon".to_string(), "راوون".to_string());
        g.insert("Breck".to_string(), "بريك".to_string());
        // The exact shapes seen in real pages: Latin name inside Arabic,
        // Arabic conjunction glued to the name, shouting, possessive.
        assert_eq!(
            apply_glossary("في موقف يتعاون فيه Rowoon وBreck لزيادة العدد", &g),
            "في موقف يتعاون فيه راوون وبريك لزيادة العدد"
        );
        assert_eq!(apply_glossary("ROWOON!", &g), "راوون!");
        assert_eq!(apply_glossary("Rowoon's sword", &g), "راوون sword");
        // A longer Latin word containing the name is not the name.
        assert_eq!(apply_glossary("Rowoonsville", &g), "Rowoonsville");
    }

    #[test]
    fn glossary_longest_first_and_no_cascade() {
        let mut g = BTreeMap::new();
        g.insert("Rowoon".to_string(), "راوون".to_string());
        g.insert("Rowoon Breck".to_string(), "راوون بريك".to_string());
        assert_eq!(apply_glossary("Rowoon Breck came", &g), "راوون بريك came");

        // Inserted targets are never re-scanned: A->B must not become C.
        let mut chain = BTreeMap::new();
        chain.insert("Alpha".to_string(), "Beta".to_string());
        chain.insert("Beta".to_string(), "Gamma".to_string());
        assert_eq!(apply_glossary("Alpha Beta", &chain), "Beta Gamma");
    }

    #[test]
    fn glossary_is_unicode_safe_and_fixes_arabic_variants() {
        let mut g = BTreeMap::new();
        g.insert("İrem".to_string(), "إيريم".to_string());
        g.insert("روون".to_string(), "راوون".to_string());
        // `İ`.to_lowercase() changes byte length; the old implementation
        // sliced the original string at lowercased offsets and panicked.
        assert_eq!(apply_glossary("İrem geldi", &g), "إيريم geldi");
        assert_eq!(apply_glossary("قال İrem", &g), "قال إيريم");
        // Wrong transliteration variant canonicalised, prefix preserved.
        assert_eq!(apply_glossary("وروون هنا", &g), "وراوون هنا");
    }
}
