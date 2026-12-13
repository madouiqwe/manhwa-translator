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
use crate::types::Lang;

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
        TranslateBackend::Libre => Box::new(libre::LibreTranslator {
            endpoint: cfg
                .libre_endpoint
                .clone()
                .or_else(|| std::env::var("LIBRE_ENDPOINT").ok())
                .unwrap_or_else(|| "http://localhost:5000".to_string()),
            api_key: cfg
                .libre_api_key
                .clone()
                .or_else(|| std::env::var("LIBRE_API_KEY").ok()),
            timeout_secs: cfg.timeout_secs,
            retries: cfg.retries,
        }),
        TranslateBackend::Openai => Box::new(openai::OpenAiTranslator {
            base_url: std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| cfg.openai_base_url.clone()),
            api_key: cfg
                .openai_api_key
                .clone()
                .or_else(|| std::env::var("OPENAI_API_KEY").ok()),
            model: std::env::var("OPENAI_MODEL").unwrap_or_else(|_| cfg.openai_model.clone()),
            temperature: cfg.temperature,
            glossary: cfg.glossary.clone(),
            style_prompt: cfg.style_prompt.clone(),
            timeout_secs: cfg.timeout_secs,
            retries: cfg.retries,
        }),
    })
}

/// Apply the glossary as literal replacements, so names stay identical even
/// with backends that ignore the glossary (Google, DeepL without a glossary
/// id, LibreTranslate).
pub fn apply_glossary(text: &str, glossary: &BTreeMap<String, String>) -> String {
    let mut out = text.to_string();
    for (source, target) in glossary {
        if source.trim().is_empty() {
            continue;
        }
        out = replace_bounded(&out, source, target, true);
    }
    out
}

/// Replace `needle` in `haystack`, honouring word boundaries for ASCII terms
/// and optionally ignoring case.
fn replace_bounded(hay: &str, needle: &str, with: &str, ignore_case: bool) -> String {
    let ascii_word = needle.chars().all(|c| c.is_ascii_alphanumeric() || c == ' ');
    let mut out = String::with_capacity(hay.len());
    let mut rest = hay;

    loop {
        let found = if ignore_case {
            rest.to_lowercase().find(&needle.to_lowercase())
        } else {
            rest.find(needle)
        };
        let Some(idx) = found else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..idx]);

        let after = &rest[idx + needle.len()..];
        let before_ok = if ascii_word {
            out.chars()
                .last()
                .map(|c| !c.is_ascii_alphanumeric())
                .unwrap_or(true)
        } else {
            true
        };
        let after_ok = if ascii_word {
            after
                .chars()
                .next()
                .map(|c| !c.is_ascii_alphanumeric())
                .unwrap_or(true)
        } else {
            true
        };

        if before_ok && after_ok {
            out.push_str(with);
            rest = after;
        } else {
            out.push_str(&rest[idx..idx + needle.len()]);
            rest = after;
        }
    }
    out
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
    fn glossary_handles_arabic_keys() {
        let mut g = BTreeMap::new();
        g.insert("المدير".to_string(), "الرئيس".to_string());
        assert_eq!(apply_glossary("قال المدير", &g), "قال الرئيس");
    }
}
