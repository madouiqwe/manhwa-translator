//! OpenAI-compatible chat backend.
//!
//! Works with OpenAI, Groq, Together, OpenRouter, LM Studio or Ollama
//! (`OPENAI_BASE_URL=http://localhost:11434/v1`). It is the only backend that
//! receives the glossary, the style prompt and page context, and the only one
//! that can keep a character's voice consistent across segments.

use std::collections::BTreeMap;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::net;
use crate::translate::{TranslateJob, Translator};
use crate::types::Lang;

pub struct OpenAiTranslator {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub temperature: f32,
    pub glossary: BTreeMap<String, String>,
    pub style_prompt: Option<String>,
    pub timeout_secs: u64,
    pub retries: u32,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    messages: Vec<Message>,
    response_format: ResponseFormat,
}

#[derive(Serialize)]
struct Message {
    role: &'static str,
    content: String,
}

#[derive(Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: MessageOut,
}

#[derive(Deserialize)]
struct MessageOut {
    content: String,
}

#[derive(Serialize)]
struct Segment<'a> {
    id: usize,
    text: &'a str,
}

#[derive(Deserialize)]
struct TranslationList {
    translations: Vec<TranslationItem>,
}

#[derive(Deserialize)]
struct TranslationItem {
    id: usize,
    text: String,
}

impl Translator for OpenAiTranslator {
    fn name(&self) -> &str {
        "openai"
    }

    fn supports_context(&self) -> bool {
        true
    }

    fn translate(&self, job: &TranslateJob) -> Result<Vec<String>> {
        if job.items.is_empty() {
            return Ok(Vec::new());
        }
        let url = format!(
            "{}/chat/completions",
            self.base_url.trim_end_matches('/')
        );

        let segments: Vec<Segment> = job
            .items
            .iter()
            .enumerate()
            .map(|(id, text)| Segment { id, text })
            .collect();

        let payload = serde_json::json!({
            "context": job.context,
            "segments": segments,
        });

        let request = ChatRequest {
            model: &self.model,
            temperature: self.temperature,
            messages: vec![
                Message {
                    role: "system",
                    content: self.system_prompt(job),
                },
                Message {
                    role: "user",
                    content: payload.to_string(),
                },
            ],
            response_format: ResponseFormat { kind: "json_object" },
        };

        let resp: ChatResponse = net::post_json(
            &url,
            self.api_key.as_deref(),
            &request,
            self.timeout_secs,
            self.retries,
        )?;

        let content = resp
            .choices
            .first()
            .map(|c| c.message.content.clone())
            .context("LLM returned no choices")?;

        let cleaned = strip_code_fence(&content);
        let parsed: TranslationList = serde_json::from_str(cleaned.trim())
            .with_context(|| format!("cannot parse LLM JSON: {}", cleaned.chars().take(300).collect::<String>()))?;

        let mut out: Vec<Option<String>> = vec![None; job.items.len()];
        for item in parsed.translations {
            if let Some(slot) = out.get_mut(item.id) {
                *slot = Some(item.text);
            }
        }
        let missing: Vec<usize> = out
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_none())
            .map(|(i, _)| i)
            .collect();
        if !missing.is_empty() {
            bail!("LLM omitted segments: {missing:?}");
        }
        Ok(out.into_iter().flatten().collect())
    }
}

impl OpenAiTranslator {
    fn system_prompt(&self, job: &TranslateJob) -> String {
        let mut p = format!(
            "You are a professional manhwa/webtoon localizer. Translate every requested segment from {} into {}.\n\
             Rules:\n\
             - Write natural, idiomatic {} that reads like a published comic, never a stiff word-for-word gloss.\n\
             - Preserve the meaning, tone, register, humour, subtext, relationships and each character's voice.\n\
             - Keep names, honorifics, titles and recurring terms consistent; never add explanations or drop information.\n\
             - Keep each line concise enough to fit a speech bubble; cut filler instead of padding the line.\n\
             - Use the dialogue context to resolve pronouns, speaker changes and continuity, but translate only the segments in `segments`.\n\
             - Translate every segment exactly once with its original `id`; never merge, split or reorder segments.\n\
             - Return STRICT JSON only, no markdown: {{\"translations\":[{{\"id\":0,\"text\":\"...\"}}]}}",
            job.source.name(),
            job.target.name(),
            job.target.name()
        );
        if job.target == Lang::Ar {
            p.push_str(
                "\n\nArabic dialogue rules:\n\
                 - Write clear, fluent Modern Standard Arabic with the rhythm of natural comic dialogue; avoid literal calques and stacked synonyms.\n\
                 - Translate idioms, particles and interjections by their function in the scene, not their dictionary wording; for example render \"by the way\" as «بالمناسبة», not «بهذه المناسبة».\n\
                 - Use standard Arabic punctuation (؟ ، ؛ …) and familiar Arabic forms for names.\n\
                 - Match the speaker's register: formal stays formal, rude stays blunt and direct, without archaic or bookish phrasing.\n\
                 - Keep translations compact; do not add words the source does not imply.",
            );
        }
        if !self.glossary.is_empty() {
            p.push_str("\n\nGlossary (source => required translation):\n");
            for (source, target) in &self.glossary {
                p.push_str(&format!("- {source} => {target}\n"));
            }
        }
        if let Some(style) = &self.style_prompt {
            p.push_str("\nStyle notes: ");
            p.push_str(style);
        }
        p
    }
}

fn strip_code_fence(s: &str) -> &str {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix("```") {
        let rest = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        return rest.trim_end_matches("```").trim();
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_fences() {
        assert_eq!(strip_code_fence("```json\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(strip_code_fence("{\"a\":1}"), "{\"a\":1}");
    }

    #[test]
    fn arabic_target_gets_natural_dialogue_rules() {
        let translator = OpenAiTranslator {
            base_url: "http://localhost".into(),
            api_key: None,
            model: "test".into(),
            temperature: 0.2,
            glossary: BTreeMap::new(),
            style_prompt: None,
            timeout_secs: 1,
            retries: 0,
        };
        let job = |target| TranslateJob {
            source: Lang::Ko,
            target,
            items: vec!["테스트".into()],
            context: None,
        };
        let arabic = translator.system_prompt(&job(Lang::Ar));
        assert!(arabic.contains("Arabic dialogue rules"));
        assert!(arabic.contains("بالمناسبة"));
        let english = translator.system_prompt(&job(Lang::En));
        assert!(!english.contains("Arabic dialogue rules"));
    }
}
