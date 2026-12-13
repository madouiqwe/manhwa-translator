//! DeepL backend (free and pro endpoints).

use anyhow::{bail, Result};
use serde::Deserialize;

use crate::net;
use crate::translate::{TranslateJob, Translator};

pub struct DeepLTranslator {
    pub api_key: String,
    pub pro: bool,
    pub timeout_secs: u64,
    pub retries: u32,
}

#[derive(Deserialize)]
struct Response {
    translations: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    text: String,
}

impl Translator for DeepLTranslator {
    fn name(&self) -> &str {
        "deepl"
    }

    fn translate(&self, job: &TranslateJob) -> Result<Vec<String>> {
        let target = job
            .target
            .deepl_code()
            .ok_or_else(|| anyhow::anyhow!("DeepL does not support {}", job.target.name()))?;

        let url = if self.pro {
            "https://api.deepl.com/v2/translate"
        } else {
            "https://api-free.deepl.com/v2/translate"
        };

        let mut form: Vec<(String, String)> = vec![
            ("auth_key".into(), self.api_key.clone()),
            ("target_lang".into(), target.to_string()),
        ];
        if job.source != crate::types::Lang::Auto {
            if let Some(code) = job.source.deepl_code() {
                form.push(("source_lang".into(), code.to_string()));
            }
        }
        for text in &job.items {
            form.push(("text".into(), text.clone()));
        }

        let resp: Response = net::post_form(url, None, &form, self.timeout_secs, self.retries)?;
        if resp.translations.len() != job.items.len() {
            bail!(
                "DeepL returned {} translations for {} segments",
                resp.translations.len(),
                job.items.len()
            );
        }
        Ok(resp.translations.into_iter().map(|t| t.text).collect())
    }
}
