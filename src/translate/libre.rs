//! LibreTranslate backend (self-hosted, keyless by default).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::net;
use crate::translate::{TranslateJob, Translator};

pub struct LibreTranslator {
    pub endpoint: String,
    pub api_key: Option<String>,
    pub timeout_secs: u64,
    pub retries: u32,
}

#[derive(Serialize)]
struct Request<'a> {
    q: &'a [String],
    source: &'a str,
    target: &'a str,
    format: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    api_key: Option<&'a str>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Translated {
    Many(Vec<String>),
    One(String),
}

#[derive(Deserialize)]
struct Response {
    #[serde(rename = "translatedText")]
    translated_text: Translated,
}

impl Translator for LibreTranslator {
    fn name(&self) -> &str {
        "libre"
    }

    fn translate(&self, job: &TranslateJob) -> Result<Vec<String>> {
        let url = format!("{}/translate", self.endpoint.trim_end_matches('/'));
        let body = Request {
            q: &job.items,
            source: job.source.iso(),
            target: job.target.iso(),
            format: "text",
            api_key: self.api_key.as_deref(),
        };
        let resp: Response = net::post_json(&url, None, &body, self.timeout_secs, self.retries)?;
        match resp.translated_text {
            Translated::Many(v) if v.len() == job.items.len() => Ok(v),
            Translated::Many(v) => bail!(
                "LibreTranslate returned {} translations for {} segments",
                v.len(),
                job.items.len()
            ),
            Translated::One(s) if job.items.len() == 1 => Ok(vec![s]),
            Translated::One(_) => bail!("LibreTranslate collapsed the batch into one string"),
        }
    }
}
