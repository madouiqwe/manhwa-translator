//! Text recognition backends.
//!
//! Three implementations ship in the box:
//! * `tesseract` — shells out to the Tesseract CLI, no native linking;
//! * `http`      — talks to any remote OCR service with a small JSON contract;
//! * `none`      — reads pre-computed boxes from `<page>.ocr.json` (also used
//!                 by the Android build, where ML Kit fills this role).

use std::path::Path;

use anyhow::Result;
use image::RgbaImage;

use crate::config::{OcrBackend, OcrConfig};
use crate::net;
use crate::types::{Lang, TextLine};

pub mod http;
pub mod sidecar;
pub mod tesseract;

pub trait OcrEngine: Send + Sync {
    fn name(&self) -> &str;
    /// Return every text line on the page in page coordinates.
    fn recognize(&self, page: &RgbaImage, source: Option<&Path>) -> Result<Vec<TextLine>>;
}

pub fn build(cfg: &OcrConfig, source_lang: Lang) -> Result<Box<dyn OcrEngine>> {
    let langs: Vec<String> = if cfg.languages.is_empty() {
        source_lang
            .tesseract_codes()
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    } else {
        cfg.languages.clone()
    };

    Ok(match cfg.backend {
        OcrBackend::None => Box::new(sidecar::SidecarOcr),
        OcrBackend::Tesseract => Box::new(tesseract::TesseractOcr {
            bin: cfg.tesseract_bin.clone(),
            languages: langs,
            psm: cfg.psm,
            min_confidence: cfg.min_confidence,
            upscale: cfg.upscale,
            enhance: cfg.enhance,
        }),
        OcrBackend::Http => {
            let endpoint = cfg
                .http_endpoint
                .clone()
                .ok_or_else(|| anyhow::anyhow!("ocr.http_endpoint is required for the http backend"))?;
            net::ensure_secure_endpoint(&endpoint, cfg.http_api_key.is_some())?;
            Box::new(http::HttpOcr {
                endpoint,
                api_key: cfg.http_api_key.clone(),
                languages: langs,
                min_confidence: cfg.min_confidence,
                upscale: cfg.upscale,
                enhance: cfg.enhance,
                timeout_secs: cfg.timeout_secs,
            })
        }
    })
}
