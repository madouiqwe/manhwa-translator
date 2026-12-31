//! Pre-computed OCR boxes.
//!
//! Reads `<page>.ocr.json` (or `<page-stem>.ocr.json`) written by an external
//! tool — the Android app uses this to hand ML Kit results to the native core.
//!
//! ```json
//! { "lines": [ { "text": "...", "box": [12, 40, 220, 36], "confidence": 0.9 } ] }
//! ```

use std::path::Path;

use anyhow::{Context, Result};
use image::RgbaImage;
use serde::Deserialize;

use crate::ocr::OcrEngine;
use crate::types::{Rect, TextLine};

#[derive(Debug, Default)]
pub struct SidecarOcr;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Document {
    Bare(Vec<Wire>),
    Wrapped { lines: Vec<Wire> },
}

#[derive(Debug, Deserialize)]
struct Wire {
    text: String,
    #[serde(rename = "box", alias = "rect")]
    box_: [u32; 4],
    #[serde(default)]
    confidence: Option<f32>,
}

impl OcrEngine for SidecarOcr {
    fn name(&self) -> &str {
        "sidecar"
    }

    fn recognize(&self, _page: &RgbaImage, source: Option<&Path>) -> Result<Vec<TextLine>> {
        let Some(path) = source else {
            log::warn!("sidecar OCR: no source path, no OCR lines available");
            return Ok(Vec::new());
        };
        let candidate = sidecar_path(path);
        if !candidate.exists() {
            log::warn!(
                "sidecar OCR: {} not found; page will be left untranslated",
                candidate.display()
            );
            return Ok(Vec::new());
        }
        let raw = std::fs::read_to_string(&candidate)
            .with_context(|| format!("cannot read {}", candidate.display()))?;
        let doc: Document = serde_json::from_str(&raw)
            .with_context(|| format!("invalid OCR JSON in {}", candidate.display()))?;
        let entries = match doc {
            Document::Bare(v) => v,
            Document::Wrapped { lines } => lines,
        };
        let mut out: Vec<TextLine> = entries
            .into_iter()
            .filter(|w| !w.text.trim().is_empty() && w.box_[2] > 0 && w.box_[3] > 0)
            .map(|w| TextLine {
                rect: Rect::new(w.box_[0], w.box_[1], w.box_[2], w.box_[3]),
                text: w.text.trim().to_string(),
                confidence: w.confidence,
            })
            .collect();
        out.sort_by_key(|l| (l.rect.y / 8, l.rect.x));
        Ok(out)
    }
}

fn sidecar_path(page: &Path) -> std::path::PathBuf {
    let with_ext = page.with_extension(format!(
        "{}.ocr.json",
        page.extension().and_then(|e| e.to_str()).unwrap_or("img")
    ));
    if with_ext.exists() {
        return with_ext;
    }
    page.with_extension("ocr.json")
}
