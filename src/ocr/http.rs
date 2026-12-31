//! Remote OCR backend.
//!
//! Contract: POST the base64 PNG plus the language list, receive
//! `{"lines":[{"text":"...","box":[x,y,w,h],"confidence":0.9}]}` in the
//! coordinates of the *upscaled* image (we scale back for you).

use std::io::Cursor;
use std::path::Path;

use anyhow::{Context, Result};
use image::{ImageFormat, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::imageops;
use crate::net;
use crate::ocr::OcrEngine;
use crate::types::{Rect, TextLine};

pub struct HttpOcr {
    pub endpoint: String,
    pub api_key: Option<String>,
    pub languages: Vec<String>,
    pub min_confidence: f32,
    pub upscale: f32,
    pub enhance: bool,
    pub timeout_secs: u64,
}

#[derive(Serialize)]
struct Request<'a> {
    image_base64: &'a str,
    languages: &'a [String],
}

#[derive(Deserialize)]
struct Response {
    lines: Vec<Wire>,
}

#[derive(Deserialize)]
struct Wire {
    text: String,
    #[serde(rename = "box", alias = "rect")]
    box_: [u32; 4],
    #[serde(default)]
    confidence: Option<f32>,
}

impl OcrEngine for HttpOcr {
    fn name(&self) -> &str {
        "http"
    }

    fn recognize(&self, page: &RgbaImage, _source: Option<&Path>) -> Result<Vec<TextLine>> {
        use base64::Engine as _;

        // OCR gets an enhanced working copy (upscale + contrast +
        // sharpen); the page itself stays untouched for the later
        // stages, and boxes are scaled back by the effective factor.
        let (working, scale) = imageops::enhance_for_ocr(page, self.upscale, self.enhance);

        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(working)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .context("cannot encode page for OCR")?;
        let encoded = base64::engine::general_purpose::STANDARD.encode(&png);

        let resp: Response = net::post_json(
            &self.endpoint,
            self.api_key.as_deref(),
            &Request {
                image_base64: &encoded,
                languages: &self.languages,
            },
            self.timeout_secs,
            2,
        )?;

        let mut out: Vec<TextLine> = resp
            .lines
            .into_iter()
            .filter(|w| !w.text.trim().is_empty())
            .filter(|w| w.confidence.unwrap_or(1.0) >= self.min_confidence)
            .map(|w| TextLine {
                rect: Rect::new(w.box_[0], w.box_[1], w.box_[2], w.box_[3]).scaled(scale),
                text: w.text.trim().to_string(),
                confidence: w.confidence,
            })
            .collect();
        out.sort_by_key(|l| (l.rect.y / 8, l.rect.x));
        Ok(out)
    }
}
