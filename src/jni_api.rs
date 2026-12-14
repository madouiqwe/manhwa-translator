//! JNI entry point used by the Android app (`eu.kanade.tachiyomi.data.translate.PageTranslator`).
//!
//! Kotlin decodes the reader page, runs ML Kit on it (on-device, offline) and
//! hands the recognised lines to us together with the encoded page. This crate
//! then cleans the bubbles, translates to Arabic and typesets the result, all
//! in one call.

use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use image::{DynamicImage, ImageFormat, RgbaImage};
use jni::objects::{JByteArray, JObject, JString};
use jni::sys::{jbyteArray, jfloat};
use jni::JNIEnv;
use serde::Deserialize;

use crate::config::{Config, OcrBackend, TranslateBackend};
use crate::pipeline::Pipeline;
use crate::types::{Rect, TextLine};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum LineDocument {
    Bare(Vec<WireLine>),
    Wrapped { lines: Vec<WireLine> },
}

#[derive(Debug, Deserialize)]
struct WireLine {
    text: String,
    #[serde(rename = "box", alias = "rect")]
    box_: [u32; 4],
    #[serde(default)]
    confidence: Option<f32>,
}

#[no_mangle]
pub extern "system" fn Java_eu_kanade_tachiyomi_data_translate_PageTranslator_nativeTranslate(
    mut env: JNIEnv,
    _this: JObject,
    image: JByteArray,
    lines_json: JString,
    target_lang: JString,
    source_lang: JString,
    translator: JString,
    font_path: JString,
    font_scale: jfloat,
    api_key: JString,
) -> jbyteArray {
    let result = (|| -> Result<Vec<u8>> {
        let encoded = env
            .convert_byte_array(&image)
            .map_err(|e| anyhow!("cannot read image bytes: {e}"))?;
        let lines: String = env
            .get_string(&lines_json)
            .map_err(|e| anyhow!("cannot read OCR JSON: {e}"))?
            .into();
        let target: String = env
            .get_string(&target_lang)
            .map_err(|e| anyhow!("cannot read target language: {e}"))?
            .into();
        let source: String = env
            .get_string(&source_lang)
            .map_err(|e| anyhow!("cannot read source language: {e}"))?
            .into();
        let translator: String = env
            .get_string(&translator)
            .map_err(|e| anyhow!("cannot read translator: {e}"))?
            .into();
        let font: String = env
            .get_string(&font_path)
            .map_err(|e| anyhow!("cannot read font path: {e}"))?
            .into();
        let api_key: String = env
            .get_string(&api_key)
            .map_err(|e| anyhow!("cannot read API key: {e}"))?
            .into();

        let bytes = translate_page(
            &encoded,
            &lines,
            &target,
            &source,
            &translator,
            &font,
            font_scale,
            &api_key,
        )?;
        Ok(bytes)
    })();

    match result {
        Ok(bytes) => match env.byte_array_from_slice(&bytes) {
            Ok(array) => array.into_raw(),
            Err(e) => {
                let _ = env.throw_new("java/lang/RuntimeException", format!("cannot return image: {e}"));
                std::ptr::null_mut()
            }
        },
        Err(error) => {
            let _ = env.throw_new("java/lang/RuntimeException", format!("{error:#}"));
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_eu_kanade_tachiyomi_data_translate_PageTranslator_nativeVersion(
    env: JNIEnv,
    _this: JObject,
) -> jni::sys::jstring {
    match env.new_string(format!("manhwa-translator {}", env!("CARGO_PKG_VERSION"))) {
        Ok(s) => s.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

fn translate_page(
    encoded: &[u8],
    lines_json: &str,
    target: &str,
    source: &str,
    translator: &str,
    font: &str,
    font_scale: f32,
    api_key: &str,
) -> Result<Vec<u8>> {
    let page: RgbaImage = image::load_from_memory(encoded)
        .context("cannot decode the page image")?
        .to_rgba8();

    let lines = parse_lines(lines_json)?;

    let mut cfg = Config::default();
    cfg.target_lang = target.parse()?;
    cfg.source_lang = source.parse()?;
    cfg.ocr.backend = OcrBackend::None; // text arrives from ML Kit
    cfg.translate.backend = translator.parse()?;
    if !api_key.trim().is_empty() {
        match cfg.translate.backend {
            TranslateBackend::Deepl => cfg.translate.deepl_api_key = Some(api_key.to_string()),
            TranslateBackend::Openai => cfg.translate.openai_api_key = Some(api_key.to_string()),
            TranslateBackend::Libre => {
                // A bare value is treated as the API key; an http(s) value is
                // taken as a self-hosted LibreTranslate endpoint.
                if api_key.starts_with("http") {
                    cfg.translate.libre_endpoint = Some(api_key.to_string());
                } else {
                    cfg.translate.libre_api_key = Some(api_key.to_string());
                }
            }
            _ => {}
        }
    }
    cfg.render.font = Some(PathBuf::from(font));
    let scale = if font_scale.is_finite() && font_scale > 0.0 {
        font_scale
    } else {
        1.0
    };
    // Phone-tuned typesetting: larger floor/ceiling and airier spacing than the
    // desktop defaults, which render Arabic too small inside bubbles.
    cfg.render.min_font_size = (16.0 * scale).max(10.0);
    cfg.render.max_font_size = (72.0 * scale).max(24.0);
    cfg.render.padding_ratio = 0.14;
    cfg.render.line_spacing = 1.35;
    cfg.validate()?;

    let pipeline = Pipeline::new(cfg)?;
    let output = pipeline.process_page_with_lines(&page, lines)?;

    let mut png = Vec::new();
    DynamicImage::ImageRgba8(output.image)
        .write_to(&mut std::io::Cursor::new(&mut png), ImageFormat::Png)
        .context("cannot encode the translated page")?;
    Ok(png)
}

fn parse_lines(json: &str) -> Result<Vec<TextLine>> {
    if json.trim().is_empty() || json.trim() == "[]" {
        return Ok(Vec::new());
    }
    let doc: LineDocument = serde_json::from_str(json).context("invalid OCR JSON from ML Kit")?;
    let wire = match doc {
        LineDocument::Bare(v) => v,
        LineDocument::Wrapped { lines } => lines,
    };
    let mut lines: Vec<TextLine> = wire
        .into_iter()
        .filter(|l| !l.text.trim().is_empty() && l.box_[2] > 0 && l.box_[3] > 0)
        .map(|l| TextLine {
            rect: Rect::new(l.box_[0], l.box_[1], l.box_[2], l.box_[3]),
            text: l.text.trim().to_string(),
            confidence: l.confidence,
        })
        .collect();
    lines.sort_by_key(|l| (l.rect.y / 8, l.rect.x));
    Ok(lines)
}
