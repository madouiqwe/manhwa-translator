//! JNI entry point used by the Android app (`eu.kanade.tachiyomi.data.translate.PageTranslator`).
//!
//! Kotlin decodes the reader page, runs ML Kit on it (on-device, offline) and
//! hands the recognised lines to us together with the encoded page. This crate
//! then cleans the bubbles, translates to Arabic and typesets the result, all
//! in one call.

use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use image::{DynamicImage, RgbaImage};
use jni::objects::{JByteArray, JObject, JString};
use jni::sys::{jbyteArray, jfloat};
use jni::JNIEnv;
use serde::Deserialize;

use base64::{engine::general_purpose::STANDARD, Engine as _};

use crate::config::{Config, OcrBackend, TranslateBackend};
use crate::pipeline::{BubbleResult, Pipeline, ProvidedBubble};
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
pub extern "system" fn Java_eu_kanade_tachiyomi_data_translate_PageTranslator_nativeTranslateWithData(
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
) -> jni::sys::jstring {
    let result = (|| -> Result<(Vec<u8>, Vec<BubbleResult>)> {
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

        translate_page_full(
            &encoded,
            &lines,
            &target,
            &source,
            &translator,
            &font,
            font_scale,
            &api_key,
        )
    })();

    match result {
        Ok((png, bubbles)) => {
            let payload = serde_json::json!({
                "pngBase64": STANDARD.encode(&png),
                "bubbles": bubbles
                    .iter()
                    .map(|b| serde_json::json!({
                        "rect": [b.rect.x, b.rect.y, b.rect.w, b.rect.h],
                        "source": b.source,
                        "translation": b.translation,
                    }))
                    .collect::<Vec<_>>(),
            });
            match env.new_string(payload.to_string()) {
                Ok(s) => s.into_raw(),
                Err(e) => {
                    let _ = env.throw_new("java/lang/RuntimeException", format!("cannot return result: {e}"));
                    std::ptr::null_mut()
                }
            }
        }
        Err(error) => {
            let _ = env.throw_new("java/lang/RuntimeException", format!("{error:#}"));
            std::ptr::null_mut()
        }
    }
}

#[derive(Debug, Deserialize)]
struct EditBubble {
    rect: [u32; 4],
    source: String,
    translation: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EditDocument {
    Bare(Vec<EditBubble>),
    Wrapped { bubbles: Vec<EditBubble> },
}

fn parse_edited_bubbles(json: &str) -> Result<Vec<ProvidedBubble>> {
    let doc: EditDocument =
        serde_json::from_str(json).context("invalid edited bubbles JSON")?;
    let wire = match doc {
        EditDocument::Bare(v) => v,
        EditDocument::Wrapped { bubbles } => bubbles,
    };
    Ok(wire
        .into_iter()
        .filter(|b| b.rect[2] > 0 && b.rect[3] > 0)
        .map(|b| ProvidedBubble {
            rect: Rect::new(b.rect[0], b.rect[1], b.rect[2], b.rect[3]),
            source: b.source,
            translation: b.translation,
        })
        .collect())
}

#[no_mangle]
pub extern "system" fn Java_eu_kanade_tachiyomi_data_translate_PageTranslator_nativeRenderEdited(
    mut env: JNIEnv,
    _this: JObject,
    image: JByteArray,
    bubbles_json: JString,
    target_lang: JString,
    font_path: JString,
) -> jbyteArray {
    let result = (|| -> Result<Vec<u8>> {
        let encoded = env
            .convert_byte_array(&image)
            .map_err(|e| anyhow!("cannot read image bytes: {e}"))?;
        let bubbles_text: String = env
            .get_string(&bubbles_json)
            .map_err(|e| anyhow!("cannot read bubbles JSON: {e}"))?
            .into();
        let target: String = env
            .get_string(&target_lang)
            .map_err(|e| anyhow!("cannot read target language: {e}"))?
            .into();
        let font: String = env
            .get_string(&font_path)
            .map_err(|e| anyhow!("cannot read font path: {e}"))?
            .into();

        let page: RgbaImage = image::load_from_memory(&encoded)
            .context("cannot decode the page image")?
            .to_rgba8();
        let items = parse_edited_bubbles(&bubbles_text)?;

        let mut cfg = Config::default();
        cfg.target_lang = target.parse()?;
        cfg.render.font = Some(PathBuf::from(font));
        apply_android_render_tuning(&mut cfg, 1.0);
        cfg.validate()?;

        let pipeline = Pipeline::new(cfg)?;
        let output = pipeline.process_page_with_translations(&page, &items)?;

        encode_jpeg(&output.image)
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

fn translate_page_full(
    encoded: &[u8],
    lines_json: &str,
    target: &str,
    source: &str,
    translator: &str,
    font: &str,
    font_scale: f32,
    api_key: &str,
) -> Result<(Vec<u8>, Vec<BubbleResult>)> {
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
    apply_android_render_tuning(&mut cfg, scale);
    cfg.validate()?;

    let pipeline = Pipeline::new(cfg)?;
    let output = pipeline.process_page_with_lines(&page, lines)?;

    Ok((encode_jpeg(&output.image)?, output.bubbles))
}

/// JPEG at high quality for the JNI round trip: encoding/decoding a full page
/// as PNG costs seconds and megabytes that JPEG avoids at negligible loss.
fn encode_jpeg(img: &RgbaImage) -> Result<Vec<u8>> {
    let rgb = DynamicImage::ImageRgba8(img.clone()).to_rgb8();
    let mut buf = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut buf);
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut cursor, 92);
    encoder
        .encode_image(&DynamicImage::ImageRgb8(rgb))
        .context("cannot encode translated page")?;
    Ok(buf)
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
    Ok(translate_page_full(
        encoded, lines_json, target, source, translator, font, font_scale, api_key,
    )?
    .0)
}

fn apply_android_render_tuning(cfg: &mut Config, scale: f32) {
    cfg.render.min_font_size = (16.0 * scale).max(10.0);
    cfg.render.max_font_size = (72.0 * scale).max(24.0);
    cfg.render.padding_ratio = 0.14;
    cfg.render.line_spacing = 1.35;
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
