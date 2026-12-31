//! Runtime configuration, loaded from TOML and overridable from the CLI.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::types::Lang;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub source_lang: Lang,
    pub target_lang: Lang,
    pub detect: DetectConfig,
    pub ocr: OcrConfig,
    pub translate: TranslateConfig,
    pub inpaint: InpaintConfig,
    pub render: RenderConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            source_lang: Lang::Auto,
            target_lang: Lang::Ar,
            detect: DetectConfig::default(),
            ocr: OcrConfig::default(),
            translate: TranslateConfig::default(),
            inpaint: InpaintConfig::default(),
            render: RenderConfig::default(),
        }
    }
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read config {}", path.display()))?;
        let cfg: Config = toml::from_str(&raw)
            .with_context(|| format!("cannot parse config {}", path.display()))?;
        Ok(cfg)
    }

    /// Fail early with a readable message instead of dying mid-run.
    pub fn validate(&self) -> Result<()> {
        if self.target_lang == Lang::Auto {
            anyhow::bail!("target_lang must be a concrete language, not `auto`");
        }
        self.detect.validate()?;
        self.ocr.validate()?;
        self.render.validate()?;
        self.translate.validate()?;
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DetectConfig {
    /// Pixels this bright (0-255 luma) are considered bubble background.
    pub min_luma: u8,
    /// Maximum channel spread still treated as neutral paper.
    pub max_tint: u8,
    /// Reject blobs smaller than this share of the page.
    pub min_area_pct: f32,
    /// Reject blobs bigger than this share of the page (page background).
    pub max_area_pct: f32,
    /// Reject blobs narrower or shorter than this, in pixels.
    pub min_dim_px: u32,
    /// Blob area / bounding-box area. Speech bubbles are roughly convex.
    pub min_fill_ratio: f32,
    /// Reject shapes more elongated than this (1 = square).
    pub max_aspect: f32,
    /// Ignore blobs touching the page border (gutters, margins).
    pub border_margin_px: u32,
    /// Row height used to order bubbles top-to-bottom.
    pub reading_order_row: u32,
    /// Extra padding added around a detected bubble when being processed.
    pub pad_px: u32,
    /// Also detect coloured / gradient bubbles (pastel, tinted, dark with
    /// light lettering) that the bright-paper pass misses. Candidates must
    /// be locally smooth regions enclosing contrasting lettering, which
    /// keeps flat artwork (sky, clothing) from becoming phantom bubbles.
    pub colored: bool,
}

impl Default for DetectConfig {
    fn default() -> Self {
        Self {
            min_luma: 232,
            max_tint: 40,
            min_area_pct: 0.0015,
            max_area_pct: 0.50,
            min_dim_px: 24,
            min_fill_ratio: 0.42,
            max_aspect: 6.0,
            border_margin_px: 4,
            reading_order_row: 24,
            pad_px: 3,
            colored: true,
        }
    }
}

impl DetectConfig {
    fn validate(&self) -> Result<()> {
        if self.min_area_pct <= 0.0 || self.min_area_pct >= self.max_area_pct {
            anyhow::bail!("detect: min_area_pct must be > 0 and < max_area_pct");
        }
        if self.min_dim_px < 4 {
            anyhow::bail!("detect: min_dim_px is implausibly small");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OcrBackend {
    /// No OCR: page text is taken from `<page>.ocr.json` only.
    None,
    Tesseract,
    /// Any HTTP service returning `{"lines":[{"text","box":[x,y,w,h],"confidence"}]}`.
    Http,
}

impl FromStr for OcrBackend {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => OcrBackend::None,
            "tesseract" | "tess" => OcrBackend::Tesseract,
            "http" | "server" | "remote" => OcrBackend::Http,
            other => anyhow::bail!("unknown OCR backend `{other}` (none|tesseract|http)"),
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OcrConfig {
    pub backend: OcrBackend,
    /// Empty means "derive from source_lang"; Tesseract names like `eng`, `kor`.
    pub languages: Vec<String>,
    /// Tesseract page segmentation mode, 6 = uniform block of text.
    pub psm: u8,
    /// Drop words below this confidence (0-1).
    pub min_confidence: f32,
    /// Upscale the page before OCR; webtoon text is often tiny.
    pub upscale: f32,
    /// Contrast-stretch + sharpen the OCR working copy (never the page
    /// itself, which detection/inpainting/rendering keep using untouched).
    pub enhance: bool,
    pub tesseract_bin: String,
    pub http_endpoint: Option<String>,
    pub http_api_key: Option<String>,
    pub timeout_secs: u64,
}

impl Default for OcrConfig {
    fn default() -> Self {
        Self {
            backend: OcrBackend::Tesseract,
            languages: Vec::new(),
            psm: 6,
            min_confidence: 0.35,
            upscale: 2.0,
            enhance: true,
            tesseract_bin: "tesseract".into(),
            http_endpoint: None,
            http_api_key: None,
            timeout_secs: 120,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TranslateBackend {
    None,
    Google,
    Deepl,
    Libre,
    Openai,
}

impl FromStr for TranslateBackend {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => TranslateBackend::None,
            "google" | "gtx" => TranslateBackend::Google,
            "deepl" => TranslateBackend::Deepl,
            "libre" | "libretranslate" => TranslateBackend::Libre,
            "openai" | "llm" | "chat" => TranslateBackend::Openai,
            other => {
                anyhow::bail!("unknown translator `{other}` (none|google|deepl|libre|openai)")
            }
        })
    }
}

impl OcrConfig {
    fn validate(&self) -> Result<()> {
        if !self.upscale.is_finite() || !(0.25..=4.0).contains(&self.upscale) {
            anyhow::bail!("ocr: upscale must be a finite number in [0.25, 4]");
        }
        if !self.min_confidence.is_finite() || !(0.0..=1.0).contains(&self.min_confidence) {
            anyhow::bail!("ocr: min_confidence must be in [0, 1]");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TranslateConfig {
    pub backend: TranslateBackend,
    pub deepl_api_key: Option<String>,
    pub deepl_pro: bool,
    pub libre_endpoint: Option<String>,
    pub libre_api_key: Option<String>,
    pub openai_base_url: String,
    pub openai_api_key: Option<String>,
    pub openai_model: String,
    pub temperature: f32,
    /// Source term -> required target rendering. Fed to the LLM and applied
    /// as a literal replacement afterwards.
    pub glossary: BTreeMap<String, String>,
    /// Free-form instruction appended to the LLM system prompt.
    pub style_prompt: Option<String>,
    /// Send the page's whole dialogue as context to backends that support
    /// it (the OpenAI-compatible one), so pronouns, speaker switches and
    /// name consistency survive. On failure the segments are retried
    /// individually without context, with a warning.
    pub contextual: bool,
    /// Cache translations locally so the same line (same languages, style
    /// and glossary) is never sent to the provider twice.
    pub cache: bool,
    /// Cache file location. `None` uses `MANHWA_CACHE_PATH`, then
    /// `$XDG_CACHE_HOME/manhwa-translator/`, then `~/.cache/manhwa-translator/`;
    /// if none can be determined the cache stays in memory for the run.
    pub cache_path: Option<PathBuf>,
    /// Oldest entries are pruned beyond this many cached translations.
    pub cache_max_entries: usize,
    /// Segments per request. Some providers cap request size.
    pub batch_size: usize,
    pub timeout_secs: u64,
    pub retries: u32,
}

impl Default for TranslateConfig {
    fn default() -> Self {
        Self {
            backend: TranslateBackend::None,
            deepl_api_key: None,
            deepl_pro: false,
            libre_endpoint: None,
            libre_api_key: None,
            openai_base_url: "https://api.openai.com/v1".into(),
            openai_api_key: None,
            openai_model: "gpt-4o-mini".into(),
            temperature: 0.3,
            glossary: BTreeMap::new(),
            style_prompt: None,
            contextual: true,
            cache: true,
            cache_path: None,
            cache_max_entries: 20_000,
            batch_size: 30,
            timeout_secs: 120,
            retries: 3,
        }
    }
}

impl TranslateConfig {
    fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            anyhow::bail!("translate: batch_size must be >= 1");
        }
        if self.cache && self.cache_max_entries == 0 {
            anyhow::bail!("translate: cache_max_entries must be >= 1 (or set cache = false)");
        }
        if !self.temperature.is_finite() {
            anyhow::bail!("translate: temperature must be a finite number");
        }
        for (source, target) in &self.glossary {
            if source.trim().is_empty() || target.trim().is_empty() {
                anyhow::bail!(
                    "translate.glossary: entries need a non-empty source and target \
                     (got {source:?} = {target:?})"
                );
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InpaintMode {
    /// Leave the original text in place (useful for previews and tests).
    None,
    /// Solid fill with the bubble's own background colour.
    Fill,
    /// Send the page to an external inpainting service.
    Http,
}

impl FromStr for InpaintMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => InpaintMode::None,
            "fill" | "solid" => InpaintMode::Fill,
            "http" | "server" | "lama" => InpaintMode::Http,
            other => anyhow::bail!("unknown inpaint mode `{other}` (none|fill|http)"),
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InpaintConfig {
    pub mode: InpaintMode,
    pub http_endpoint: Option<String>,
    pub http_api_key: Option<String>,
    /// Extra pixels cleared around the detected bubble background.
    pub padding_px: u32,
}

impl Default for InpaintConfig {
    fn default() -> Self {
        Self {
            mode: InpaintMode::Fill,
            http_endpoint: None,
            http_api_key: None,
            padding_px: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Align {
    Left,
    Center,
    Right,
    /// Paragraph start: left in LTR text, right in RTL (Arabic) text.
    Start,
    /// Paragraph end: right in LTR text, left in RTL text.
    End,
}

impl Default for Align {
    fn default() -> Self {
        Align::Center
    }
}

impl FromStr for Align {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "left" => Align::Left,
            "center" | "centre" | "middle" => Align::Center,
            "right" => Align::Right,
            "start" => Align::Start,
            "end" => Align::End,
            other => {
                anyhow::bail!("unknown alignment `{other}` (left|center|right|start|end)")
            }
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RenderConfig {
    /// Path to a TTF/OTF that covers the target script (e.g. Noto Naskh Arabic).
    pub font: Option<PathBuf>,
    /// Fixed size; `None` auto-fits every bubble.
    pub font_size: Option<f32>,
    pub min_font_size: f32,
    pub max_font_size: f32,
    /// Multiplier over the font's natural line height.
    pub line_spacing: f32,
    /// Fraction of the bubble size kept as inner margin.
    pub padding_ratio: f32,
    /// `#rrggbb` text colour.
    pub text_color: String,
    /// 0 disables the outline.
    pub stroke_width: u32,
    pub stroke_color: String,
    pub align: Align,
    /// Upper-case Latin text (common in English scanlations).
    pub uppercase: bool,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            font: None,
            font_size: None,
            min_font_size: 10.0,
            max_font_size: 48.0,
            line_spacing: 1.18,
            padding_ratio: 0.10,
            text_color: "#111111".into(),
            stroke_width: 0,
            stroke_color: "#ffffff".into(),
            align: Align::Center,
            uppercase: false,
        }
    }
}

impl RenderConfig {
    fn validate(&self) -> Result<()> {
        // NaN comparisons are all false, so finiteness must be checked
        // explicitly or `min_font_size = nan` slips through and the
        // renderer panics (or `font_size = inf` loops forever).
        for (name, value) in [
            ("font_size", self.font_size),
            ("min_font_size", Some(self.min_font_size)),
            ("max_font_size", Some(self.max_font_size)),
            ("line_spacing", Some(self.line_spacing)),
            ("padding_ratio", Some(self.padding_ratio)),
        ] {
            if let Some(value) = value {
                if !value.is_finite() {
                    anyhow::bail!("render: {name} must be a finite number");
                }
            }
        }
        if let Some(size) = self.font_size {
            if !(4.0..=512.0).contains(&size) {
                anyhow::bail!("render: font_size must be in [4, 512]");
            }
        }
        if self.min_font_size < 4.0 {
            anyhow::bail!("render: min_font_size must be >= 4");
        }
        if self.max_font_size < self.min_font_size || self.max_font_size > 512.0 {
            anyhow::bail!("render: max_font_size must be >= min_font_size and <= 512");
        }
        if !(1.0..=4.0).contains(&self.line_spacing) {
            anyhow::bail!("render: line_spacing must be in [1.0, 4.0]");
        }
        if !(0.0..0.45).contains(&self.padding_ratio) {
            anyhow::bail!("render: padding_ratio must be in [0, 0.45)");
        }
        parse_hex_color(&self.text_color)
            .with_context(|| format!("render: bad text_color `{}`", self.text_color))?;
        parse_hex_color(&self.stroke_color)
            .with_context(|| format!("render: bad stroke_color `{}`", self.stroke_color))?;
        Ok(())
    }
}

/// Parse `#rgb`, `#rrggbb` or `#rrggbbaa` into RGBA.
pub fn parse_hex_color(s: &str) -> Result<[u8; 4]> {
    let hex = s.trim().trim_start_matches('#');
    // Reject non-ASCII up front: byte-index slicing below would otherwise
    // panic on a multi-byte character (e.g. `#aé`).
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        anyhow::bail!("expected #rgb, #rrggbb or #rrggbbaa");
    }
    let expand = |c: u8| -> u8 { c * 17 };
    let n = |i: usize| -> Result<u8> {
        u8::from_str_radix(&hex[i..i + 2], 16).context("invalid hex digit")
    };
    match hex.len() {
        3 => {
            let b = hex.as_bytes();
            let d = |i: usize| u8::from_str_radix(&hex[i..i + 1], 16).map(expand);
            let _ = b;
            Ok([d(0)?, d(1)?, d(2)?, 255])
        }
        6 => Ok([n(0)?, n(2)?, n(4)?, 255]),
        8 => Ok([n(0)?, n(2)?, n(4)?, n(6)?]),
        _ => anyhow::bail!("expected #rgb, #rrggbb or #rrggbbaa"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        Config::default().validate().unwrap();
    }

    #[test]
    fn colour_parsing() {
        assert_eq!(parse_hex_color("#000").unwrap(), [0, 0, 0, 255]);
        assert_eq!(parse_hex_color("ff8800").unwrap(), [255, 136, 0, 255]);
        assert_eq!(parse_hex_color("#11223344").unwrap(), [0x11, 0x22, 0x33, 0x44]);
        assert!(parse_hex_color("#12").is_err());
        // Non-ASCII input must error, never panic on a char boundary.
        assert!(parse_hex_color("#aé").is_err());
        assert!(parse_hex_color("#ééé").is_err());
        assert!(parse_hex_color("#zzzzzz").is_err());
    }

    #[test]
    fn non_finite_font_sizes_are_rejected() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut cfg = Config::default();
            cfg.render.min_font_size = bad;
            assert!(cfg.validate().is_err(), "min_font_size={bad}");
            let mut cfg = Config::default();
            cfg.render.max_font_size = bad;
            assert!(cfg.validate().is_err(), "max_font_size={bad}");
            let mut cfg = Config::default();
            cfg.render.font_size = Some(bad);
            assert!(cfg.validate().is_err(), "font_size={bad}");
            let mut cfg = Config::default();
            cfg.render.line_spacing = bad;
            assert!(cfg.validate().is_err(), "line_spacing={bad}");
        }
        // The same values arriving through TOML are rejected too.
        let cfg: Config = toml::from_str("[render]\nmin_font_size = nan\n").unwrap();
        assert!(cfg.validate().is_err());
        let cfg: Config = toml::from_str("[render]\nfont_size = inf\n").unwrap();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn glossary_and_cache_settings_validate() {
        let mut cfg = Config::default();
        assert!(cfg.translate.contextual && cfg.translate.cache);
        cfg.translate
            .glossary
            .insert("Rowoon".to_string(), "راوون".to_string());
        assert!(cfg.validate().is_ok());
        cfg.translate
            .glossary
            .insert("Breck".to_string(), "  ".to_string());
        assert!(cfg.validate().is_err(), "empty glossary target rejected");

        let mut cfg = Config::default();
        cfg.translate.cache_max_entries = 0;
        assert!(cfg.validate().is_err());
        cfg.translate.cache = false;
        assert!(cfg.validate().is_ok(), "cap irrelevant when cache is off");

        let cfg: Config = toml::from_str(
            "[translate]\ncontextual = false\ncache = false\n[translate.glossary]\n\"Rowoon\" = \"راوون\"\n",
        )
        .unwrap();
        assert!(!cfg.translate.contextual && !cfg.translate.cache);
        assert_eq!(cfg.translate.glossary["Rowoon"], "راوون");
    }

    #[test]
    fn toml_roundtrip() {
        let cfg: Config = toml::from_str(
            r##"
            target_lang = "ar"
            source_lang = "ko"
            [translate]
            backend = "deepl"
            [render]
            text_color = "#222222"
            "##,
        )
        .unwrap();
        assert_eq!(cfg.target_lang, Lang::Ar);
        assert_eq!(cfg.translate.backend, TranslateBackend::Deepl);
        assert_eq!(cfg.render.text_color, "#222222");
        assert_eq!(cfg.detect.min_luma, DetectConfig::default().min_luma);
    }
}
