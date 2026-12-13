//! Geometry and language primitives shared by all stages.

use std::fmt;
use std::str::FromStr;

use anyhow::{bail, Result};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Axis-aligned rectangle in page pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl Rect {
    pub const fn new(x: u32, y: u32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    pub const fn right(&self) -> u32 {
        self.x + self.w
    }

    pub const fn bottom(&self) -> u32 {
        self.y + self.h
    }

    pub const fn area(&self) -> u64 {
        self.w as u64 * self.h as u64
    }

    pub const fn center(&self) -> (u32, u32) {
        (self.x + self.w / 2, self.y + self.h / 2)
    }

    pub fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }

    /// Shrink by `px` on every side, saturating at zero.
    pub fn inset(&self, px: u32) -> Rect {
        let dx = px.min(self.w / 2);
        let dy = px.min(self.h / 2);
        Rect::new(self.x + dx, self.y + dy, self.w - 2 * dx, self.h - 2 * dy)
    }

    /// Grow by `px` on every side.
    pub fn expand(&self, px: u32) -> Rect {
        Rect::new(
            self.x.saturating_sub(px),
            self.y.saturating_sub(px),
            self.w + 2 * px,
            self.h + 2 * px,
        )
    }

    /// Keep the rectangle inside a `w` x `h` image.
    pub fn clamp(&self, w: u32, h: u32) -> Rect {
        let x = self.x.min(w);
        let y = self.y.min(h);
        let rw = self.w.min(w.saturating_sub(x));
        let rh = self.h.min(h.saturating_sub(y));
        Rect::new(x, y, rw, rh)
    }

    pub fn intersection(&self, other: &Rect) -> Option<Rect> {
        let x = self.x.max(other.x);
        let y = self.y.max(other.y);
        let r = self.right().min(other.right());
        let b = self.bottom().min(other.bottom());
        if r <= x || b <= y {
            None
        } else {
            Some(Rect::new(x, y, r - x, b - y))
        }
    }

    /// Share of *this* rectangle covered by `other`.
    pub fn overlap_ratio(&self, other: &Rect) -> f32 {
        let some = self.intersection(other).map(|i| i.area()).unwrap_or(0) as f32;
        let total = self.area() as f32;
        if total <= 0.0 {
            0.0
        } else {
            some / total
        }
    }

    pub fn union(&self, other: &Rect) -> Rect {
        let x = self.x.min(other.x);
        let y = self.y.min(other.y);
        let r = self.right().max(other.right());
        let b = self.bottom().max(other.bottom());
        Rect::new(x, y, r - x, b - y)
    }

    pub fn contains(&self, x: u32, y: u32) -> bool {
        x >= self.x && x < self.right() && y >= self.y && y < self.bottom()
    }

    /// Scale the rectangle by `factor` (used when OCR runs on an upscaled copy).
    pub fn scaled(&self, factor: f32) -> Rect {
        let inv = if factor > 0.0 { 1.0 / factor } else { 1.0 };
        Rect::new(
            (self.x as f32 * inv).round() as u32,
            (self.y as f32 * inv).round() as u32,
            (self.w as f32 * inv).round().max(1.0) as u32,
            (self.h as f32 * inv).round().max(1.0) as u32,
        )
    }
}

/// One recognised text line on a page.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextLine {
    pub rect: Rect,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

impl TextLine {
    pub fn new(rect: Rect, text: impl Into<String>) -> Self {
        Self {
            rect,
            text: text.into(),
            confidence: None,
        }
    }
}

/// Languages the pipeline knows about. `Auto` is only meaningful as a source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lang {
    Auto,
    Ar,
    En,
    Ko,
    Ja,
    Zh,
    Es,
    Fr,
    De,
    Pt,
    It,
    Ru,
    Tr,
    Id,
    Th,
    Vi,
}

impl Lang {
    /// ISO 639-1 code, `auto` for detection.
    pub fn iso(self) -> &'static str {
        match self {
            Lang::Auto => "auto",
            Lang::Ar => "ar",
            Lang::En => "en",
            Lang::Ko => "ko",
            Lang::Ja => "ja",
            Lang::Zh => "zh",
            Lang::Es => "es",
            Lang::Fr => "fr",
            Lang::De => "de",
            Lang::Pt => "pt",
            Lang::It => "it",
            Lang::Ru => "ru",
            Lang::Tr => "tr",
            Lang::Id => "id",
            Lang::Th => "th",
            Lang::Vi => "vi",
        }
    }

    /// English name, used in LLM prompts.
    pub fn name(self) -> &'static str {
        match self {
            Lang::Auto => "auto-detect",
            Lang::Ar => "Arabic",
            Lang::En => "English",
            Lang::Ko => "Korean",
            Lang::Ja => "Japanese",
            Lang::Zh => "Chinese",
            Lang::Es => "Spanish",
            Lang::Fr => "French",
            Lang::De => "German",
            Lang::Pt => "Portuguese",
            Lang::It => "Italian",
            Lang::Ru => "Russian",
            Lang::Tr => "Turkish",
            Lang::Id => "Indonesian",
            Lang::Th => "Thai",
            Lang::Vi => "Vietnamese",
        }
    }

    /// Right-to-left script, needs RTL shaping and alignment.
    pub fn is_rtl(self) -> bool {
        matches!(self, Lang::Ar)
    }

    /// Tesseract traineddata names for this language.
    pub fn tesseract_codes(self) -> &'static [&'static str] {
        match self {
            Lang::Auto => &["eng"],
            Lang::Ar => &["ara", "eng"],
            Lang::En => &["eng"],
            Lang::Ko => &["kor", "eng"],
            Lang::Ja => &["jpn", "eng"],
            Lang::Zh => &["chi_sim", "chi_tra", "eng"],
            Lang::Es => &["spa"],
            Lang::Fr => &["fra"],
            Lang::De => &["deu"],
            Lang::Pt => &["por"],
            Lang::It => &["ita"],
            Lang::Ru => &["rus"],
            Lang::Tr => &["tur"],
            Lang::Id => &["ind"],
            Lang::Th => &["tha"],
            Lang::Vi => &["vie"],
        }
    }

    /// DeepL target codes.
    pub fn deepl_code(self) -> Option<&'static str> {
        Some(match self {
            Lang::Auto => return None,
            Lang::Ar => "AR",
            Lang::En => "EN",
            Lang::Ko => "KO",
            Lang::Ja => "JA",
            Lang::Zh => "ZH",
            Lang::Es => "ES",
            Lang::Fr => "FR",
            Lang::De => "DE",
            Lang::Pt => "PT",
            Lang::It => "IT",
            Lang::Ru => "RU",
            Lang::Tr => "TR",
            Lang::Id => "ID",
            Lang::Th => return None,
            Lang::Vi => return None,
        })
    }
}

impl fmt::Display for Lang {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.iso())
    }
}

impl Default for Lang {
    fn default() -> Self {
        Lang::Auto
    }
}

impl FromStr for Lang {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let key = s.trim().to_ascii_lowercase();
        Ok(match key.as_str() {
            "auto" | "detect" | "" => Lang::Auto,
            "ar" | "ara" | "arabic" | "عربي" | "العربية" => Lang::Ar,
            "en" | "eng" | "english" => Lang::En,
            "ko" | "kor" | "korean" => Lang::Ko,
            "ja" | "jp" | "jpn" | "japanese" => Lang::Ja,
            "zh" | "cn" | "chi" | "chinese" | "zh-cn" => Lang::Zh,
            "es" | "spa" | "spanish" => Lang::Es,
            "fr" | "fra" | "french" => Lang::Fr,
            "de" | "deu" | "german" => Lang::De,
            "pt" | "por" | "portuguese" => Lang::Pt,
            "it" | "ita" | "italian" => Lang::It,
            "ru" | "rus" | "russian" => Lang::Ru,
            "tr" | "tur" | "turkish" => Lang::Tr,
            "id" | "ind" | "indonesian" => Lang::Id,
            "th" | "tha" | "thai" => Lang::Th,
            "vi" | "vie" | "vietnamese" => Lang::Vi,
            other => bail!("unknown language `{other}`"),
        })
    }
}

impl Serialize for Lang {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(self.iso())
    }
}

impl<'de> Deserialize<'de> for Lang {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let raw = String::deserialize(d)?;
        Lang::from_str(&raw).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsing_languages() {
        assert_eq!(Lang::from_str("AR").unwrap(), Lang::Ar);
        assert_eq!(Lang::from_str("عربي").unwrap(), Lang::Ar);
        assert_eq!(Lang::from_str("korean").unwrap(), Lang::Ko);
        assert!(Lang::from_str("klingon").is_err());
    }

    #[test]
    fn geometry_helpers() {
        let a = Rect::new(10, 10, 100, 50);
        let b = Rect::new(50, 30, 100, 50);
        let i = a.intersection(&b).unwrap();
        assert_eq!(i, Rect::new(50, 30, 60, 30));
        assert!((a.overlap_ratio(&a) - 1.0).abs() < 1e-6);
        assert_eq!(a.inset(20), Rect::new(30, 30, 60, 10));
        assert_eq!(a.expand(5), Rect::new(5, 5, 110, 60));
        assert_eq!(a.scaled(2.0), Rect::new(5, 5, 50, 25));
    }
}
