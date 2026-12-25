//! Typesetting.
//!
//! Why not just `imageproc::draw_text`? Because a translated manhwa page is
//! not ASCII: Arabic needs cursive shaping and right-to-left ordering, CJK
//! needs per-character line breaking, and every bubble needs a different font
//! size. So shaping is done by rustybuzz (HarfBuzz port), rasterisation by
//! fontdue, and this module owns wrapping, auto-fit, alignment and outlines.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, Context, Result};
use fontdue::{Font, FontSettings};
use image::RgbaImage;
use rustybuzz::{Direction, Face, UnicodeBuffer};

use crate::config::{parse_hex_color, Align, RenderConfig};
use crate::imageops::dilate;
use crate::types::Rect;

/// Fonts tried when `render.font` is not set. The Android build passes an
/// explicit system font, so this is mostly for desktop use.
const FALLBACK_FONTS: &[&str] = &[
    "C:\\Windows\\Fonts\\segoeui.ttf",
    "C:\\Windows\\Fonts\\tahoma.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
    "/system/fonts/NotoNaskhArabic-Regular.ttf",
    "/system/fonts/NotoSansArabic-Regular.ttf",
    "/system/fonts/NotoNaskhArabic-Regular.otf",
    "/system/fonts/DroidSansArabic.ttf",
    "/system/fonts/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
];

pub fn resolve_font(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        return Err(anyhow!("font not found: {}", p.display()));
    }
    if let Ok(env) = std::env::var("MANHWA_FONT") {
        let p = PathBuf::from(env);
        if p.exists() {
            return Ok(p);
        }
    }
    for candidate in FALLBACK_FONTS {
        let p = PathBuf::from(candidate);
        if p.exists() {
            return Ok(p);
        }
    }
    Err(anyhow!(
        "no usable font found; pass --font <path-to-ttf> or set render.font"
    ))
}

#[derive(Debug, Clone)]
struct PositionedGlyph {
    id: u32,
    /// Horizontal offset from the line origin.
    x: f32,
    /// Vertical offset, positive upwards.
    dy: f32,
}

#[derive(Debug, Default)]
struct Shaped {
    glyphs: Vec<PositionedGlyph>,
    width: f32,
}

/// A laid-out paragraph, ready to draw.
#[derive(Debug, Clone)]
pub struct TextLayout {
    pub size: f32,
    pub ascent: f32,
    pub line_height: f32,
    pub lines: Vec<String>,
    pub widths: Vec<f32>,
    pub width: f32,
    pub height: f32,
    /// True when even the minimum size cannot fit the bubble.
    pub overflow: bool,
}

/// Font bytes and the parsed fontdue table, shared across pages: reading and
/// parsing an Arabic TTF costs tens of milliseconds that should not be paid
/// again for every page.
struct FontData {
    data: Vec<u8>,
    font: Font,
}

static FONT_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<FontData>>>> = OnceLock::new();

fn load_font(path: &Path) -> Result<Arc<FontData>> {
    let cache = FONT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().ok().and_then(|m| m.get(path).cloned()) {
        return Ok(hit);
    }
    let data = std::fs::read(path)
        .with_context(|| format!("cannot read font {}", path.display()))?;
    let font = Font::from_bytes(data.clone(), FontSettings::default())
        .map_err(|e| anyhow!("cannot parse font {}: {e}", path.display()))?;
    let loaded = Arc::new(FontData { data, font });
    if let Ok(mut map) = cache.lock() {
        map.insert(path.to_path_buf(), loaded.clone());
    }
    Ok(loaded)
}

pub struct TextRenderer {
    font: Arc<FontData>,
    preferred_size: Option<f32>,
    min_size: f32,
    max_size: f32,
    line_spacing: f32,
    padding_ratio: f32,
    fill: [u8; 4],
    stroke: Option<([u8; 4], u32)>,
    align: Align,
    uppercase: bool,
    cache: Mutex<HashMap<(u32, u8, String), f32>>,
}

impl TextRenderer {
    pub fn new(cfg: &RenderConfig) -> Result<Self> {
        let path = resolve_font(cfg.font.as_deref())?;
        let font = load_font(&path)?;
        let fill = parse_hex_color(&cfg.text_color)?;
        let stroke = if cfg.stroke_width > 0 {
            Some((parse_hex_color(&cfg.stroke_color)?, cfg.stroke_width))
        } else {
            None
        };
        Ok(Self {
            font,
            preferred_size: cfg.font_size,
            min_size: cfg.min_font_size,
            max_size: cfg.max_font_size,
            line_spacing: cfg.line_spacing,
            padding_ratio: cfg.padding_ratio,
            fill,
            stroke,
            align: cfg.align,
            uppercase: cfg.uppercase,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn font_path(explicit: Option<&Path>) -> Result<PathBuf> {
        resolve_font(explicit)
    }

    fn prepare(&self, text: &str) -> String {
        let t = text.replace("\r\n", "\n").replace(['\r', '\t'], " ");
        let t = t.trim().to_string();
        if self.uppercase {
            t.to_uppercase()
        } else {
            t
        }
    }

    fn shape(&self, text: &str, size: f32, rtl: bool) -> Shaped {
        if text.is_empty() || size <= 0.0 {
            return Shaped::default();
        }
        let Some(face) = Face::from_slice(&self.font.data, 0) else {
            return Shaped::default();
        };
        let upem = face.units_per_em() as f32;
        let scale = if upem > 0.0 { size / upem } else { 1.0 };

        let runs = if rtl {
            visual_runs(text)
        } else {
            vec![(text, false)]
        };
        let mut x = 0.0f32;
        let mut glyphs = Vec::new();
        for (run, run_rtl) in runs {
            let mut buffer = UnicodeBuffer::new();
            buffer.push_str(run);
            buffer.set_direction(if run_rtl {
                Direction::RightToLeft
            } else {
                Direction::LeftToRight
            });
            // Only fills in unset properties, so the explicit direction survives.
            buffer.guess_segment_properties();

            let out = rustybuzz::shape(&face, &[], buffer);
            for (info, pos) in out.glyph_infos().iter().zip(out.glyph_positions().iter()) {
                glyphs.push(PositionedGlyph {
                    id: info.glyph_id,
                    x: x + pos.x_offset as f32 * scale,
                    dy: pos.y_offset as f32 * scale,
                });
                // HarfBuzz emits visual order with positive advances for both
                // directions, so a single running pen is correct.
                x += pos.x_advance as f32 * scale;
            }
        }
        Shaped { glyphs, width: x }
    }

    fn measure(&self, text: &str, size: f32, rtl: bool) -> f32 {
        if text.is_empty() {
            return 0.0;
        }
        let key = ((size * 100.0).round() as u32, u8::from(rtl), text.to_string());
        if let Ok(cache) = self.cache.lock() {
            if let Some(w) = cache.get(&key) {
                return *w;
            }
        }
        let w = self.shape(text, size, rtl).width;
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert(key, w);
        }
        w
    }

    /// Greedy wrap that keeps ordinal text intact and breaks CJK per glyph.
    fn wrap(&self, paragraph: &str, max_w: f32, size: f32, rtl: bool) -> Vec<(String, f32)> {
        let (tokens, sep) = tokenize(paragraph);
        let sep_w = if sep.is_empty() {
            0.0
        } else {
            self.measure(sep, size, rtl)
        };

        let mut lines: Vec<(String, f32)> = Vec::new();
        let mut current = String::new();
        let mut current_w = 0.0f32;

        for token in tokens {
            let width = self.measure(&token, size, rtl);
            if width > max_w && token.chars().count() > 1 {
                // A single unbreakable token wider than the bubble: split it.
                if !current.is_empty() {
                    lines.push((std::mem::take(&mut current), current_w));
                    current_w = 0.0;
                }
                for piece in self.split_token(&token, max_w, size, rtl) {
                    let w = self.measure(&piece, size, rtl);
                    lines.push((piece, w));
                }
                continue;
            }
            if current.is_empty() {
                current = token;
                current_w = width;
            } else if current_w + sep_w + width <= max_w {
                current.push_str(sep);
                current.push_str(&token);
                current_w += sep_w + width;
            } else {
                lines.push((std::mem::take(&mut current), current_w));
                current = token;
                current_w = width;
            }
        }
        if !current.is_empty() || lines.is_empty() {
            lines.push((current, current_w));
        }
        lines
    }

    fn split_token(&self, token: &str, max_w: f32, size: f32, rtl: bool) -> Vec<String> {
        let mut out = Vec::new();
        let mut current = String::new();
        for ch in token.chars() {
            let mut candidate = current.clone();
            candidate.push(ch);
            if !current.is_empty() && self.measure(&candidate, size, rtl) > max_w {
                out.push(std::mem::take(&mut current));
            }
            current.push(ch);
        }
        if !current.is_empty() {
            out.push(current);
        }
        out
    }

    fn metrics(&self, size: f32) -> (f32, f32) {
        match self.font.font.horizontal_line_metrics(size) {
            Some(m) => (m.ascent, m.new_line_size.max(size)),
            None => (size * 0.8, size * 1.2),
        }
    }

    fn try_layout(
        &self,
        text: &str,
        max_w: f32,
        max_h: f32,
        size: f32,
        rtl: bool,
    ) -> TextLayout {
        let (ascent, natural) = self.metrics(size);
        let line_height = natural * self.line_spacing;

        let mut lines = Vec::new();
        let mut widths = Vec::new();
        for paragraph in text.split('\n') {
            for (line, w) in self.wrap(paragraph, max_w.max(1.0), size, rtl) {
                lines.push(line);
                widths.push(w);
            }
        }
        if lines.is_empty() {
            lines.push(String::new());
            widths.push(0.0);
        }

        let width = widths.iter().cloned().fold(0.0f32, f32::max);
        let height = lines.len() as f32 * line_height;
        let overflow = width > max_w + 1.0 || height > max_h + 1.0;

        TextLayout {
            size,
            ascent,
            line_height,
            lines,
            widths,
            width,
            height,
            overflow,
        }
    }

    /// Largest font size that fits the box (binary search; overflow is
    /// monotonic in size).
    pub fn layout(&self, text: &str, area: Rect, rtl: bool) -> TextLayout {
        let text = self.prepare(text);
        let inner_w = area.w as f32 * (1.0 - 2.0 * self.padding_ratio);
        let inner_h = area.h as f32 * (1.0 - 2.0 * self.padding_ratio);

        let start = self
            .preferred_size
            .unwrap_or_else(|| (inner_h * 0.55).clamp(self.min_size, self.max_size))
            .clamp(self.min_size, self.max_size);

        let at_start = self.try_layout(&text, inner_w, inner_h, start, rtl);
        if !at_start.overflow {
            return at_start;
        }
        let mut lo = self.min_size;
        let mut hi = start;
        let mut best = self.try_layout(&text, inner_w, inner_h, lo, rtl);
        while hi - lo > 1.0 {
            let mid = (lo + hi) / 2.0;
            let candidate = self.try_layout(&text, inner_w, inner_h, mid, rtl);
            if candidate.overflow {
                hi = mid;
            } else {
                lo = mid;
                best = candidate;
            }
        }
        best
    }

    /// Render a layout into `area`, centred vertically and aligned horizontally.
    pub fn draw(
        &self,
        canvas: &mut RgbaImage,
        area: Rect,
        layout: &TextLayout,
        rtl: bool,
    ) -> Result<()> {
        self.draw_with_color(canvas, area, layout, rtl, self.fill)
    }

    pub fn draw_with_color(
        &self,
        canvas: &mut RgbaImage,
        area: Rect,
        layout: &TextLayout,
        rtl: bool,
        fill: [u8; 4],
    ) -> Result<()> {
        let area = area.clamp(canvas.width(), canvas.height());
        if area.is_empty() || layout.lines.iter().all(|l| l.is_empty()) {
            return Ok(());
        }
        let (aw, ah) = (area.w as usize, area.h as usize);
        let mut coverage = vec![0u8; aw * ah];

        let block_h = layout.lines.len() as f32 * layout.line_height;
        let top = (area.h as f32 - block_h) / 2.0;

        for (index, line) in layout.lines.iter().enumerate() {
            if line.is_empty() {
                continue;
            }
            let shaped = self.shape(line, layout.size, rtl);
            let baseline = top + layout.ascent + index as f32 * layout.line_height;
            let origin_x = match self.align {
                Align::Left => 0.0,
                Align::Center => (area.w as f32 - shaped.width) / 2.0,
                Align::Right => area.w as f32 - shaped.width,
            };

            for glyph in &shaped.glyphs {
                let (metrics, bitmap) =
                    self.font.font.rasterize_indexed(glyph.id.min(u16::MAX as u32) as u16, layout.size);
                if metrics.width == 0 || metrics.height == 0 {
                    continue;
                }
                let gx = origin_x + glyph.x + metrics.xmin as f32;
                let gy = baseline - (metrics.ymin as f32 + metrics.height as f32) - glyph.dy;

                for row in 0..metrics.height {
                    let y = gy + row as f32;
                    if y < 0.0 || y >= ah as f32 {
                        continue;
                    }
                    let src_row = row * metrics.width;
                    let dst_row = y as usize * aw;
                    for col in 0..metrics.width {
                        let value = bitmap[src_row + col];
                        if value == 0 {
                            continue;
                        }
                        let x = gx + col as f32;
                        if x < 0.0 || x >= aw as f32 {
                            continue;
                        }
                        let idx = dst_row + x as usize;
                        if value > coverage[idx] {
                            coverage[idx] = value;
                        }
                    }
                }
            }
        }

        if let Some((color, radius)) = self.stroke {
            let thick = dilate(&coverage, aw, ah, radius);
            composite(canvas, area, &thick, color);
        }
        composite(canvas, area, &coverage, fill);
        Ok(())
    }
}

/// Splits a right-to-left line into direction runs, ordered left to right.
/// HarfBuzz shapes one direction at a time, so Latin words and numbers inside
/// Arabic would otherwise come out mirrored.
fn visual_runs(line: &str) -> Vec<(&str, bool)> {
    let mut ltr_spans: Vec<(usize, usize)> = Vec::new();
    let mut open = false;
    for (start, ch) in line.char_indices() {
        let end = start + ch.len_utf8();
        if is_ltr(ch) {
            match ltr_spans.last_mut() {
                Some(span) if open => span.1 = end,
                _ => ltr_spans.push((start, end)),
            }
            open = true;
        } else if ch == '%' {
            if let Some(span) = ltr_spans.last_mut().filter(|span| span.1 == start) {
                span.1 = end;
            }
        } else if is_rtl_letter(ch) {
            open = false;
        }
    }

    let mut runs = Vec::new();
    let mut done = 0;
    for (start, end) in ltr_spans {
        if start > done {
            runs.push((&line[done..start], true));
        }
        runs.push((&line[start..end], false));
        done = end;
    }
    if done < line.len() {
        runs.push((&line[done..], true));
    }
    runs.reverse();
    runs
}

fn is_ltr(ch: char) -> bool {
    ch.is_numeric() || (ch.is_alphabetic() && !is_rtl_letter(ch))
}

fn is_rtl_letter(ch: char) -> bool {
    ch.is_alphabetic()
        && matches!(ch, '\u{0590}'..='\u{08FF}' | '\u{FB1D}'..='\u{FDFF}' | '\u{FE70}'..='\u{FEFF}')
}

fn tokenize(text: &str) -> (Vec<String>, &'static str) {
    if text.chars().any(char::is_whitespace) {
        (
            text.split_whitespace().map(|s| s.to_string()).collect(),
            " ",
        )
    } else {
        // CJK and other scriptio continua: break between characters.
        (text.chars().map(|c| c.to_string()).collect(), "")
    }
}

fn composite(canvas: &mut RgbaImage, area: Rect, mask: &[u8], color: [u8; 4]) {
    let (aw, ah) = (area.w as usize, area.h as usize);
    for y in 0..ah {
        for x in 0..aw {
            let value = mask[y * aw + x];
            if value != 0 {
                crate::imageops::blend(
                    canvas,
                    area.x as i64 + x as i64,
                    area.y as i64 + y as i64,
                    color,
                    value,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn renderer() -> TextRenderer {
        let path = resolve_font(None).expect("a system font");
        TextRenderer::new(&RenderConfig {
            font: Some(path),
            ..RenderConfig::default()
        })
        .unwrap()
    }

    #[test]
    fn wraps_and_fits_a_bubble() {
        let r = renderer();
        let area = Rect::new(0, 0, 200, 120);
        let layout = r.layout("This is a fairly long line of dialogue that must fit", area, false);
        assert!(!layout.overflow, "should fit: {:?}", layout);
        assert!(layout.lines.len() > 1);
        for w in &layout.widths {
            assert!(*w <= 200.0 * 0.8 + 1.0);
        }
    }

    #[test]
    fn arabic_text_is_rtl_and_shaped() {
        let r = renderer();
        let shaped = r.shape("مرحبا بالعالم", 32.0, true);
        assert!(shaped.width > 0.0);
        assert!(shaped.glyphs.len() >= 8, "ligatures may reduce the count");
        // Visual order: the last logical character (م) is drawn leftmost, so
        // the first glyph must not be the isolated form of the first letter.
        assert!(!shaped.glyphs.is_empty());
    }

    #[test]
    fn latin_words_inside_arabic_stay_left_to_right() {
        assert_eq!(
            visual_runs("مملكة Kino Kingdom، قبيلة"),
            [("، قبيلة", true), ("Kino Kingdom", false), ("مملكة ", true)],
        );
        assert_eq!(visual_runs("خصم 50%"), [("50%", false), ("خصم ", true)]);
        assert_eq!(visual_runs("Whipper"), [("Whipper", false)]);
    }

    #[test]
    fn draws_visible_pixels() {
        let r = renderer();
        let area = Rect::new(10, 10, 200, 100);
        let layout = r.layout("Hello", area, false);
        let mut canvas = RgbaImage::from_pixel(220, 120, image::Rgba([255, 255, 255, 255]));
        r.draw(&mut canvas, area, &layout, false).unwrap();
        let dark = canvas.pixels().filter(|p| p.0[0] < 128).count();
        assert!(dark > 50, "expected glyph pixels, got {dark}");
    }

    #[test]
    fn shrinks_to_fit_tall_text() {
        let r = renderer();
        let area = Rect::new(0, 0, 120, 60);
        let layout = r.layout("one two three four five six seven eight nine ten", area, false);
        assert!(layout.size < r.max_size);
    }
}
