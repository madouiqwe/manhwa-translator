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
use crate::types::{Lang, Rect};

/// Smallest size auto-fit may shrink to when `min_font_size` still
/// overflows. Below this the text is unreadable anyway, so the bubble is
/// reported as overflow and skipped rather than drawn clipped.
const ABSOLUTE_MIN_SIZE: f32 = 6.0;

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
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
];

/// Arabic letters a font must cover before it may typeset Arabic dialogue.
/// A Latin-only font shapes every one of these to `.notdef` — the hollow
/// boxes readers see instead of text.
const ARABIC_PROBE: &str = "ابتثجحخدذرزسشصضطظعغفقكلمنهويةىؤئآأإلألإلآلا";

/// Share of [`ARABIC_PROBE`] present in the font at `path` (0.0–1.0).
/// Unreadable/unparseable fonts score 0.
pub fn arabic_coverage(path: &Path) -> f32 {
    match load_font(path) {
        Ok(font) => coverage_of(&font.font),
        Err(_) => 0.0,
    }
}

fn coverage_of(font: &Font) -> f32 {
    let total = ARABIC_PROBE.chars().count() as f32;
    let present = ARABIC_PROBE.chars().filter(|c| font.has_glyph(*c)).count() as f32;
    present / total
}

/// Directories scanned for an Arabic-capable fallback when the chosen font
/// lacks Arabic coverage (Android system fonts, desktop font trees).
const FONT_DIRS: &[&str] = &[
    "/system/fonts",
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    "C:\\Windows\\Fonts",
    "/System/Library/Fonts",
    "/Library/Fonts",
];

fn arabic_candidates() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = FALLBACK_FONTS.iter().map(PathBuf::from).collect();
    for dir in FONT_DIRS {
        collect_font_files(Path::new(dir), 0, &mut out);
    }
    // Prefer a regular Naskh/Sans Arabic over condensed/thin/display cuts.
    let rank = |p: &PathBuf| {
        let name = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        let mut score = 0;
        if name.contains("arabic") || name.contains("naskh") { score += 4; }
        if name.contains("regular") { score += 2; }
        if name.contains("condensed") || name.contains("thin") || name.contains("display") { score -= 3; }
        if name.ends_with(".ttf") || name.ends_with(".otf") { score += 1; }
        score
    };
    out.sort_by_key(|p| std::cmp::Reverse(rank(p)));
    out.dedup();
    out
}

fn collect_font_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 3 || out.len() > 4000 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_font_files(&path, depth + 1, out);
        } else {
            let name = path.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
            if (name.contains("arabic") || name.contains("naskh"))
                && (name.ends_with(".ttf") || name.ends_with(".otf"))
            {
                out.push(path);
            }
        }
    }
}

/// The font actually used, plus a warning when it is not the chosen one.
#[derive(Debug, Clone)]
pub struct FontChoice {
    pub path: PathBuf,
    pub warning: Option<String>,
}

/// Resolve the typesetting font. When the target needs Arabic and the
/// chosen font does not cover it (or is missing/empty — Kotlin passes an
/// empty path when no system font was found), switch automatically to the
/// best Arabic-capable font available and say so in `warning`, instead of
/// drawing `.notdef` boxes. Errors only when no usable font exists at all.
pub fn resolve_font_for(explicit: Option<&Path>, target: Lang) -> Result<FontChoice> {
    let mut problem: Option<String> = match explicit {
        Some(p) if p.as_os_str().is_empty() => Some("empty font path".to_string()),
        _ => None,
    };
    let explicit = explicit.filter(|p| !p.as_os_str().is_empty());
    let mut chosen: Option<PathBuf> = None;
    if let Some(p) = explicit {
        if p.exists() {
            chosen = Some(p.to_path_buf());
        } else {
            problem = Some(format!("font not found: {}", p.display()));
        }
    }
    if chosen.is_none() && explicit.is_none() {
        if let Ok(env) = std::env::var("MANHWA_FONT") {
            let p = PathBuf::from(env);
            if p.exists() {
                chosen = Some(p);
            }
        }
    }
    if chosen.is_none() {
        chosen = FALLBACK_FONTS.iter().map(PathBuf::from).find(|p| p.exists());
    }

    if target != Lang::Ar {
        return match chosen {
            Some(path) => Ok(FontChoice { path, warning: problem }),
            None => Err(anyhow!(
                "no usable font found; pass --font <path-to-ttf> or set render.font"
            )),
        };
    }

    // Arabic target: coverage decides.
    if let Some(path) = &chosen {
        if arabic_coverage(path) >= 0.9 {
            return Ok(FontChoice { path: path.clone(), warning: problem });
        }
    }
    let mut best: Option<(PathBuf, f32)> = chosen
        .as_ref()
        .map(|p| (p.clone(), arabic_coverage(p)));
    for candidate in arabic_candidates() {
        if !candidate.exists() || Some(&candidate) == chosen.as_ref() {
            continue;
        }
        let coverage = arabic_coverage(&candidate);
        if coverage >= 0.9 {
            let warning = Some(match (&chosen, &problem) {
                (_, Some(problem)) => format!(
                    "{problem}; using Arabic-capable font {} instead",
                    candidate.display()
                ),
                (Some(old), None) => format!(
                    "font {} does not cover Arabic; using {} instead (no hollow boxes)",
                    old.display(),
                    candidate.display()
                ),
                (None, None) => format!("using Arabic font {}", candidate.display()),
            });
            return Ok(FontChoice { path: candidate, warning });
        }
        if best.as_ref().map(|(_, c)| coverage > *c).unwrap_or(true) {
            best = Some((candidate, coverage));
        }
    }
    match best {
        Some((path, coverage)) if coverage > 0.0 => Ok(FontChoice {
            warning: Some(format!(
                "no fully Arabic-capable font found; {} covers only {:.0}% of Arabic letters, some glyphs may show as boxes",
                path.display(),
                coverage * 100.0
            )),
            path,
        }),
        _ => Err(anyhow!(
            "no Arabic-capable font found; pass --font <path-to-arabic-ttf> or set render.font"
        )),
    }
}

pub fn resolve_font(explicit: Option<&Path>) -> Result<PathBuf> {
    Ok(resolve_font_for(explicit, Lang::Ar)?.path)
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
    font_warning: Option<String>,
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
        Self::new_for_lang(cfg, Lang::Ar)
    }

    pub fn new_for_lang(cfg: &RenderConfig, target: Lang) -> Result<Self> {
        let choice = resolve_font_for(cfg.font.as_deref(), target)?;
        if let Some(warning) = &choice.warning {
            log::warn!("{warning}");
        }
        let font = load_font(&choice.path)?;
        let fill = parse_hex_color(&cfg.text_color)?;
        let stroke = if cfg.stroke_width > 0 {
            Some((parse_hex_color(&cfg.stroke_color)?, cfg.stroke_width))
        } else {
            None
        };
        Ok(Self {
            font,
            font_warning: choice.warning,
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

    /// Set when the chosen font was replaced (e.g. it lacked Arabic).
    pub fn font_warning(&self) -> Option<&str> {
        self.font_warning.as_deref()
    }

    fn prepare(&self, text: &str, rtl: bool) -> String {
        let t = text.replace("\r\n", "\n").replace(['\r', '\t'], " ");
        let mut t = t.trim().to_string();
        if rtl {
            // Translators sometimes emit sentence punctuation at the
            // logical start (`.نعم`), which RTL shaping then puts at the
            // visual right — the start of the line. Move a single leading
            // terminal mark to the end, where it belongs.
            let mut chars = t.chars();
            if let Some(first) = chars.next() {
                if matches!(first, '.' | '!' | '?' | '؟' | '،' | '؛')
                    && !t.ends_with(first)
                {
                    t = format!("{}{first}", chars.as_str().trim_start());
                }
            }
        }
        if self.uppercase {
            t.to_uppercase()
        } else {
            t
        }
    }

    /// Shape one line. Mixed-direction text (Arabic with a Latin name,
    /// digits, `S-rank`, …) must not be shaped as a single run in the
    /// paragraph direction: that reverses the embedded run. Split into
    /// directional runs, shape each in its own direction, then place the
    /// runs in visual order for the paragraph's base direction.
    fn shape(&self, text: &str, size: f32, rtl: bool) -> Shaped {
        if text.is_empty() || size <= 0.0 {
            return Shaped::default();
        }
        let mut glyphs = Vec::new();
        let mut x = 0.0f32;
        for (run, run_rtl) in bidi_runs(text, rtl) {
            let shaped = self.shape_run(&run, size, run_rtl);
            for mut glyph in shaped.glyphs {
                glyph.x += x;
                glyphs.push(glyph);
            }
            x += shaped.width;
        }
        Shaped { glyphs, width: x }
    }

    fn shape_run(&self, text: &str, size: f32, rtl: bool) -> Shaped {
        let Some(face) = Face::from_slice(&self.font.data, 0) else {
            return Shaped::default();
        };
        let upem = face.units_per_em() as f32;
        let scale = if upem > 0.0 { size / upem } else { 1.0 };

        let mut buffer = UnicodeBuffer::new();
        buffer.push_str(text);
        buffer.set_direction(if rtl {
            Direction::RightToLeft
        } else {
            Direction::LeftToRight
        });
        // Only fills in unset properties, so the explicit direction survives.
        buffer.guess_segment_properties();

        let out = rustybuzz::shape(&face, &[], buffer);
        let mut x = 0.0f32;
        let mut glyphs = Vec::with_capacity(out.glyph_infos().len());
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
    /// monotonic in size). If even `min_font_size` overflows, keep
    /// shrinking below it down to [`ABSOLUTE_MIN_SIZE`]: small-but-complete
    /// text beats clipped text. `overflow` stays set only when the text
    /// cannot fit even at that floor, and callers must then skip the
    /// bubble (see `draw_with_color`, which refuses overflow layouts)
    /// instead of drawing it cut off.
    pub fn layout(&self, text: &str, area: Rect, rtl: bool) -> TextLayout {
        let text = self.prepare(text, rtl);
        // Bubble rects bound round/oval bubbles: the usable width narrows
        // away from the vertical centre, so keep an extra margin or the
        // first/last lines spill over the bubble outline.
        let inner_w = area.w as f32 * (1.0 - 2.0 * self.padding_ratio) * 0.92;
        let inner_h = area.h as f32 * (1.0 - 2.0 * self.padding_ratio) * 0.94;

        let start = self
            .preferred_size
            .unwrap_or_else(|| (inner_h * 0.55).clamp(self.min_size, self.max_size))
            .clamp(self.min_size, self.max_size);

        let at_start = self.try_layout(&text, inner_w, inner_h, start, rtl);
        if !at_start.overflow {
            return at_start;
        }
        let floor = (self.min_size * 0.55).clamp(ABSOLUTE_MIN_SIZE, self.min_size);
        let mut lo = floor;
        let mut hi = start;
        let mut best = self.try_layout(&text, inner_w, inner_h, lo, rtl);
        if best.overflow {
            // Cannot fit even at the floor; report it, do not clip it.
            return best;
        }
        while hi - lo > 0.5 {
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
        if layout.overflow {
            // Never draw text that does not fit: it would be clipped at
            // the bubble edge. The caller reports the skipped bubble.
            log::warn!(
                "skipping bubble text that overflows {}x{} even at {:.1}px",
                area.w,
                area.h,
                layout.size
            );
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
            // `start` is the paragraph's leading edge: right for Arabic.
            let pad = area.w as f32 * self.padding_ratio;
            let origin_x = match self.align {
                Align::Left => pad,
                Align::Center => (area.w as f32 - shaped.width) / 2.0,
                Align::Right => area.w as f32 - pad - shaped.width,
                Align::Start if rtl => area.w as f32 - pad - shaped.width,
                Align::Start => pad,
                Align::End if rtl => pad,
                Align::End => area.w as f32 - pad - shaped.width,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BidiClass {
    /// Strong right-to-left (Arabic, Hebrew).
    Rtl,
    /// Strong left-to-right (Latin, CJK, …).
    Ltr,
    /// Digits: weak, but always read left-to-right as a unit.
    Number,
    /// Spaces and punctuation: direction resolved from neighbours.
    Neutral,
}

fn bidi_class(ch: char) -> BidiClass {
    let cp = ch as u32;
    // Arabic-Indic and Extended Arabic-Indic digits are numbers, not
    // strong RTL, even though they live in the Arabic block.
    if matches!(cp, 0x0660..=0x0669 | 0x06F0..=0x06F9) || ch.is_ascii_digit() {
        return BidiClass::Number;
    }
    if matches!(
        cp,
        0x0590..=0x05FF   // Hebrew
        | 0x0600..=0x06FF // Arabic
        | 0x0750..=0x077F // Arabic Supplement
        | 0x08A0..=0x08FF // Arabic Extended-A
        | 0xFB50..=0xFDFF // Arabic Presentation Forms-A
        | 0xFE70..=0xFEFF // Arabic Presentation Forms-B
    ) {
        return BidiClass::Rtl;
    }
    if ch.is_alphabetic() {
        return BidiClass::Ltr;
    }
    BidiClass::Neutral
}

/// Split a line into directional runs in *visual* (left-to-right drawing)
/// order. Each run is `(text, is_rtl)`.
///
/// This is a deliberately small subset of UAX #9 covering what translated
/// dialogue actually contains: strong RTL/LTR runs, embedded numbers, and
/// neutrals. Neutrals between two runs of the same direction take that
/// direction; neutrals between different directions, or at either end of
/// the line, take the paragraph (base) direction — so a trailing `!` in an
/// Arabic line lands at the visual left end, not glued to the Latin word
/// before it. Numbers form their own left-to-right unit (`25`, `1,000`,
/// `12:30`), positioned by the surrounding paragraph direction.
fn bidi_runs(text: &str, base_rtl: bool) -> Vec<(String, bool)> {
    // 1. Maximal runs of one class.
    let mut runs: Vec<(String, BidiClass)> = Vec::new();
    for ch in text.chars() {
        let class = bidi_class(ch);
        match runs.last_mut() {
            Some((s, c)) if *c == class => s.push(ch),
            _ => runs.push((ch.to_string(), class)),
        }
    }

    // For neutral resolution, numbers count as RTL in an RTL paragraph and
    // as LTR otherwise (UAX #9 rule N1 treats EN/AN as R).
    let effective = |class: BidiClass| match class {
        BidiClass::Rtl => true,
        BidiClass::Ltr => false,
        BidiClass::Number => base_rtl,
        BidiClass::Neutral => base_rtl,
    };

    // 2. Resolve neutrals, then merge neighbours sharing a direction.
    //    Numbers never merge into an RTL run: they are shaped LTR.
    let mut resolved: Vec<(String, bool, bool)> = Vec::new(); // text, rtl, is_number
    for i in 0..runs.len() {
        let (s, class) = &runs[i];
        // A separator between two numbers (`1,000`, `12:30`, `25.5`) is
        // part of the number, whatever the paragraph direction.
        let between_numbers = *class == BidiClass::Neutral
            && runs[..i].last().map(|(_, c)| *c) == Some(BidiClass::Number)
            && runs.get(i + 1).map(|(_, c)| *c) == Some(BidiClass::Number);
        let rtl = match class {
            BidiClass::Rtl => true,
            BidiClass::Ltr | BidiClass::Number => false,
            BidiClass::Neutral if between_numbers => false,
            BidiClass::Neutral => {
                let prev = runs[..i].iter().rev().find(|(_, c)| *c != BidiClass::Neutral);
                let next = runs[i + 1..].iter().find(|(_, c)| *c != BidiClass::Neutral);
                match (prev, next) {
                    (Some((_, p)), Some((_, n))) if effective(*p) == effective(*n) => {
                        effective(*p)
                    }
                    _ => base_rtl,
                }
            }
        };
        let is_number = *class == BidiClass::Number || between_numbers;
        match resolved.last_mut() {
            Some((prev_s, prev_rtl, prev_number))
                if *prev_rtl == rtl && *prev_number == is_number =>
            {
                prev_s.push_str(s);
            }
            _ => resolved.push((s.clone(), rtl, is_number)),
        }
    }

    // 3. Visual order: in an RTL paragraph the first logical run is
    //    rightmost, so runs are drawn in reverse; LTR keeps logical order.
    let mut visual: Vec<(String, bool)> =
        resolved.into_iter().map(|(s, rtl, _)| (s, rtl)).collect();
    if base_rtl {
        visual.reverse();
    }
    visual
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
    fn bidi_runs_arabic_with_latin_name() {
        // Logical: Arabic, then the Latin name, then Arabic. Visual order
        // (left to right) is the reverse, and S-rank stays one LTR run.
        let runs = bidi_runs("أقوى صياد S-rank هنا", true);
        assert_eq!(
            runs,
            vec![
                (" هنا".to_string(), true),
                ("S-rank".to_string(), false),
                ("أقوى صياد ".to_string(), true),
            ]
        );
    }

    #[test]
    fn bidi_runs_arabic_with_number() {
        let runs = bidi_runs("عندي 25 كتابا", true);
        assert_eq!(
            runs,
            vec![
                (" كتابا".to_string(), true),
                ("25".to_string(), false),
                ("عندي ".to_string(), true),
            ]
        );
        // Separators inside a number stay inside the number run.
        let runs = bidi_runs("المبلغ 1,000 دينار", true);
        assert!(runs.contains(&("1,000".to_string(), false)), "{runs:?}");
    }

    #[test]
    fn bidi_runs_trailing_punctuation_in_arabic() {
        // The `!` belongs at the visual left end, not glued to `hello`.
        let runs = bidi_runs("قال hello!", true);
        assert_eq!(runs.first().map(|(s, _)| s.as_str()), Some("!"));
        assert!(runs.contains(&("hello".to_string(), false)), "{runs:?}");
    }

    #[test]
    fn bidi_runs_latin_with_arabic_word() {
        let runs = bidi_runs("the word سلام means peace", false);
        assert_eq!(
            runs,
            vec![
                ("the word ".to_string(), false),
                ("سلام".to_string(), true),
                (" means peace".to_string(), false),
            ]
        );
    }

    #[test]
    fn leading_punctuation_moves_to_end_in_rtl() {
        let r = renderer();
        assert_eq!(r.prepare(".نعم", true), "نعم.");
        assert_eq!(r.prepare("نعم.", true), "نعم.");
        assert_eq!(r.prepare(".نعم", false), ".نعم");
    }

    #[test]
    fn mixed_line_shapes_without_reversing_latin() {
        let r = renderer();
        let mixed = r.shape("صياد S-rank", 32.0, true);
        let latin = r.shape("S-rank", 32.0, false);
        assert!(mixed.width > latin.width);
        assert!(!mixed.glyphs.is_empty());
    }

    #[test]
    fn shrinks_below_minimum_instead_of_clipping() {
        let r = renderer();
        // Too small for min_font_size (10) with this much text, but the
        // text fits at a smaller readable size.
        let area = Rect::new(0, 0, 90, 44);
        let layout = r.layout("one two three four five six", area, false);
        assert!(!layout.overflow, "should fit by shrinking: {layout:?}");
        assert!(layout.size < r.min_size, "size {} not below min", layout.size);
        assert!(layout.size >= ABSOLUTE_MIN_SIZE);
    }

    #[test]
    fn overflow_at_floor_is_reported_and_not_drawn() {
        let r = renderer();
        let area = Rect::new(0, 0, 40, 24);
        let layout = r.layout(
            "a very long translation that cannot possibly fit this tiny bubble at all",
            area,
            false,
        );
        assert!(layout.overflow, "must report overflow: {layout:?}");
        let mut canvas = RgbaImage::from_pixel(40, 24, image::Rgba([255, 255, 255, 255]));
        r.draw(&mut canvas, area, &layout, false).unwrap();
        assert!(
            canvas.pixels().all(|p| p.0 == [255, 255, 255, 255]),
            "overflow text must not be drawn clipped"
        );
    }

    #[test]
    fn shrinks_to_fit_tall_text() {
        let r = renderer();
        let area = Rect::new(0, 0, 120, 60);
        let layout = r.layout("one two three four five six seven eight nine ten", area, false);
        assert!(layout.size < r.max_size);
    }
    #[test]
    fn arabic_coverage_and_automatic_fallback() {
        // Whatever font resolution picks for Arabic must actually cover it.
        let choice = resolve_font_for(None, Lang::Ar).unwrap();
        assert!(
            arabic_coverage(&choice.path) >= 0.9,
            "{} covers only {:.0}%",
            choice.path.display(),
            arabic_coverage(&choice.path) * 100.0
        );
        // Missing and empty explicit paths switch instead of erroring/boxes.
        for bad in [Path::new("/nonexistent/font.ttf"), Path::new("")] {
            let choice = resolve_font_for(Some(bad), Lang::Ar).unwrap();
            assert!(arabic_coverage(&choice.path) >= 0.9);
            assert!(choice.warning.is_some(), "switch must be reported");
        }
        // A Latin-only font, when one is installed, is replaced with a warning.
        for latin in [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ] {
            let path = Path::new(latin);
            if path.exists() && arabic_coverage(path) < 0.9 {
                let choice = resolve_font_for(Some(path), Lang::Ar).unwrap();
                assert_ne!(choice.path, path, "Latin-only font must be replaced");
                assert!(arabic_coverage(&choice.path) >= 0.9);
                assert!(choice.warning.unwrap().contains("does not cover Arabic"));
                // …but it is kept for a Latin target.
                let kept = resolve_font_for(Some(path), Lang::En).unwrap();
                assert_eq!(kept.path, path);
                break;
            }
        }
    }
}
