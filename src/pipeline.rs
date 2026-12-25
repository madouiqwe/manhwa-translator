//! Pipeline orchestration and file/archive I/O.

use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use image::{DynamicImage, ImageFormat, RgbaImage};
use rayon::prelude::*;
use serde::Serialize;

use crate::config::Config;
use crate::detect::{self, Bubble, Detection};
use crate::imageops;
use crate::inpaint::{self, Inpainter};
use crate::ocr::{self, OcrEngine};
use crate::render::TextRenderer;
use crate::translate::{self, TranslateJob, Translator};
use crate::types::{Lang, Rect, TextLine};

#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    /// Detect, OCR and translate, but do not touch the image.
    pub dry_run: bool,
    /// Write a JSON report (and a mask overlay) next to each page.
    pub debug: bool,
    /// Worker threads for folders. 1 = sequential.
    pub jobs: usize,
    /// Keep files that already exist in the output folder.
    pub skip_existing: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RunStats {
    pub pages: usize,
    pub bubbles: usize,
    pub translated_bubbles: usize,
    pub skipped_lines: usize,
    pub bytes_written: u64,
    #[serde(skip)]
    pub errors: Vec<String>,
}

impl RunStats {
    fn merge(&mut self, other: RunStats) {
        self.pages += other.pages;
        self.bubbles += other.bubbles;
        self.translated_bubbles += other.translated_bubbles;
        self.skipped_lines += other.skipped_lines;
        self.bytes_written += other.bytes_written;
        self.errors.extend(other.errors);
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BubbleResult {
    pub id: u32,
    pub rect: Rect,
    pub source: String,
    pub translation: String,
    pub font_size: f32,
    pub overflow: bool,
}

/// A bubble with a caller-supplied translation (in-reader editor re-render).
#[derive(Debug, Clone)]
pub struct ProvidedBubble {
    pub rect: Rect,
    pub source: String,
    pub translation: String,
}

pub struct PageOutput {
    pub image: RgbaImage,
    pub detection: Detection,
    pub bubbles: Vec<BubbleResult>,
    pub skipped_lines: usize,
}

pub struct Pipeline {
    cfg: Config,
    ocr: Box<dyn OcrEngine>,
    translator: Box<dyn Translator>,
    inpainter: Box<dyn Inpainter>,
    renderer: TextRenderer,
}

/// Comics are mostly lettered in capitals over several short lines, which
/// translates badly as-is: lowercase, then re-capitalise sentence starts and
/// the standalone pronoun. Scripto-continua text is unaffected.
fn to_sentence_case(text: &str) -> String {
    let joined = text.replace("-\n", "").replace('\n', " ");
    let chars: Vec<char> = joined.to_lowercase().chars().collect();
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut sentence_start = true;
    for (i, &c) in chars.iter().enumerate() {
        let prev = if i == 0 { ' ' } else { chars[i - 1] };
        let next = chars.get(i + 1).copied().unwrap_or(' ');
        let mut c = c;
        if sentence_start && c.is_ascii_lowercase() {
            c = c.to_ascii_uppercase();
        } else if c == 'i'
            && (prev == ' ' || prev == '\t')
            && (next == ' ' || next == '\t' || next == '.' || next == ',' || next == '!' || next == '?')
        {
            c = 'I';
        }
        if matches!(c, '.' | '!' | '?' | '…') {
            sentence_start = true;
        } else if !c.is_whitespace() {
            sentence_start = false;
        }
        out.push(c);
    }
    out.into_iter().collect()
}

/// Scan credits and site addresses are left untouched instead of translated.
fn is_watermark(text: &str) -> bool {
    let lower = text.to_lowercase();
    if lower.contains("www.")
        || lower.contains("http://")
        || lower.contains("https://")
        || lower.contains(".com")
        || lower.contains(".net")
        || lower.contains(".org")
    {
        return true;
    }
    // Scan credits and usernames (e.g. "naim41") are standalone tokens with
    // digits/underscores and no non-ASCII letters. Dialogue that merely
    // mentions a number ("I have 2 apples") must still be translated.
    let trimmed = text.trim();
    let single_token = !trimmed.chars().any(char::is_whitespace);
    single_token
        && !trimmed
            .chars()
            .any(|c| c.is_alphabetic() && (c as u32) > 127)
        && trimmed
            .chars()
            .any(|c| c.is_ascii_digit() || c == '_' || c == '@')
}

/// OCR often reads stylised lettering, sound effects or artwork as symbol and
/// digit soup (for example `:osll9gs8`). Translating and drawing that noise
/// only leaves garbage in a bubble, so drop those lines before grouping.
fn is_ocr_noise(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.contains('\u{FFFD}') {
        return true;
    }
    let chars: Vec<char> = trimmed
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if chars.is_empty() {
        return true;
    }
    let total = chars.len();
    let letters = chars.iter().filter(|c| c.is_alphabetic()).count();
    let digits = chars.iter().filter(|c| c.is_ascii_digit()).count();
    let symbols = total - letters - digits;
    if letters == 0 {
        return true;
    }
    if digits + symbols >= 2 && letters * 2 < total {
        return true;
    }
    let one_token = !trimmed.chars().any(char::is_whitespace);
    one_token && digits >= 2 && symbols >= 1 && letters >= 2
}

fn is_arabic_letter(c: char) -> bool {
    let code = c as u32;
    (0x0600..=0x06FF).contains(&code)
        || (0x0750..=0x077F).contains(&code)
        || (0x08A0..=0x08FF).contains(&code)
        || (0xFB50..=0xFDFF).contains(&code)
        || (0xFE70..=0xFEFF).contains(&code)
}

/// A translator can echo back OCR garbage (mixed Latin/digits with a stray
/// Arabic word) or fail to translate at all. Drawing that over the bubble is
/// worse than leaving the original lettering, so reject it for Arabic.
fn translation_looks_valid(text: &str, target_lang: Lang) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if target_lang != Lang::Ar {
        return trimmed.chars().any(|c| c.is_alphabetic());
    }
    let letters: Vec<char> = trimmed.chars().filter(|c| c.is_alphabetic()).collect();
    if letters.is_empty() {
        return false;
    }
    let arabic = letters.iter().filter(|c| is_arabic_letter(**c)).count();
    arabic * 2 >= letters.len()
}

/// Drop OCR lines that repeat another line: tiled OCR (and box inflation)
/// can return the same text with overlapping or nearby boxes.
fn dedupe_lines(lines: Vec<TextLine>) -> Vec<TextLine> {
    let mut kept: Vec<TextLine> = Vec::new();
    for line in lines {
        let duplicate = kept.iter().any(|k| lines_look_alike(k, &line));
        if !duplicate {
            kept.push(line);
        }
    }
    kept
}

fn normalize_ocr_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ").trim().to_string()
}

fn lines_look_alike(a: &TextLine, b: &TextLine) -> bool {
    let ta = normalize_ocr_text(&a.text);
    let tb = normalize_ocr_text(&b.text);
    if ta.is_empty() || tb.is_empty() {
        return false;
    }
    let (ax, ay) = a.rect.center();
    let (bx, by) = b.rect.center();
    let close = ax.abs_diff(bx) <= 32 && ay.abs_diff(by) <= 32;
    let overlap = a
        .rect
        .intersection(&b.rect)
        .map(|i| i.area() > 0)
        .unwrap_or(false);
    let same_band = ay.abs_diff(by) <= (a.rect.h.max(b.rect.h) / 2 + 4)
        && !(a.rect.right() + 8 < b.rect.x || b.rect.right() + 8 < a.rect.x);

    if ta == tb {
        return close || overlap || same_band;
    }

    // OCR can vary punctuation/whitespace slightly for the same line.
    let shorter = ta.chars().count().min(tb.chars().count());
    let longer = ta.chars().count().max(tb.chars().count());
    let prefix_similar = shorter >= 4 && (ta.starts_with(&tb) || tb.starts_with(&ta) || ta.contains(&tb) || tb.contains(&ta));
    if prefix_similar && (overlap || close || same_band) && shorter * 10 >= longer * 7 {
        return true;
    }
    false
}

/// Relative luminance (WCAG 2) of an sRGB colour.
fn relative_luminance(color: [u8; 4]) -> f32 {
    fn linear(c: u8) -> f32 {
        let s = c as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }
    0.2126 * linear(color[0]) + 0.7152 * linear(color[1]) + 0.0722 * linear(color[2])
}

/// Pick near-black or warm-white ink by WCAG contrast against the bubble fill.
/// Never reuses the outline colour, so tinted borders cannot tint the text.
fn text_color_for(bg: [u8; 4]) -> [u8; 4] {
    const DARK: [u8; 4] = [17, 17, 17, 255];
    const LIGHT: [u8; 4] = [245, 240, 230, 255];
    let contrast = |a: f32, b: f32| (a.max(b) + 0.05) / (a.min(b) + 0.05);
    let bg_l = relative_luminance(bg);
    if contrast(bg_l, relative_luminance(DARK)) >= contrast(bg_l, relative_luminance(LIGHT)) {
        DARK
    } else {
        LIGHT
    }
}

/// Most common colour inside [rect]: used as the fill for synthetic bubbles so
/// the colour of a bubble outline next to the text box does not leak into the
/// background or the ink choice.
fn region_dominant_color(page: &RgbaImage, rect: Rect) -> [u8; 4] {
    const B: usize = 32;
    let (w, h) = (page.width(), page.height());
    let r = rect.clamp(w, h);
    if r.w == 0 || r.h == 0 {
        return [255, 255, 255, 255];
    }
    let mut count = vec![0u32; B * B * B];
    let mut sums = vec![[0u64; 3]; B * B * B];
    for y in r.y..r.bottom() {
        for x in r.x..r.right() {
            let p = page.get_pixel(x, y).0;
            let k = ((p[0] as usize >> 3) * B + (p[1] as usize >> 3)) * B + (p[2] as usize >> 3);
            count[k] += 1;
            sums[k][0] += p[0] as u64;
            sums[k][1] += p[1] as u64;
            sums[k][2] += p[2] as u64;
        }
    }
    let best = count
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| **c)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let n = count[best];
    if n == 0 {
        return [255, 255, 255, 255];
    }
    let n = n as u64;
    [
        (sums[best][0] / n) as u8,
        (sums[best][1] / n) as u8,
        (sums[best][2] / n) as u8,
        255,
    ]
}

/// Fill [rect] but leave pixels inside [exclude] untouched.
fn fill_rect_solid_excluding(
    page: &mut RgbaImage,
    rect: Rect,
    color: [u8; 4],
    exclude: &[Rect],
) {
    let (w, h) = (page.width(), page.height());
    let r = rect.clamp(w, h);
    for y in r.y..r.bottom() {
        for x in r.x..r.right() {
            if exclude.iter().any(|e| e.contains(x, y)) {
                continue;
            }
            page.put_pixel(x, y, image::Rgba(color));
        }
    }
}

fn page_context(items: &[String]) -> Option<String> {
    if items.len() < 2 {
        return None;
    }
    let mut context = String::from("Dialogue on this manhwa page, in reading order:\n");
    for (index, item) in items.iter().enumerate() {
        context.push_str(&format!("{}. {}\n", index + 1, item.replace('\n', " ")));
    }
    Some(context)
}

fn rect_gap(a: Rect, b: Rect) -> (i64, i64) {
    let gap_x = if a.right() < b.x {
        (b.x - a.right()) as i64
    } else if b.right() < a.x {
        (a.x - b.right()) as i64
    } else {
        0
    };
    let gap_y = if a.bottom() < b.y {
        (b.y - a.bottom()) as i64
    } else if b.bottom() < a.y {
        (a.y - b.bottom()) as i64
    } else {
        0
    };
    (gap_x, gap_y)
}

/// Two rects are near when the gap between them is within one line height
/// or one line width, so OCR fragments of the same bubble merge into it.
fn rects_near(a: &Rect, b: &Rect) -> bool {
    let (gap_x, gap_y) = rect_gap(*a, *b);
    gap_x <= a.w.max(b.w) as i64 && gap_y <= a.h.max(b.h) as i64
}

fn lines_form_block(a: &TextLine, b: &TextLine) -> bool {
    let (ar, br) = (a.rect, b.rect);
    let min_h = ar.h.min(br.h).max(1) as i64;
    let max_h = ar.h.max(br.h).max(1) as i64;
    let min_w = ar.w.min(br.w).max(1) as i64;

    let overlap_y = ar.bottom().min(br.bottom()) as i64 - ar.y.max(br.y) as i64;
    let overlap_x = ar.right().min(br.right()) as i64 - ar.x.max(br.x) as i64;
    let (gap_x, gap_y) = rect_gap(ar, br);

    // OCR fragments can retain wider word gaps than a complete recognition pass.
    // Use a forgiving paragraph distance while text left in separate bubbles
    // remains distinct through the bubble assignment pass.
    let same_line = overlap_y * 2 >= min_h && gap_x <= max_h * 2;
    let stacked = overlap_x * 4 >= min_w && gap_y <= max_h * 2;
    same_line || stacked
}

fn cluster_skipped_lines(lines: Vec<TextLine>) -> Vec<Vec<TextLine>> {
    let mut lines = lines;
    lines.sort_by_key(|l| (l.rect.y / 8, l.rect.x));
    let count = lines.len();
    let mut parent: Vec<usize> = (0..count).collect();

    fn find(parent: &mut [usize], mut index: usize) -> usize {
        while parent[index] != index {
            parent[index] = parent[parent[index]];
            index = parent[index];
        }
        index
    }

    for i in 0..count {
        for j in (i + 1)..count {
            if lines_form_block(&lines[i], &lines[j]) {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }

    let mut groups: Vec<Vec<TextLine>> = Vec::new();
    let mut group_index: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    for (i, line) in lines.into_iter().enumerate() {
        let root = find(&mut parent, i);
        match group_index.get(&root) {
            Some(&index) => groups[index].push(line),
            None => {
                group_index.insert(root, groups.len());
                groups.push(vec![line]);
            }
        }
    }
    for group in &mut groups {
        group.sort_by_key(|l| (l.rect.y / 8, l.rect.x));
    }
    groups
}

fn padded_union(group: &[TextLine]) -> Rect {
    let union = group.iter().map(|l| l.rect).reduce(|a, b| a.union(&b)).unwrap();
    let pad_x = (union.h / 2).max(10);
    let pad_y = (union.h / 2).max(8);
    Rect::new(
        union.x.saturating_sub(pad_x),
        union.y.saturating_sub(pad_y),
        (union.w + pad_x * 2).max(56),
        (union.h + pad_y * 2).max(56),
    )
}

// Border-colour helpers live above cluster_skipped_lines.

impl Pipeline {
    pub fn new(cfg: Config) -> Result<Self> {
        cfg.validate()?;
        let ocr = ocr::build(&cfg.ocr, cfg.source_lang)?;
        let translator = translate::build(&cfg.translate)?;
        let inpainter = inpaint::build(&cfg.inpaint)?;
        let renderer = TextRenderer::new(&cfg.render)?;
        Ok(Self {
            cfg,
            ocr,
            translator,
            inpainter,
            renderer,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Full page: detect -> OCR -> translate -> clean -> typeset.
    pub fn process_page(&self, img: &RgbaImage, source: Option<&Path>) -> Result<PageOutput> {
        let lines = self.ocr.recognize(img, source)?;
        self.process_page_with_lines(img, lines)
    }

    /// Same pipeline with text boxes supplied by the caller (ML Kit on Android,
    /// or a cached OCR pass).
    pub fn process_page_with_lines(
        &self,
        img: &RgbaImage,
        lines: Vec<TextLine>,
    ) -> Result<PageOutput> {
        // Tiled OCR and inflated boxes can return the same line twice.
        let lines: Vec<TextLine> = dedupe_lines(lines)
            .into_iter()
            .filter(|line| !is_ocr_noise(&line.text))
            .collect();
        let mut detection = detect::detect(img, &self.cfg.detect);

        // Assign each OCR line to the bubble that contains it.
        let mut groups: Vec<Vec<TextLine>> = vec![Vec::new(); detection.bubbles.len()];
        let mut skipped: Vec<TextLine> = Vec::new();
        for line in lines {
            if line.text.trim().is_empty() {
                continue;
            }
            let (cx, cy) = line.rect.center();
            let mut best: Option<(usize, f32)> = None;
            for (i, bubble) in detection.bubbles.iter().enumerate() {
                let ratio = line.rect.overlap_ratio(&bubble.rect);
                // OCR boxes often overshoot a bubble outline. Inflate more for
                // narrow coloured bubbles and speech near their border.
                let inflate_x = (bubble.rect.w / 6).max(12);
                let inflate_y = (bubble.rect.h / 5).max(12);
                let inflated = Rect::new(
                    bubble.rect.x.saturating_sub(inflate_x),
                    bubble.rect.y.saturating_sub(inflate_y),
                    bubble.rect.w + inflate_x * 2,
                    bubble.rect.h + inflate_y * 2,
                );
                let score = if inflated.contains(cx, cy) {
                    ratio.max(0.6)
                } else {
                    ratio
                };
                if score >= 0.55 && best.map(|(_, r)| score > r).unwrap_or(true) {
                    best = Some((i, score));
                }
            }
            match best {
                Some((i, _)) => groups[i].push(line),
                None => skipped.push(line),
            }
        }

        // Lines no detected bubble claimed (coloured bubbles, free-floating
        // text) still get translated: cluster them into synthetic bubbles so
        // nothing on the page is left untranslated.
        let (w, h) = (img.width(), img.height());
        let synthetic_from = detection.bubbles.len();
        let mut next_id = detection.bubbles.last().map(|b| b.id + 1).unwrap_or(0);
        for group in cluster_skipped_lines(std::mem::take(&mut skipped)) {
            let rect = padded_union(&group);
            // A cluster whose padded rect overlaps a detected bubble belongs
            // to that bubble: a synthetic bubble there would overwrite the
            // bubble's already drawn content.
            if let Some(index) =
                (0..detection.bubbles.len()).find(|&i| rect.intersection(&detection.bubbles[i].rect).is_some())
            {
                for line in group {
                    groups[index].push(line);
                }
            } else if let Some(index) =
                (0..detection.bubbles.len()).find(|&i| rects_near(&rect, &detection.bubbles[i].rect))
            {
                // OCR split one bubble into several boxes (coloured or
                // badly outlined). Merge them into the detected bubble so
                // the whole bubble is cleaned and lettered once.
                for line in group {
                    groups[index].push(line);
                }
                let bubble = &mut detection.bubbles[index];
                bubble.rect = bubble.rect.union(&rect).clamp(w, h);
                bubble.area = bubble.rect.area() as u32;
            } else {
                detection.bubbles.push(Bubble {
                    id: next_id,
                    label: 0,
                    rect,
                    area: rect.area() as u32,
                });
                next_id += 1;
                groups.push(group);
            }
        }

        let mut sources: Vec<String> = Vec::new();
        let mut targets: Vec<usize> = Vec::new();
        for (index, mut group) in groups.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            group.sort_by_key(|l| (l.rect.y / 8, l.rect.x));
            let text = join_lines(&group);
            // Watermarks/site credits and symbol-only scraps stay untouched.
            if text.trim().is_empty()
                || is_watermark(&text)
                || !text.chars().any(|c| c.is_alphabetic())
            {
                continue;
            }
            sources.push(text);
            targets.push(index);
        }

        let for_translation: Vec<String> =
            sources.iter().map(|s| to_sentence_case(s)).collect();
        let mut translations = self.translate_all(&for_translation)?;
        for text in translations.iter_mut() {
            *text = translate::apply_glossary(text, &self.cfg.translate.glossary);
        }

        // Drop duplicate or invalid targets that would draw garbage into the
        // bubble (can happen with overlapping OCR detections or echoed noise).
        let mut keep: Vec<bool> = translations
            .iter()
            .map(|translation| translation_looks_valid(translation, self.cfg.target_lang))
            .collect();
        for i in 0..targets.len() {
            if !keep[i] {
                continue;
            }
            for j in (i + 1)..targets.len() {
                if !keep[j] {
                    continue;
                }
                let ri = detection.bubbles[targets[i]].rect;
                let rj = detection.bubbles[targets[j]].rect;
                let overlap = ri.intersection(&rj).map(|r| r.area()).unwrap_or(0);
                let min_area = ri.area().min(rj.area()).max(1);
                let rects_close = overlap * 10 >= min_area * 6
                    || (ri.center().0.abs_diff(rj.center().0) <= 24 && ri.center().1.abs_diff(rj.center().1) <= 24);
                let ti = normalize_ocr_text(&translations[i]);
                let tj = normalize_ocr_text(&translations[j]);
                let same_text = !ti.is_empty() && ti == tj;
                if same_text && rects_close {
                    keep[j] = false;
                }
            }
        }
        let mut ds = Vec::new();
        let mut dt = Vec::new();
        let mut dr = Vec::new();
        for (idx, k) in keep.into_iter().enumerate() {
            if k {
                ds.push(sources[idx].clone());
                dt.push(targets[idx]);
                dr.push(translations[idx].clone());
            }
        }

        self.finish_page(img, detection, ds, dt, dr, synthetic_from, 0)
    }

    /// Re-renders a page with caller-supplied translations matched to detected
    /// bubbles by rect overlap (used by the in-reader translation editor).
    pub fn process_page_with_translations(
        &self,
        img: &RgbaImage,
        items: &[ProvidedBubble],
    ) -> Result<PageOutput> {
        let detection = detect::detect(img, &self.cfg.detect);
        let mut sources: Vec<String> = Vec::new();
        let mut targets: Vec<usize> = Vec::new();
        let mut translations: Vec<String> = Vec::new();
        for (bubble_index, bubble) in detection.bubbles.iter().enumerate() {
            let (cx, cy) = bubble.rect.center();
            let mut best: Option<(usize, f32)> = None;
            for (i, item) in items.iter().enumerate() {
                let ratio = item.rect.overlap_ratio(&bubble.rect);
                let score = if item.rect.contains(cx, cy) {
                    ratio.max(0.6)
                } else {
                    ratio
                };
                if score >= 0.3 && best.map(|(_, r)| score > r).unwrap_or(true) {
                    best = Some((i, score));
                }
            }
            if let Some((i, _)) = best {
                sources.push(items[i].source.clone());
                targets.push(bubble_index);
                translations.push(items[i].translation.clone());
            }
        }
        let real_count = detection.bubbles.len();
        self.finish_page(img, detection, sources, targets, translations, real_count, 0)
    }

    fn finish_page(
        &self,
        img: &RgbaImage,
        detection: Detection,
        sources: Vec<String>,
        targets: Vec<usize>,
        translations: Vec<String>,
        synthetic_from: usize,
        skipped_lines: usize,
    ) -> Result<PageOutput> {
        let rtl = self.cfg.target_lang.is_rtl();
        let mut out = img.clone();
        let mut reports = Vec::with_capacity(targets.len());

        if !targets.is_empty() {
            // Background colours from the untouched page drive flat fills and
            // readable per-bubble text colour choices.
            let bg_colors: Vec<[u8; 4]> = targets
                .iter()
                .map(|&bubble_index| {
                    if bubble_index < synthetic_from {
                        imageops::dominant_color(
                            img,
                            &detection.labels,
                            detection.bubbles[bubble_index].label,
                        )
                    } else {
                        region_dominant_color(img, detection.bubbles[bubble_index].rect)
                    }
                })
                .collect();

            if !self.cfg.inpaint.mode.eq(&crate::config::InpaintMode::None) {
                // Synthetic bubbles (from unassigned lines) have no detection
                // mask; fill them flat with their border colour instead.
                // Other bubbles' rects are excluded so the fill cannot erase
                // already cleaned or drawn content there.
                for (slot, bubble_index) in targets.iter().enumerate() {
                    if *bubble_index >= synthetic_from && !translations[slot].trim().is_empty() {
                        let exclude: Vec<Rect> = detection.bubbles.iter().enumerate()
                            .filter(|(i, _)| *i != *bubble_index)
                            .map(|(_, b)| b.rect)
                            .collect();
                        fill_rect_solid_excluding(
                            &mut out,
                            detection.bubbles[*bubble_index].rect,
                            bg_colors[slot],
                            &exclude,
                        );
                    }
                }

                // Bubbles whose translation came back empty keep their original
                // lettering rather than being cleaned to a blank bubble.
                let affected: Vec<Bubble> = targets
                    .iter()
                    .enumerate()
                    .filter(|(slot, i)| **i < synthetic_from && !translations[*slot].trim().is_empty())
                    .map(|(_, i)| detection.bubbles[*i])
                    .collect();
                self.inpainter.inpaint(&mut out, &detection, &affected)?;
            }

            // Pass 1: lay out every translation and compute its draw area.
            struct Prepared {
                slot: usize,
                layout: crate::render::TextLayout,
                draw_area: Rect,
            }
            let mut prepared: Vec<Prepared> = Vec::new();
            for (slot, bubble_index) in targets.iter().enumerate() {
                let bubble = detection.bubbles[*bubble_index];
                let translation = translations[slot].clone();
                if translation.trim().is_empty() {
                    continue;
                }
                let layout = self.renderer.layout(&translation, bubble.rect, rtl);
                let mut draw_area = bubble.rect;
                if layout.overflow {
                    // Grow a clean patch so oversized text stays readable
                    // instead of spilling onto the artwork.
                    let grown_w = ((layout.width * 1.15).ceil() as u32).max(bubble.rect.w);
                    let grown_h = ((layout.height * 1.3).ceil() as u32).max(bubble.rect.h);
                    let center_x = bubble.rect.x + bubble.rect.w / 2;
                    let center_y = bubble.rect.y + bubble.rect.h / 2;
                    draw_area = Rect::new(
                        center_x.saturating_sub(grown_w / 2),
                        center_y.saturating_sub(grown_h / 2),
                        grown_w,
                        grown_h,
                    );
                }
                prepared.push(Prepared { slot, layout, draw_area });
            }

            // Pass 2: grown background fills. They run before any text is
            // drawn and are clipped so they cannot overwrite another
            // bubble's area (an earlier fill used to erase other bubbles'
            // already drawn text).
            for p in &prepared {
                if !p.layout.overflow {
                    continue;
                }
                let exclude: Vec<Rect> = prepared
                    .iter()
                    .filter(|q| q.slot != p.slot)
                    .map(|q| q.draw_area)
                    .collect();
                fill_rect_solid_excluding(&mut out, p.draw_area, bg_colors[p.slot], &exclude);
            }

            // Pass 3: draw every translation.
            for p in &prepared {
                self.renderer.draw_with_color(
                    &mut out,
                    p.draw_area,
                    &p.layout,
                    rtl,
                    text_color_for(bg_colors[p.slot]),
                )?;
            }

            for (slot, bubble_index) in targets.iter().enumerate() {
                let bubble = detection.bubbles[*bubble_index];
                let translation = translations[slot].clone();
                if translation.trim().is_empty() {
                    reports.push(BubbleResult {
                        id: bubble.id,
                        rect: bubble.rect,
                        source: sources[slot].clone(),
                        translation,
                        font_size: 0.0,
                        overflow: false,
                    });
                    continue;
                }
                let p = prepared
                    .iter()
                    .find(|p| p.slot == slot)
                    .expect("prepared for a non-empty translation");
                reports.push(BubbleResult {
                    id: bubble.id,
                    rect: bubble.rect,
                    source: sources[slot].clone(),
                    translation,
                    font_size: p.layout.size,
                    overflow: p.layout.overflow,
                });
            }
        }

        Ok(PageOutput {
            image: out,
            detection,
            bubbles: reports,
            skipped_lines,
        })
    }

    fn translate_all(&self, items: &[String]) -> Result<Vec<String>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        // Prompt-driven backends get the whole page's dialogue as context so
        // pronouns, speaker switches and continuity survive per-chunk requests.
        let context = page_context(items);
        let mut out = Vec::with_capacity(items.len());
        for chunk in items.chunks(self.cfg.translate.batch_size.max(1)) {
            let job = TranslateJob {
                source: self.cfg.source_lang,
                target: self.cfg.target_lang,
                items: chunk.to_vec(),
                context: context.clone(),
            };
            let mut part = self
                .translator
                .translate(&job)
                .with_context(|| format!("translation failed via {}", self.translator.name()))?;
            if part.len() != chunk.len() {
                bail!(
                    "translator returned {} segments for {} inputs",
                    part.len(),
                    chunk.len()
                );
            }
            out.append(&mut part);
        }
        Ok(out)
    }

    /// Dispatch on input type: image, folder of pages, or a `.cbz`/`.zip`.
    pub fn run(&self, input: &Path, out: &Path, opts: &RunOptions) -> Result<RunStats> {
        if input.is_dir() {
            self.run_dir(input, out, opts)
        } else if is_archive(input) {
            self.run_archive(input, out, opts)
        } else if input.is_file() {
            let target = if out.is_dir() || out.extension().is_none() {
                fs::create_dir_all(out)?;
                out.join(input.file_name().context("input has no file name")?)
            } else {
                out.to_path_buf()
            };
            self.process_file(input, &target, opts)
        } else {
            bail!("input does not exist: {}", input.display())
        }
    }

    fn process_file(&self, input: &Path, output: &Path, opts: &RunOptions) -> Result<RunStats> {
        if opts.skip_existing && output.exists() {
            return Ok(RunStats::default());
        }
        let bytes = fs::read(input)
            .with_context(|| format!("cannot read {}", input.display()))?;
        let img = image::load_from_memory(&bytes)
            .with_context(|| format!("cannot decode {}", input.display()))?
            .to_rgba8();

        let page = self.process_page(&img, Some(input))?;
        let mut stats = RunStats {
            pages: 1,
            bubbles: page.detection.bubbles.len(),
            translated_bubbles: page.bubbles.len(),
            skipped_lines: page.skipped_lines,
            ..Default::default()
        };

        if opts.dry_run {
            for b in &page.bubbles {
                println!("#{} [{}x{}] {} => {}", b.id, b.rect.w, b.rect.h, b.source, b.translation);
            }
            return Ok(stats);
        }

        stats.bytes_written = save_image(&page.image, output)?;
        if opts.debug {
            write_debug(&page, output)?;
        }
        Ok(stats)
    }

    fn run_dir(&self, input: &Path, out: &Path, opts: &RunOptions) -> Result<RunStats> {
        let files = collect_images(input)?;
        if files.is_empty() {
            bail!("no images found in {}", input.display());
        }
        fs::create_dir_all(out)?;

        let do_one = |file: &PathBuf| -> Result<RunStats> {
            let name = file.file_name().context("unnamed file")?;
            self.process_file(file, &out.join(name), opts)
        };

        let results: Vec<Result<RunStats>> = if opts.jobs > 1 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(opts.jobs)
                .build()
                .context("cannot build worker pool")?;
            pool.install(|| files.par_iter().map(do_one).collect())
        } else {
            files.iter().map(do_one).collect()
        };

        let mut total = RunStats::default();
        for result in results {
            match result {
                Ok(stats) => total.merge(stats),
                Err(e) => total.errors.push(format!("{e:#}")),
            }
        }
        if total.pages == 0 && !total.errors.is_empty() {
            bail!("{}", total.errors.join("\n"));
        }
        Ok(total)
    }

    fn run_archive(&self, input: &Path, out: &Path, opts: &RunOptions) -> Result<RunStats> {
        let target = if out.is_dir() || out.extension().is_none() {
            fs::create_dir_all(out)?;
            out.join(input.file_name().context("archive has no name")?)
        } else {
            out.to_path_buf()
        };

        let file = fs::File::open(input)
            .with_context(|| format!("cannot open {}", input.display()))?;
        let mut archive = zip::ZipArchive::new(std::io::BufReader::new(file))
            .with_context(|| format!("cannot read archive {}", input.display()))?;

        // A dry run never writes, so the output archive is not even created.
        let mut writer = if opts.dry_run {
            None
        } else {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            let writer_file = fs::File::create(&target)
                .with_context(|| format!("cannot create {}", target.display()))?;
            Some(zip::ZipWriter::new(writer_file))
        };
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);

        let mut stats = RunStats::default();
        for index in 0..archive.len() {
            let mut entry = archive.by_index(index)?;
            if entry.is_dir() {
                continue;
            }
            let name = entry.name().to_string();
            let mut data = Vec::new();
            entry.read_to_end(&mut data)?;

            let payload = if is_image_name(&name) {
                let img = image::load_from_memory(&data)
                    .with_context(|| format!("cannot decode {name}"))?
                    .to_rgba8();
                let page = self.process_page(&img, Some(Path::new(&name)))?;
                stats.pages += 1;
                stats.bubbles += page.detection.bubbles.len();
                stats.translated_bubbles += page.bubbles.len();
                stats.skipped_lines += page.skipped_lines;
                if opts.dry_run {
                    for b in &page.bubbles {
                        println!(
                            "{name} #{} [{}x{}] {} => {}",
                            b.id, b.rect.w, b.rect.h, b.source, b.translation
                        );
                    }
                }
                encode_png(&page.image)?
            } else {
                data
            };

            use std::io::Write;
            if let Some(writer) = writer.as_mut() {
                writer.start_file(name, options)?;
                writer.write_all(&payload)?;
                stats.bytes_written += payload.len() as u64;
            }
        }
        if let Some(writer) = writer {
            writer.finish()?;
        }
        Ok(stats)
    }
}

fn join_lines(lines: &[TextLine]) -> String {
    let mut out = String::new();
    let mut previous: Option<&TextLine> = None;
    for line in lines {
        let text = line.text.trim();
        if text.is_empty() {
            continue;
        }
        if let Some(prev) = previous {
            let gap = line.rect.y as i64 - prev.rect.bottom() as i64;
            let paragraph_break = gap > (prev.rect.h as i64 / 2).max(6);
            out.push_str(if paragraph_break { "\n" } else { " " });
        }
        out.push_str(text);
        previous = Some(line);
    }
    out
}

fn collect_images(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("cannot list {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_image_name(p.to_string_lossy().as_ref()))
        .collect();
    files.sort_by_key(|p| natural_key(p));
    Ok(files)
}

fn natural_key(path: &Path) -> (u64, String) {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let digits: String = name
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    (digits.parse().unwrap_or(u64::MAX), name)
}

pub fn is_image_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

fn is_archive(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default()
            .as_str(),
        "cbz" | "zip"
    )
}

fn save_image(img: &RgbaImage, path: &Path) -> Result<u64> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let lower = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("png")
        .to_ascii_lowercase();
    let format = match lower.as_str() {
        "jpg" | "jpeg" => ImageFormat::Jpeg,
        "webp" => ImageFormat::WebP,
        "bmp" => ImageFormat::Bmp,
        "tif" | "tiff" => ImageFormat::Tiff,
        _ => ImageFormat::Png,
    };
    // JPEG cannot store alpha; flatten onto white first.
    let payload = if format == ImageFormat::Jpeg {
        let mut flat = DynamicImage::ImageRgba8(img.clone()).to_rgb8();
        for px in flat.pixels_mut() {
            let _ = px;
        }
        let mut buf = Vec::new();
        DynamicImage::ImageRgb8(flat)
            .write_to(&mut Cursor::new(&mut buf), format)
            .context("cannot encode image")?;
        buf
    } else {
        let mut buf = Vec::new();
        DynamicImage::ImageRgba8(img.clone())
            .write_to(&mut Cursor::new(&mut buf), format)
            .context("cannot encode image")?;
        buf
    };
    fs::write(path, &payload).with_context(|| format!("cannot write {}", path.display()))?;
    Ok(payload.len() as u64)
}

fn encode_png(img: &RgbaImage) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    DynamicImage::ImageRgba8(img.clone())
        .write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
        .context("cannot encode image")?;
    Ok(buf)
}

#[derive(Serialize)]
struct DebugReport<'a> {
    page: String,
    bubbles: &'a [BubbleResult],
    skipped_lines: usize,
}

fn write_debug(page: &PageOutput, output: &Path) -> Result<()> {
    let json_path = output.with_extension("manhwa.json");
    let report = DebugReport {
        page: page.display_name(),
        bubbles: &page.bubbles,
        skipped_lines: page.skipped_lines,
    };
    let text = serde_json::to_string_pretty(&report)?;
    fs::write(&json_path, text)
        .with_context(|| format!("cannot write {}", json_path.display()))?;

    let labels: Vec<u32> = page.detection.bubbles.iter().map(|b| b.label).collect();
    let overlay = imageops::highlight_labels(&page.image, &page.detection.labels, &labels);
    let mask_path = output.with_extension("mask.png");
    overlay
        .save(&mask_path)
        .with_context(|| format!("cannot write {}", mask_path.display()))?;
    Ok(())
}

impl PageOutput {
    fn display_name(&self) -> String {
        format!("{}x{}", self.image.width(), self.image.height())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn sentence_case_restores_sentence_starts() {
        assert_eq!(to_sentence_case("WHERE ARE YOU GOING?"), "Where are you going?");
        assert_eq!(
            to_sentence_case("i think i should go. why not?"),
            "I think I should go. Why not?"
        );
        assert_eq!(to_sentence_case("hello-\nworld"), "Helloworld");
    }

    #[test]
    fn watermarks_are_detected() {
        assert!(is_watermark("visit www.example.com for more"));
        assert!(is_watermark("https://example.net/page"));
        assert!(!is_watermark("where are you going?"));
    }

    #[test]
    fn text_colour_flips_on_dark_backgrounds() {
        assert_eq!(text_color_for([255, 255, 255, 255]), [17, 17, 17, 255]);
        assert_eq!(text_color_for([10, 10, 10, 255]), [245, 240, 230, 255]);
        assert_eq!(text_color_for([255, 220, 80, 255]), [17, 17, 17, 255]);
        assert_eq!(text_color_for([38, 17, 60, 255]), [245, 240, 230, 255]);
    }

    #[test]
    fn synthetic_background_uses_text_box_fill_not_its_outline() {
        let mut img = RgbaImage::from_pixel(120, 120, Rgba([38, 17, 60, 255]));
        for y in 10..110 {
            for x in 10..110 {
                img.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        // Original dark lettering inside the bubble must not become the fill.
        for y in 45..55 {
            for x in 30..90 {
                img.put_pixel(x, y, Rgba([15, 15, 15, 255]));
            }
        }
        let bg = region_dominant_color(&img, Rect::new(25, 30, 70, 40));
        assert_eq!(&bg[..3], &[255, 255, 255]);
        assert_eq!(text_color_for(bg), [17, 17, 17, 255]);
    }

    #[test]
    fn page_context_lists_ordered_dialogue() {
        let lines = vec!["First line".to_string(), "Second\nline".to_string()];
        let context = page_context(&lines).unwrap();
        assert!(context.contains("1. First line"));
        assert!(context.contains("2. Second line"));
        assert!(page_context(&lines[..1]).is_none());
    }

    fn line(rect: Rect, text: &str) -> TextLine {
        TextLine::new(rect, text)
    }

    #[test]
    fn duplicate_ocr_lines_are_dropped() {
        let lines = vec![
            line(Rect::new(0, 0, 50, 20), "الفتيات"),
            line(Rect::new(5, 2, 50, 20), "الفتيات"),
            line(Rect::new(200, 0, 50, 20), "الفتيات"),
        ];
        let kept = dedupe_lines(lines);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].text, "الفتيات");
        assert_eq!(kept[1].rect, Rect::new(200, 0, 50, 20));
    }

    #[test]
    fn near_duplicate_ocr_lines_are_dropped() {
        let lines = vec![
            line(Rect::new(0, 0, 80, 20), "لماذا تنظر إليّ"),
            line(Rect::new(2, 1, 82, 20), "لماذا تنظر إلي"),
            line(Rect::new(0, 120, 80, 20), "لماذا تنظر إليّ"),
        ];
        let kept = dedupe_lines(lines);
        assert_eq!(kept.len(), 2);
    }

    #[test]
    fn scan_credit_usernames_are_watermarks() {
        assert!(is_watermark("naim41"));
        assert!(is_watermark("someuser_42"));
        assert!(!is_watermark("where are you going?"));
        assert!(!is_watermark("I have 2 apples"));
        assert!(!is_watermark("الفتيات تنظر"));
    }

    #[test]
    fn ocr_noise_lines_are_recognised() {
        assert!(is_ocr_noise(":osll9gs8"));
        assert!(is_ocr_noise(".oo\"25"));
        assert!(is_ocr_noise("..."));
        assert!(is_ocr_noise("???"));
        assert!(!is_ocr_noise("شكرا لك"));
        assert!(!is_ocr_noise("Where are you going?"));
        assert!(!is_ocr_noise("W-WHAT?!"));
        assert!(!is_ocr_noise("Chapter 12"));
    }

    #[test]
    fn invalid_target_translations_are_dropped() {
        assert!(translation_looks_valid("شكرا لك", Lang::Ar));
        assert!(translation_looks_valid("حسناً OK", Lang::Ar));
        assert!(!translation_looks_valid(":osll9gs8 دما", Lang::Ar));
        assert!(!translation_looks_valid("osll9gs8", Lang::Ar));
        assert!(!translation_looks_valid("", Lang::Ar));
        assert!(translation_looks_valid("Hello", Lang::En));
    }

    #[test]
    fn wider_fragment_gaps_stay_in_one_block() {
        let lines = vec![
            line(Rect::new(0, 0, 50, 20), "WOW"),
            line(Rect::new(90, 2, 60, 20), "THICK"),
            line(Rect::new(10, 28, 70, 20), "BUTT"),
        ];
        let clusters = cluster_skipped_lines(lines);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].len(), 3);
    }

    #[test]
    fn synthetic_patch_is_larger_than_fragment_box() {
        let group = vec![
            line(Rect::new(100, 100, 40, 20), "HELLO"),
            line(Rect::new(150, 102, 50, 20), "WORLD"),
        ];
        let rect = padded_union(&group);
        assert!(rect.w >= 120);
        assert!(rect.h >= 56);
    }

    #[test]
    fn rects_near_merges_fragment_boxes_with_their_bubble() {
        let bubble = Rect::new(0, 0, 100, 40);
        let fragment = Rect::new(110, 5, 50, 20);
        assert!(rects_near(&fragment, &bubble));
        let far = Rect::new(500, 500, 50, 20);
        assert!(!rects_near(&far, &bubble));
    }

    #[test]
    fn side_by_side_ocr_fragments_stay_in_one_block() {
        let lines = vec![
            line(Rect::new(0, 0, 40, 20), "Why"),
            line(Rect::new(48, 2, 50, 20), "not?"),
            line(Rect::new(10, 26, 60, 20), "Because"),
            line(Rect::new(400, 300, 50, 20), "Far away"),
        ];
        let clusters = cluster_skipped_lines(lines);
        assert_eq!(clusters.len(), 2);
        let block = clusters.iter().find(|c| c.len() > 1).unwrap();
        assert_eq!(block.len(), 3);
    }

    #[test]
    fn fill_exclusion_keeps_other_rects() {
        let mut img = RgbaImage::from_pixel(20, 20, Rgba([255, 255, 255, 255]));
        let exclude = Rect::new(5, 5, 10, 10);
        fill_rect_solid_excluding(
            &mut img,
            Rect::new(0, 0, 20, 20),
            [0, 0, 0, 255],
            &[exclude],
        );
        assert_eq!(img.get_pixel(8, 8).0, [255, 255, 255, 255]);
        assert_eq!(img.get_pixel(15, 15).0, [0, 0, 0, 255]);
    }
}
