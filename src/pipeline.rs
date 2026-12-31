//! Pipeline orchestration and file/archive I/O.

use std::collections::HashMap;
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{bail, Context, Result};
use image::{DynamicImage, ImageFormat, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::detect::{self, Bubble, Detection};
use crate::imageops;
use crate::inpaint::{self, Inpainter};
use crate::ocr::{self, OcrEngine};
use crate::render::TextRenderer;
use crate::translate::cache::{default_cache_path, translation_cache_key, TranslationCache};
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
    /// Resume an interrupted chapter: pages already finished (recorded in
    /// an atomically-written progress manifest) are not processed again.
    pub resume: bool,
    /// Preview mode: process only this page (1-based, in reading order)
    /// of the chapter/folder/archive and write it as a single image.
    /// The final archive/folder output, progress manifests and
    /// checkpoints are never written, so a preview cannot disturb a
    /// real run — check the look on one page before committing a chapter.
    pub preview_page: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RunStats {
    pub pages: usize,
    pub bubbles: usize,
    pub translated_bubbles: usize,
    /// Bubbles left untranslated (overflow, empty/invalid translation, …).
    pub skipped_bubbles: usize,
    pub skipped_lines: usize,
    /// Pages reused from a previous interrupted run instead of reprocessed.
    pub resumed_pages: usize,
    pub bytes_written: u64,
    pub errors: Vec<String>,
    /// Non-fatal problems the user must see: bubbles OCR missed, invalid
    /// or empty translations kept untranslated, sanitised archive names…
    /// Previously these were silently swallowed and the page just came
    /// back partly in the source language with a success exit code.
    pub warnings: Vec<String>,
    /// Per-page breakdown behind the totals (the chapter report).
    pub page_reports: Vec<PageReport>,
}

/// One page of the chapter report: what was translated, what was skipped,
/// and every warning with its page (bubble warnings carry coordinates).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PageReport {
    pub page: String,
    pub bubbles: usize,
    pub translated: usize,
    pub skipped: usize,
    pub skipped_lines: usize,
    /// Reused from an interrupted run's progress manifest.
    #[serde(default)]
    pub resumed: bool,
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Serializable end-of-chapter summary.
#[derive(Debug, Clone, Serialize)]
pub struct ChapterReport {
    pub pages: usize,
    pub bubbles: usize,
    pub translated_bubbles: usize,
    pub skipped_bubbles: usize,
    pub skipped_lines: usize,
    pub resumed_pages: usize,
    pub bytes_written: u64,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
    pub page_reports: Vec<PageReport>,
}

impl RunStats {
    fn merge(&mut self, other: RunStats) {
        self.pages += other.pages;
        self.bubbles += other.bubbles;
        self.translated_bubbles += other.translated_bubbles;
        self.skipped_bubbles += other.skipped_bubbles;
        self.skipped_lines += other.skipped_lines;
        self.resumed_pages += other.resumed_pages;
        self.bytes_written += other.bytes_written;
        self.errors.extend(other.errors);
        self.warnings.extend(other.warnings);
        self.page_reports.extend(other.page_reports);
    }

    pub fn chapter_report(&self) -> ChapterReport {
        ChapterReport {
            pages: self.pages,
            bubbles: self.bubbles,
            translated_bubbles: self.translated_bubbles,
            skipped_bubbles: self.skipped_bubbles,
            skipped_lines: self.skipped_lines,
            resumed_pages: self.resumed_pages,
            bytes_written: self.bytes_written,
            warnings: self.warnings.clone(),
            errors: self.errors.clone(),
            page_reports: self.page_reports.clone(),
        }
    }

    /// Human-readable chapter summary, one line per page plus warnings
    /// pinned to their page.
    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "chapter: pages={} bubbles={} translated={} skipped_bubbles={} skipped_lines={} resumed={} warnings={} errors={}",
            self.pages,
            self.bubbles,
            self.translated_bubbles,
            self.skipped_bubbles,
            self.skipped_lines,
            self.resumed_pages,
            self.warnings.len(),
            self.errors.len()
        )];
        for report in &self.page_reports {
            lines.push(format!(
                "  {}: bubbles={} translated={} skipped={}{}",
                report.page,
                report.bubbles,
                report.translated,
                report.skipped,
                if report.resumed { " (resumed)" } else { "" }
            ));
            for warning in &report.warnings {
                lines.push(format!("    warning [{}]: {warning}", report.page));
            }
        }
        lines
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
    /// Set when the translation was not drawn (e.g. it overflowed the
    /// bubble even at the smallest readable size); the original
    /// lettering is left in place in that case.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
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
    pub warnings: Vec<String>,
}

pub struct Pipeline {
    cfg: Config,
    ocr: Box<dyn OcrEngine>,
    translator: Box<dyn Translator>,
    inpainter: Box<dyn Inpainter>,
    renderer: TextRenderer,
    /// Shared across pages (and worker threads) so repeated lines in a
    /// chapter are translated once.
    cache: Mutex<TranslationCache>,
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

/// One-line, length-capped error summary for warnings.
fn brief_error(error: &anyhow::Error) -> String {
    let text = format!("{error:#}").replace('\n', " ");
    if text.chars().count() > 200 {
        format!("{}…", text.chars().take(200).collect::<String>())
    } else {
        text
    }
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
        let renderer = TextRenderer::new_for_lang(&cfg.render, cfg.target_lang)?;
        let cache = TranslationCache::new(
            cfg.translate.cache,
            default_cache_path(cfg.translate.cache_path.as_deref()),
            cfg.translate.cache_max_entries,
        );
        Ok(Self {
            cfg,
            ocr,
            translator,
            inpainter,
            renderer,
            cache: Mutex::new(cache),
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
        let mut warnings: Vec<String> = Vec::new();
        let mut skipped_lines = 0usize;
        if lines.is_empty() {
            warnings.push(
                "OCR returned no text lines; page left untranslated".to_string(),
            );
        }
        // Tiled OCR and inflated boxes can return the same line twice.
        let raw_count = lines.len();
        let deduped = dedupe_lines(lines);
        if deduped.len() < raw_count {
            skipped_lines += raw_count - deduped.len();
        }
        let lines: Vec<TextLine> = deduped
            .into_iter()
            .filter(|line| {
                if is_ocr_noise(&line.text) {
                    skipped_lines += 1;
                    warnings.push(format!(
                        "dropped OCR noise line at {},{}: {:?}",
                        line.rect.x, line.rect.y, line.text
                    ));
                    false
                } else {
                    true
                }
            })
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

        for index in 0..synthetic_from {
            if groups.get(index).map(|g| g.is_empty()).unwrap_or(true) {
                let b = detection.bubbles[index];
                warnings.push(format!(
                    "bubble {} at {},{} ({}x{}) has no OCR text; left untranslated",
                    b.id, b.rect.x, b.rect.y, b.rect.w, b.rect.h
                ));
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
                if !text.trim().is_empty() {
                    skipped_lines += group.len();
                    warnings.push(format!(
                        "bubble {} left untranslated (watermark or symbol-only): {:?}",
                        detection.bubbles[index].id, text
                    ));
                }
                continue;
            }
            sources.push(text);
            targets.push(index);
        }

        let for_translation: Vec<String> =
            sources.iter().map(|s| to_sentence_case(s)).collect();
        let mut translations = self.translate_all(&for_translation, &mut warnings)?;
        for text in translations.iter_mut() {
            *text = translate::apply_glossary(text, &self.cfg.translate.glossary);
        }

        // Invalid translations are kept as reports with a warning and
        // their bubble is neither cleaned nor drawn over, instead of
        // being dropped silently (the page looked "done" with source
        // text still in it). Duplicates from overlapping detections are
        // dropped, also with a warning.
        let mut slot_warnings: Vec<Option<String>> = translations
            .iter()
            .map(|translation| {
                if translation_looks_valid(translation, self.cfg.target_lang) {
                    None
                } else {
                    Some(format!(
                        "invalid or empty translation {translation:?}; original lettering kept"
                    ))
                }
            })
            .collect();
        let mut keep: Vec<bool> = vec![true; targets.len()];
        for i in 0..targets.len() {
            if slot_warnings[i].is_some() {
                continue;
            }
            for j in (i + 1)..targets.len() {
                if !keep[j] || slot_warnings[j].is_some() {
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
                    warnings.push(format!(
                        "duplicate translation for bubble {} dropped (same text as bubble {})",
                        detection.bubbles[targets[j]].id,
                        detection.bubbles[targets[i]].id
                    ));
                }
            }
        }
        let mut ds = Vec::new();
        let mut dt = Vec::new();
        let mut dr = Vec::new();
        let mut dw = Vec::new();
        for (idx, k) in keep.into_iter().enumerate() {
            if k {
                ds.push(sources[idx].clone());
                dt.push(targets[idx]);
                dr.push(translations[idx].clone());
                dw.push(slot_warnings[idx].take());
            }
        }

        self.finish_page(img, detection, ds, dt, dr, dw, synthetic_from, skipped_lines, warnings)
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
        let mut warnings: Vec<String> = Vec::new();
        let mut used = vec![false; items.len()];
        for (bubble_index, bubble) in detection.bubbles.iter().enumerate() {
            let (cx, cy) = bubble.rect.center();
            let mut best: Option<(usize, f32)> = None;
            for (i, item) in items.iter().enumerate() {
                if used[i] {
                    continue;
                }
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
            match best {
                Some((i, _)) => {
                    used[i] = true;
                    sources.push(items[i].source.clone());
                    targets.push(bubble_index);
                    translations.push(items[i].translation.clone());
                }
                None => warnings.push(format!(
                    "bubble {} at {},{} has no supplied translation; left as-is",
                    bubble.id, bubble.rect.x, bubble.rect.y
                )),
            }
        }
        for (i, item) in items.iter().enumerate() {
            if !used[i] {
                warnings.push(format!(
                    "supplied translation {} at {},{} matched no detected bubble; not drawn",
                    i, item.rect.x, item.rect.y
                ));
            }
        }
        let real_count = detection.bubbles.len();
        let slot_warnings = vec![None; translations.len()];
        self.finish_page(
            img,
            detection,
            sources,
            targets,
            translations,
            slot_warnings,
            real_count,
            0,
            warnings,
        )
    }

    fn finish_page(
        &self,
        img: &RgbaImage,
        detection: Detection,
        sources: Vec<String>,
        targets: Vec<usize>,
        translations: Vec<String>,
        slot_warnings: Vec<Option<String>>,
        synthetic_from: usize,
        skipped_lines: usize,
        mut warnings: Vec<String>,
    ) -> Result<PageOutput> {
        if let Some(warning) = self.renderer.font_warning() {
            warnings.insert(0, warning.to_string());
        }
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

            // Lay out first: a translation that still overflows at the
            // smallest readable size is skipped entirely — its bubble is
            // neither cleaned nor drawn over, so the original lettering
            // survives and the report carries a warning instead of the
            // page showing clipped text.
            struct Prepared {
                slot: usize,
                layout: crate::render::TextLayout,
            }
            let mut prepared: Vec<Prepared> = Vec::new();
            for (slot, bubble_index) in targets.iter().enumerate() {
                let bubble = detection.bubbles[*bubble_index];
                if translations[slot].trim().is_empty() || slot_warnings[slot].is_some() {
                    continue;
                }
                let layout = self.renderer.layout(&translations[slot], bubble.rect, rtl);
                if layout.overflow {
                    log::warn!(
                        "bubble {}: translation overflows {}x{} even at {:.1}px; \
                         keeping original lettering",
                        bubble.id,
                        bubble.rect.w,
                        bubble.rect.h,
                        layout.size
                    );
                }
                prepared.push(Prepared { slot, layout });
            }
            let drawable = |slot: usize| {
                slot_warnings[slot].is_none()
                    && prepared
                        .iter()
                        .any(|p| p.slot == slot && !p.layout.overflow)
            };

            if !self.cfg.inpaint.mode.eq(&crate::config::InpaintMode::None) {
                // Synthetic bubbles (from unassigned lines) have no detection
                // mask; fill them flat with their border colour instead.
                // Other bubbles' rects are excluded so the fill cannot erase
                // already cleaned or drawn content there.
                for (slot, bubble_index) in targets.iter().enumerate() {
                    if *bubble_index >= synthetic_from && drawable(slot) {
                        let exclude: Vec<Rect> = detection.bubbles.iter().enumerate()
                            .filter(|(i, _)| *i != *bubble_index)
                            .map(|(_, b)| b.rect)
                            .collect();
                        inpaint::fill_synthetic(
                            &mut out,
                            detection.bubbles[*bubble_index].rect,
                            bg_colors[slot],
                            &exclude,
                        );
                    }
                }

                // Bubbles whose translation came back empty — or that
                // overflow and will be skipped — keep their original
                // lettering rather than being cleaned to a blank bubble.
                let affected: Vec<Bubble> = targets
                    .iter()
                    .enumerate()
                    .filter(|(slot, i)| **i < synthetic_from && drawable(*slot))
                    .map(|(_, i)| detection.bubbles[*i])
                    .collect();
                self.inpainter.inpaint(&mut out, &detection, &affected)?;
            }

            // Draw every translation that fits; overflow bubbles were
            // already reported above and keep their original lettering.
            for p in &prepared {
                if p.layout.overflow {
                    continue;
                }
                let bubble = detection.bubbles[targets[p.slot]];
                self.renderer.draw_with_color(
                    &mut out,
                    bubble.rect,
                    &p.layout,
                    rtl,
                    text_color_for(bg_colors[p.slot]),
                )?;
            }

            for (slot, bubble_index) in targets.iter().enumerate() {
                let bubble = detection.bubbles[*bubble_index];
                let translation = translations[slot].clone();
                if translation.trim().is_empty() || slot_warnings[slot].is_some() {
                    let warning = slot_warnings[slot].clone().or_else(|| {
                        Some(
                            "translation came back empty; original lettering kept"
                                .to_string(),
                        )
                    });
                    if let Some(w) = &warning {
                        warnings.push(format!("bubble {}: {w}", bubble.id));
                    }
                    reports.push(BubbleResult {
                        id: bubble.id,
                        rect: bubble.rect,
                        source: sources[slot].clone(),
                        translation,
                        font_size: 0.0,
                        overflow: false,
                        warning,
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
                    warning: p.layout.overflow.then(|| {
                        let w = format!(
                            "translation does not fit {}x{} bubble even at {:.1}px; \
                             original lettering kept",
                            bubble.rect.w, bubble.rect.h, p.layout.size
                        );
                        warnings.push(format!("bubble {}: {w}", bubble.id));
                        w
                    }),
                });
            }
        }

        Ok(PageOutput {
            image: out,
            detection,
            bubbles: reports,
            skipped_lines,
            warnings,
        })
    }

    /// Translate a page's bubbles.
    ///
    /// * Identical lines are deduplicated and served from the local cache
    ///   (same text + languages + style + glossary) instead of being sent
    ///   to the provider again.
    /// * Backends that support context get the page's whole dialogue in
    ///   reading order, so pronouns, speaker switches and names stay
    ///   consistent; if a contextual request fails (or returns the wrong
    ///   segment count) its segments are retried individually without
    ///   context and a warning is recorded, instead of failing the page.
    fn translate_all(&self, items: &[String], warnings: &mut Vec<String>) -> Result<Vec<String>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let identity = self.cache_identity();
        let keys: Vec<String> = items
            .iter()
            .map(|item| {
                translation_cache_key(
                    &identity,
                    self.cfg.source_lang,
                    self.cfg.target_lang,
                    self.cfg.translate.style_prompt.as_deref(),
                    &self.cfg.translate.glossary,
                    item,
                )
            })
            .collect();

        // Deduplicate identical lines on the page, then consult the cache.
        let mut unique_of: HashMap<&str, usize> = HashMap::new();
        let mut unique: Vec<usize> = Vec::new(); // item indices, first occurrence
        for (index, key) in keys.iter().enumerate() {
            if !unique_of.contains_key(key.as_str()) {
                unique_of.insert(key.as_str(), unique.len());
                unique.push(index);
            }
        }
        let mut resolved: Vec<Option<String>> = vec![None; unique.len()];
        let use_cache = self.cfg.translate.cache && self.translator.name() != "none";
        if use_cache {
            if let Ok(mut cache) = self.cache.lock() {
                for (slot, &index) in unique.iter().enumerate() {
                    resolved[slot] = cache.get(&keys[index], warnings);
                }
            }
        }
        let misses: Vec<usize> = (0..unique.len())
            .filter(|&slot| resolved[slot].is_none())
            .collect();

        if !misses.is_empty() {
            // Context is the page's full dialogue (cached lines included),
            // even though only the misses are requested.
            let contextual = self.cfg.translate.contextual
                && self.translator.supports_context()
                && items.len() > 1;
            let context = if contextual {
                page_context(items)
            } else {
                None
            };
            let batch = self.cfg.translate.batch_size.max(1);
            let mut fresh: Vec<(String, String)> = Vec::new();
            for chunk in misses.chunks(batch) {
                let texts: Vec<String> =
                    chunk.iter().map(|&slot| items[unique[slot]].clone()).collect();
                let part = self.translate_chunk(&texts, context.clone(), warnings)?;
                for (&slot, translation) in chunk.iter().zip(part) {
                    fresh.push((keys[unique[slot]].clone(), translation.clone()));
                    resolved[slot] = Some(translation);
                }
            }
            if use_cache {
                if let Ok(mut cache) = self.cache.lock() {
                    cache.put_many(fresh, warnings);
                }
            }
        }

        Ok(keys
            .iter()
            .map(|key| {
                resolved[unique_of[key.as_str()]]
                    .clone()
                    .expect("every unique line was resolved")
            })
            .collect())
    }

    /// One provider request, with the contextual fallback: a failed
    /// contextual request is retried segment by segment without context.
    fn translate_chunk(
        &self,
        texts: &[String],
        context: Option<String>,
        warnings: &mut Vec<String>,
    ) -> Result<Vec<String>> {
        let job = TranslateJob {
            source: self.cfg.source_lang,
            target: self.cfg.target_lang,
            items: texts.to_vec(),
            context: context.clone(),
        };
        let attempt = self.translator.translate(&job).and_then(|part| {
            if part.len() == texts.len() {
                Ok(part)
            } else {
                bail!(
                    "translator returned {} segments for {} inputs",
                    part.len(),
                    texts.len()
                )
            }
        });
        match attempt {
            Ok(part) => Ok(part),
            Err(error) if context.is_some() => {
                warnings.push(format!(
                    "contextual translation via {} failed ({});                      retrying {} segment(s) individually without context",
                    self.translator.name(),
                    brief_error(&error),
                    texts.len()
                ));
                let mut out = Vec::with_capacity(texts.len());
                for text in texts {
                    let single = TranslateJob {
                        source: self.cfg.source_lang,
                        target: self.cfg.target_lang,
                        items: vec![text.clone()],
                        context: None,
                    };
                    let mut part = self.translator.translate(&single).with_context(|| {
                        format!(
                            "translation failed via {} (also without context)",
                            self.translator.name()
                        )
                    })?;
                    if part.len() != 1 {
                        bail!(
                            "translator returned {} segments for 1 input",
                            part.len()
                        );
                    }
                    out.append(&mut part);
                }
                Ok(out)
            }
            Err(error) => Err(error).with_context(|| {
                format!("translation failed via {}", self.translator.name())
            }),
        }
    }

    /// Everything besides text/languages/style/glossary that can change a
    /// translation, folded into the cache key (hashed, never stored raw —
    /// a Libre endpoint may embed credentials).
    fn cache_identity(&self) -> String {
        use crate::config::TranslateBackend;
        let cfg = &self.cfg.translate;
        match cfg.backend {
            TranslateBackend::Openai => format!(
                "openai:model={}:temperature={}",
                std::env::var("OPENAI_MODEL").unwrap_or_else(|_| cfg.openai_model.clone()),
                cfg.temperature
            ),
            TranslateBackend::Deepl => format!("deepl:pro={}", cfg.deepl_pro),
            TranslateBackend::Libre => format!(
                "libre:endpoint={}",
                std::env::var("LIBRE_ENDPOINT")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
                    .or_else(|| cfg.libre_endpoint.clone())
                    .unwrap_or_else(|| "http://localhost:5000".to_string())
            ),
            _ => self.translator.name().to_string(),
        }
    }

    /// Dispatch on input type: image, folder of pages, or a `.cbz`/`.zip`.
    pub fn run(&self, input: &Path, out: &Path, opts: &RunOptions) -> Result<RunStats> {
        if opts.preview_page.is_some() {
            return self.run_preview(input, out, opts);
        }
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


    /// Preview one page of a chapter without writing the final output.
    ///
    /// `out` names the preview image: an image path is used as-is, a
    /// folder (or extensionless path) gets `<page>-preview.png` inside
    /// it, and an archive path (`*.cbz`) becomes `<stem>-preview.png`
    /// beside it — the archive itself is never created or touched, and
    /// no progress/checkpoint state is read or written.
    fn run_preview(&self, input: &Path, out: &Path, opts: &RunOptions) -> Result<RunStats> {
        let wanted = opts.preview_page.unwrap_or(1);
        if wanted == 0 {
            bail!("preview page numbers start at 1");
        }
        // Resolve the wanted page to (name, bytes, source path for OCR
        // sidecars) without processing anything else.
        let (name, bytes, source): (String, Vec<u8>, Option<PathBuf>) = if input.is_dir() {
            let files = collect_images(input)?;
            let file = files.get(wanted - 1).ok_or_else(|| {
                anyhow::anyhow!(
                    "preview page {wanted} requested but {} has {} page(s)",
                    input.display(),
                    files.len()
                )
            })?;
            let name = file
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let bytes = fs::read(file)
                .with_context(|| format!("cannot read {}", file.display()))?;
            (name, bytes, Some(file.clone()))
        } else if is_archive(input) {
            let file = fs::File::open(input)
                .with_context(|| format!("cannot open {}", input.display()))?;
            let mut archive = zip::ZipArchive::new(std::io::BufReader::new(file))
                .with_context(|| format!("cannot read archive {}", input.display()))?;
            // Image entries in archive order, matching a full run.
            let mut image_indices: Vec<usize> = Vec::new();
            for index in 0..archive.len() {
                if let Ok(entry) = archive.by_index(index) {
                    if !entry.is_dir() && is_image_name(entry.name()) {
                        image_indices.push(index);
                    }
                }
            }
            let index = *image_indices.get(wanted - 1).ok_or_else(|| {
                anyhow::anyhow!(
                    "preview page {wanted} requested but {} has {} page(s)",
                    input.display(),
                    image_indices.len()
                )
            })?;
            let mut entry = archive.by_index(index)?;
            if entry.size() > imageops::MAX_ENCODED_IMAGE_BYTES as u64 {
                bail!("archive entry {} is over the encoded-image limit", entry.name());
            }
            let name = entry.name().to_string();
            let mut data = Vec::new();
            entry
                .by_ref()
                .take(imageops::MAX_ENCODED_IMAGE_BYTES as u64 + 1)
                .read_to_end(&mut data)?;
            (name.clone(), data, Some(PathBuf::from(name)))
        } else if input.is_file() {
            if wanted != 1 {
                bail!("preview page {wanted} requested but {} is a single page", input.display());
            }
            let name = input
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let bytes = fs::read(input)
                .with_context(|| format!("cannot read {}", input.display()))?;
            (name, bytes, Some(input.to_path_buf()))
        } else {
            bail!("input does not exist: {}", input.display());
        };

        let img = imageops::decode_rgba_limited(&bytes)
            .with_context(|| format!("cannot decode preview page {name}"))?;
        let page = self.process_page(&img, source.as_deref())?;
        let mut stats = stats_from_page_named(&page, &name);
        stats.warnings.insert(
            0,
            format!("preview of page {wanted} ({name}); chapter output not written"),
        );
        if opts.dry_run {
            for b in &page.bubbles {
                println!("#{} [{}x{}] {} => {}", b.id, b.rect.w, b.rect.h, b.source, b.translation);
            }
            return Ok(stats);
        }
        let target = preview_target(out, &name);
        ensure_distinct_paths(input, &target)?;
        stats.bytes_written = save_image(&page.image, &target)?;
        if opts.debug {
            write_debug(&page, &target)?;
        }
        Ok(stats)
    }

    fn process_file(&self, input: &Path, output: &Path, opts: &RunOptions) -> Result<RunStats> {
        if (opts.skip_existing || opts.resume) && !opts.dry_run && output.exists() {
            let name = input
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            return Ok(stats_from_report(PageReport {
                page: name,
                resumed: true,
                ..Default::default()
            }));
        }
        let bytes = fs::read(input)
            .with_context(|| format!("cannot read {}", input.display()))?;
        let img = imageops::decode_rgba_limited(&bytes)
            .with_context(|| format!("cannot decode {}", input.display()))?;

        let page = self.process_page(&img, Some(input))?;
        let page_name = input
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut stats = stats_from_page_named(&page, &page_name);

        if opts.dry_run {
            for b in &page.bubbles {
                println!("#{} [{}x{}] {} => {}", b.id, b.rect.w, b.rect.h, b.source, b.translation);
            }
            for warning in &page.warnings {
                println!("  warning: {warning}");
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

        // Progress manifest: rewritten atomically after each finished page,
        // so killing the run mid-chapter loses at most the page in flight.
        let manifest_path = out.join(".manhwa-progress.json");
        let progress: Mutex<DirProgress> = Mutex::new(
            fs::read_to_string(&manifest_path)
                .ok()
                .and_then(|raw| serde_json::from_str(&raw).ok())
                .unwrap_or_default(),
        );
        let save_progress = |progress: &DirProgress| {
            if let Ok(text) = serde_json::to_string(progress) {
                let _ = write_atomic(&manifest_path, text.as_bytes());
            }
        };

        let do_one = |file: &PathBuf| -> Result<RunStats> {
            let name = file.file_name().context("unnamed file")?;
            let name_text = name.to_string_lossy().into_owned();
            let output = out.join(name);
            if opts.resume && !opts.dry_run && output.exists() {
                let fingerprint = input_fingerprint(file);
                if let Ok(guard) = progress.lock() {
                    if let Some(done) = guard.pages.get(&name_text) {
                        if done.input == fingerprint {
                            let mut report = done.report.clone();
                            report.resumed = true;
                            return Ok(stats_from_report(report));
                        }
                    }
                }
            }
            let stats = self.process_file(file, &output, opts)?;
            if opts.resume && !opts.dry_run {
                if let Some(report) = stats.page_reports.first() {
                    if let Ok(mut guard) = progress.lock() {
                        guard.pages.insert(
                            name_text,
                            ProgressPage {
                                input: input_fingerprint(file),
                                report: report.clone(),
                            },
                        );
                        save_progress(&guard);
                    }
                }
            }
            Ok(stats)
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
        // Deterministic report order regardless of worker completion order.
        total.page_reports.sort_by(|a, b| a.page.cmp(&b.page));
        if total.pages == 0 && !total.errors.is_empty() {
            bail!("{}", total.errors.join("\n"));
        }
        Ok(total)
    }

    fn run_archive(&self, input: &Path, out: &Path, opts: &RunOptions) -> Result<RunStats> {
        let target = if out.is_dir() || out.extension().is_none() {
            if !opts.dry_run {
                fs::create_dir_all(out)?;
            }
            out.join(input.file_name().context("archive has no name")?)
        } else {
            out.to_path_buf()
        };

        // Never let the output replace the archive we are about to read:
        // creating the writer first used to truncate the original to an
        // empty zip before a single entry was read.
        ensure_distinct_paths(input, &target)?;

        let file = fs::File::open(input)
            .with_context(|| format!("cannot open {}", input.display()))?;
        let mut archive = zip::ZipArchive::new(std::io::BufReader::new(file))
            .with_context(|| format!("cannot read archive {}", input.display()))?;

        // Write to a temporary file in the target directory and rename it
        // into place only after the whole archive succeeded, so a failure
        // mid-run leaves any existing output untouched.
        let mut temp: Option<(PathBuf, zip::ZipWriter<fs::File>)> = if opts.dry_run {
            None
        } else {
            if let Some(parent) = target.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            if target.is_dir() {
                bail!("output {} is a directory", target.display());
            }
            let (temp_path, temp_file) = create_temp_sibling(&target)?;
            Some((temp_path, zip::ZipWriter::new(temp_file)))
        };
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);

        // Resume support: finished pages (payload + report) are checkpointed
        // in a sibling progress directory after every page, atomically. The
        // fingerprint binds them to this exact input archive and settings;
        // a different chapter/settings simply starts fresh.
        let progress_dir = target.parent().unwrap_or_else(|| Path::new(".")).join(format!(
            ".{}.manhwa-progress",
            target.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "chapter".into())
        ));
        let mut fingerprint_material = format!(
            "{}|{}|{}|{:?}|{:?}",
            input_fingerprint(input),
            self.cfg.source_lang,
            self.cfg.target_lang,
            self.cfg.translate.backend,
            self.cfg.translate.glossary
        );
        for index in 0..archive.len() {
            if let Ok(entry) = archive.by_index(index) {
                fingerprint_material.push_str(&format!(
                    "|{}:{}:{}",
                    entry.name(),
                    entry.size(),
                    entry.crc32()
                ));
            }
        }
        let fingerprint = fnv_hex(&fingerprint_material);
        let progress = Mutex::new(ArchiveProgress::default());
        if opts.resume && !opts.dry_run {
            if let Ok(raw) = fs::read_to_string(progress_dir.join("manifest.json")) {
                if let Ok(saved) = serde_json::from_str::<ArchiveProgress>(&raw) {
                    if saved.fingerprint == fingerprint {
                        *progress.lock().unwrap() = saved;
                    }
                }
            }
        }
        let save_progress = |progress: &ArchiveProgress| {
            if fs::create_dir_all(&progress_dir).is_ok() {
                if let Ok(text) = serde_json::to_string(progress) {
                    let _ = write_atomic(&progress_dir.join("manifest.json"), text.as_bytes());
                }
            }
        };

        let result = (|| -> Result<RunStats> {
            let mut stats = RunStats::default();
            let mut seen_names: std::collections::HashSet<String> =
                std::collections::HashSet::new();
            for index in 0..archive.len() {
                let mut entry = archive.by_index(index)?;
                if entry.is_dir() {
                    continue;
                }
                let raw_name = entry.name().to_string();
                let Some(name) = sanitize_archive_name(&raw_name) else {
                    stats.warnings.push(format!(
                        "skipped archive entry with unsafe name {raw_name:?}"
                    ));
                    continue;
                };
                if name != raw_name {
                    stats.warnings.push(format!(
                        "archive entry name sanitised: {raw_name:?} -> {name:?}"
                    ));
                }
                let name = dedupe_archive_name(name, &mut seen_names, &mut stats.warnings);
                let is_image = is_image_name(&name);
                if is_image && opts.resume && !opts.dry_run {
                    let hit = progress
                        .lock()
                        .ok()
                        .and_then(|guard| guard.pages.get(&index).cloned());
                    if let Some(done) = hit {
                        if let Ok(payload) =
                            fs::read(progress_dir.join(format!("{index}.bin")))
                        {
                            seen_names.insert(done.out_name.clone());
                            let mut report = done.report.clone();
                            report.resumed = true;
                            let page_stats = stats_from_report(report);
                            stats.merge(page_stats);
                            use std::io::Write;
                            if let Some((_, writer)) = temp.as_mut() {
                                writer.start_file(done.out_name.clone(), options)?;
                                writer.write_all(&payload)?;
                                stats.bytes_written += payload.len() as u64;
                            }
                            continue;
                        }
                    }
                }
                // Bound decompression before allocating: image entries get
                // the encoded-image cap, other entries a generous file cap.
                let cap = if is_image {
                    imageops::MAX_ENCODED_IMAGE_BYTES as u64
                } else {
                    MAX_ARCHIVE_ENTRY_BYTES
                };
                if entry.size() > cap {
                    bail!(
                        "archive entry {name} is {} bytes uncompressed, over the {cap}-byte limit",
                        entry.size()
                    );
                }
                let mut data = Vec::new();
                entry.by_ref().take(cap + 1).read_to_end(&mut data)?;
                if data.len() as u64 > cap {
                    bail!("archive entry {name} exceeds the {cap}-byte limit");
                }

                let mut out_name = name.clone();
                let payload = if is_image {
                    let img = imageops::decode_rgba_limited(&data)
                        .with_context(|| format!("cannot decode {name}"))?;
                    let page = self.process_page(&img, Some(Path::new(&name)))?;
                    let page_stats = stats_from_page_named(&page, &name);
                    stats.pages += page_stats.pages;
                    stats.bubbles += page_stats.bubbles;
                    stats.translated_bubbles += page_stats.translated_bubbles;
                    stats.skipped_bubbles += page_stats.skipped_bubbles;
                    stats.skipped_lines += page_stats.skipped_lines;
                    stats.page_reports.extend(page_stats.page_reports.clone());
                    for warning in &page.warnings {
                        stats.warnings.push(format!("{name}: {warning}"));
                    }
                    if opts.dry_run {
                        for b in &page.bubbles {
                            println!(
                                "{name} #{} [{}x{}] {} => {}",
                                b.id, b.rect.w, b.rect.h, b.source, b.translation
                            );
                        }
                    }
                    match encode_for_name(&page.image, &name) {
                        Ok(bytes) => bytes,
                        Err(e) => {
                            // Never write PNG bytes under a .jpg name (some
                            // readers reject it): fall back to PNG and say so
                            // in the entry name.
                            stats.warnings.push(format!(
                                "{name}: cannot encode as its extension ({e}); stored as PNG"
                            ));
                            out_name = replace_extension(&name, "png");
                            out_name =
                                dedupe_archive_name(out_name, &mut seen_names, &mut stats.warnings);
                            encode_png(&page.image)?
                        }
                    }
                } else {
                    data
                };

                if is_image && opts.resume && !opts.dry_run {
                    // Checkpoint this finished page before moving on.
                    if fs::create_dir_all(&progress_dir).is_ok()
                        && write_atomic(
                            &progress_dir.join(format!("{index}.bin")),
                            &payload,
                        )
                        .is_ok()
                    {
                        if let Ok(mut guard) = progress.lock() {
                            guard.fingerprint = fingerprint.clone();
                            if let Some(report) = stats.page_reports.last() {
                                guard.pages.insert(
                                    index,
                                    ProgressPageNamed {
                                        out_name: out_name.clone(),
                                        report: report.clone(),
                                    },
                                );
                            }
                            save_progress(&guard);
                        }
                    }
                }
                use std::io::Write;
                if let Some((_, writer)) = temp.as_mut() {
                    writer.start_file(out_name, options)?;
                    writer.write_all(&payload)?;
                    stats.bytes_written += payload.len() as u64;
                }
            }
            stats.page_reports.sort_by(|a, b| a.page.cmp(&b.page));
            Ok(stats)
        })();

        if result.is_ok() && opts.resume && !opts.dry_run {
            // Chapter finished: checkpoints are no longer needed.
            let _ = fs::remove_dir_all(&progress_dir);
        }
        match (result, temp) {
            (Ok(stats), Some((temp_path, writer))) => {
                let finished = writer.finish().and_then(|file| {
                    file.sync_all()?;
                    Ok(file)
                });
                match finished {
                    Ok(_) => {
                        fs::rename(&temp_path, &target).with_context(|| {
                            format!("cannot move {} into place", target.display())
                        })?;
                        Ok(stats)
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&temp_path);
                        Err(e.into())
                    }
                }
            }
            (Ok(stats), None) => Ok(stats),
            (Err(e), Some((temp_path, _writer))) => {
                let _ = fs::remove_file(&temp_path);
                Err(e)
            }
            (Err(e), None) => Err(e),
        }
    }
}
/// Cap for a single non-image archive entry, so a crafted `.cbz` cannot
/// exhaust memory while being copied through.
const MAX_ARCHIVE_ENTRY_BYTES: u64 = 128 * 1024 * 1024;

/// Lexically normalised absolute form of `path`, resolving `.`/`..` and, when
/// the path (or its parent) exists, symlinks too.
fn normalized_absolute(path: &Path) -> PathBuf {
    if let Ok(canonical) = fs::canonicalize(path) {
        return canonical;
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    // Resolve symlinks in the longest existing prefix, then normalise the rest.
    let mut prefix = absolute.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let base = loop {
        if let Ok(canonical) = fs::canonicalize(prefix) {
            break canonical;
        }
        match (prefix.parent(), prefix.file_name()) {
            (Some(parent), Some(name)) => {
                tail.push(name.to_os_string());
                prefix = parent;
            }
            _ => break prefix.to_path_buf(),
        }
    };
    let mut out = base;
    for part in tail.iter().rev() {
        if part == ".." {
            out.pop();
        } else if part != "." {
            out.push(part);
        }
    }
    out
}

fn ensure_distinct_paths(input: &Path, target: &Path) -> Result<()> {
    if normalized_absolute(input) == normalized_absolute(target) {
        bail!(
            "output {} is the same file as the input archive; refusing to overwrite it",
            target.display()
        );
    }
    Ok(())
}

/// Create a fresh temporary file next to `target` (same filesystem, so the
/// final rename is atomic).
fn create_temp_sibling(target: &Path) -> Result<(PathBuf, fs::File)> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "archive".to_string());
    for attempt in 0..100u32 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let candidate = parent.join(format!(
            ".{stem}.tmp-{}-{nanos}-{attempt}",
            std::process::id()
        ));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("cannot create {}", candidate.display()))
            }
        }
    }
    bail!("cannot create a temporary file next to {}", target.display())
}

fn stats_from_page_named(page: &PageOutput, name: &str) -> RunStats {
    let translated = page.bubbles.iter().filter(|b| b.warning.is_none()).count();
    let skipped = page.bubbles.iter().filter(|b| b.warning.is_some()).count();
    RunStats {
        pages: 1,
        bubbles: page.bubbles.len(),
        translated_bubbles: translated,
        skipped_bubbles: skipped,
        skipped_lines: page.skipped_lines,
        warnings: page.warnings.clone(),
        page_reports: vec![PageReport {
            page: name.to_string(),
            bubbles: page.bubbles.len(),
            translated,
            skipped,
            skipped_lines: page.skipped_lines,
            resumed: false,
            warnings: page.warnings.clone(),
        }],
        ..Default::default()
    }
}

fn stats_from_report(report: PageReport) -> RunStats {
    RunStats {
        pages: 1,
        bubbles: report.bubbles,
        translated_bubbles: report.translated,
        skipped_bubbles: report.skipped,
        skipped_lines: report.skipped_lines,
        resumed_pages: usize::from(report.resumed),
        warnings: report.warnings.clone(),
        page_reports: vec![report],
        ..Default::default()
    }
}

/// Write `bytes` to `path` atomically: temp sibling, fsync, rename. A
/// crash mid-write never leaves a half-written page that a later resume
/// would mistake for a finished one.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let (temp_path, mut temp_file) = create_temp_sibling(path)?;
    let result = (|| -> Result<()> {
        use std::io::Write;
        temp_file.write_all(bytes)?;
        temp_file.sync_all()?;
        drop(temp_file);
        fs::rename(&temp_path, path)
            .with_context(|| format!("cannot move {} into place", path.display()))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

/// Progress manifest for folder chapters: page name -> report + input
/// fingerprint, rewritten atomically after every finished page.
#[derive(Debug, Default, Serialize, Deserialize)]
struct DirProgress {
    pages: HashMap<String, ProgressPage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ProgressPage {
    /// Input size+mtime fingerprint when the page was finished.
    input: String,
    report: PageReport,
}

/// Archive progress: finished page payloads kept next to the target so an
/// interrupted chapter resumes instead of re-translating every page.
#[derive(Debug, Default, Serialize, Deserialize)]
struct ArchiveProgress {
    fingerprint: String,
    pages: HashMap<usize, ProgressPageNamed>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ProgressPageNamed {
    out_name: String,
    report: PageReport,
}

fn fnv_hex(text: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in text.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

fn input_fingerprint(path: &Path) -> String {
    match fs::metadata(path) {
        Ok(m) => {
            let modified = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            format!("{}:{modified}", m.len())
        }
        Err(_) => "missing".to_string(),
    }
}

/// Make an archive entry name safe to write back out: no absolute paths,
/// no `..` traversal (Zip-Slip when a reader extracts the result), no
/// backslash separators, no drive prefix. Returns `None` when nothing
/// usable remains.
fn sanitize_archive_name(name: &str) -> Option<String> {
    let unified = name.replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    for part in unified.split('/') {
        match part {
            "" | "." | ".." => continue,
            _ => parts.push(part),
        }
    }
    // Drop a leading drive component like `C:`.
    if parts
        .first()
        .map(|p| p.len() == 2 && p.ends_with(':'))
        .unwrap_or(false)
    {
        parts.remove(0);
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn dedupe_archive_name(
    name: String,
    seen: &mut std::collections::HashSet<String>,
    warnings: &mut Vec<String>,
) -> String {
    if seen.insert(name.clone()) {
        return name;
    }
    let (stem, ext) = match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => (stem.to_string(), format!(".{ext}")),
        _ => (name.clone(), String::new()),
    };
    for n in 2.. {
        let candidate = format!("{stem}-{n}{ext}");
        if seen.insert(candidate.clone()) {
            warnings.push(format!(
                "duplicate archive entry {name:?} renamed to {candidate:?}"
            ));
            return candidate;
        }
    }
    unreachable!()
}

fn replace_extension(name: &str, ext: &str) -> String {
    match name.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => format!("{stem}.{ext}"),
        _ => format!("{name}.{ext}"),
    }
}

/// Encode a page in the format its file name claims.
fn encode_for_name(img: &RgbaImage, name: &str) -> Result<Vec<u8>> {
    let ext = name
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default();
    let format = match ext.as_str() {
        "jpg" | "jpeg" => ImageFormat::Jpeg,
        "webp" => ImageFormat::WebP,
        "bmp" => ImageFormat::Bmp,
        "tif" | "tiff" => ImageFormat::Tiff,
        "gif" => ImageFormat::Gif,
        _ => ImageFormat::Png,
    };
    encode_image(img, format)
}

fn encode_image(img: &RgbaImage, format: ImageFormat) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    if format == ImageFormat::Jpeg {
        // JPEG cannot store alpha; flatten onto white first.
        let mut flat = RgbaImage::from_pixel(img.width(), img.height(), image::Rgba([255, 255, 255, 255]));
        for (dst, src) in flat.pixels_mut().zip(img.pixels()) {
            let a = src.0[3] as u32;
            for c in 0..3 {
                dst.0[c] = ((src.0[c] as u32 * a + 255 * (255 - a)) / 255) as u8;
            }
        }
        DynamicImage::ImageRgba8(flat)
            .to_rgb8()
            .write_to(&mut Cursor::new(&mut buf), format)
            .context("cannot encode image")?;
    } else {
        DynamicImage::ImageRgba8(img.clone())
            .write_to(&mut Cursor::new(&mut buf), format)
            .context("cannot encode image")?;
    }
    Ok(buf)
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


/// Where a preview image goes for a given requested output path.
fn preview_target(out: &Path, page_name: &str) -> PathBuf {
    let ext = out
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if is_image_name(&format!("page.{ext}")) && !ext.is_empty() {
        return out.to_path_buf();
    }
    if matches!(ext.as_str(), "cbz" | "zip") {
        let stem = out
            .file_stem()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "chapter".to_string());
        return out.with_file_name(format!("{stem}-preview.png"));
    }
    let stem = Path::new(page_name)
        .file_stem()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "page".to_string());
    out.join(format!("{stem}-preview.png"))
}

fn save_image(img: &RgbaImage, path: &Path) -> Result<u64> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let name = path.to_string_lossy();
    let payload = encode_for_name(img, &name)?;
    write_atomic(path, &payload)?;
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
    warnings: &'a [String],
}

fn write_debug(page: &PageOutput, output: &Path) -> Result<()> {
    let json_path = output.with_extension("manhwa.json");
    let report = DebugReport {
        page: page.display_name(),
        bubbles: &page.bubbles,
        skipped_lines: page.skipped_lines,
        warnings: &page.warnings,
    };
    let text = serde_json::to_string_pretty(&report)?;
    write_atomic(&json_path, text.as_bytes())?;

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

    fn test_pipeline() -> Pipeline {
        let mut cfg = Config::default();
        cfg.ocr.backend = crate::config::OcrBackend::None;
        Pipeline::new(cfg).unwrap()
    }

    fn write_cbz(path: &Path, entries: &[(&str, &[u8])]) {
        use std::io::Write;
        let file = fs::File::create(path).unwrap();
        let mut writer = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default();
        for (name, data) in entries {
            writer.start_file(*name, options).unwrap();
            writer.write_all(data).unwrap();
        }
        writer.finish().unwrap();
    }

    fn temp_test_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "manhwa-archive-test-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn archive_refuses_same_input_and_output_path() {
        let dir = temp_test_dir("same");
        let input = dir.join("chapter.cbz");
        write_cbz(&input, &[("notes.txt", b"hello")]);
        let before = fs::read(&input).unwrap();

        let err = test_pipeline()
            .run(&input, &input, &RunOptions::default())
            .unwrap_err();
        assert!(format!("{err:#}").contains("same file"), "{err:#}");
        assert_eq!(fs::read(&input).unwrap(), before, "original archive untouched");
        // Also via a `./` alias of the same path.
        let alias = dir.join("./chapter.cbz");
        assert!(test_pipeline()
            .run(&input, &alias, &RunOptions::default())
            .is_err());
        assert_eq!(fs::read(&input).unwrap(), before);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn archive_writes_atomically_and_preserves_output_on_failure() {
        let dir = temp_test_dir("atomic");
        let mut png = Vec::new();
        RgbaImage::from_pixel(60, 80, Rgba([255, 255, 255, 255]))
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let input = dir.join("in.cbz");
        write_cbz(&input, &[("001.png", &png), ("notes.txt", b"keep me")]);
        let target = dir.join("out.cbz");
        fs::write(&target, b"previous output").unwrap();

        let stats = test_pipeline()
            .run(&input, &target, &RunOptions::default())
            .unwrap();
        assert_eq!(stats.pages, 1);
        let archive = zip::ZipArchive::new(Cursor::new(fs::read(&target).unwrap())).unwrap();
        assert_eq!(archive.len(), 2);

        // A corrupt page must fail without touching the existing output and
        // without leaving the temporary file behind.
        let bad = dir.join("bad.cbz");
        write_cbz(&bad, &[("001.png", b"not an image")]);
        let before = fs::read(&target).unwrap();
        assert!(test_pipeline()
            .run(&bad, &target, &RunOptions::default())
            .is_err());
        assert_eq!(fs::read(&target).unwrap(), before);
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "temp files left behind: {leftovers:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn archive_names_are_sanitised_and_deduped() {
        assert_eq!(sanitize_archive_name("../evil.png").unwrap(), "evil.png");
        assert_eq!(sanitize_archive_name("/abs/path.png").unwrap(), "abs/path.png");
        assert_eq!(
            sanitize_archive_name("a\\..\\b.png").unwrap(),
            "a/b.png"
        );
        assert_eq!(sanitize_archive_name("C:/x.png").unwrap(), "x.png");
        assert_eq!(sanitize_archive_name("001.png").unwrap(), "001.png");
        assert!(sanitize_archive_name("../..").is_none());
        let mut seen = std::collections::HashSet::new();
        let mut warnings = Vec::new();
        assert_eq!(dedupe_archive_name("a.png".into(), &mut seen, &mut warnings), "a.png");
        assert_eq!(dedupe_archive_name("a.png".into(), &mut seen, &mut warnings), "a-2.png");
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn archive_page_is_encoded_as_its_extension_claims() {
        let img = RgbaImage::from_pixel(20, 20, Rgba([200, 30, 30, 255]));
        let jpeg = encode_for_name(&img, "001.jpg").unwrap();
        assert_eq!(&jpeg[..2], &[0xFF, 0xD8], "JPEG magic, not PNG-in-.jpg");
        let png = encode_for_name(&img, "001.png").unwrap();
        assert_eq!(&png[..4], &[0x89, b'P', b'N', b'G']);
    }

    #[test]
    fn archive_sanitises_dangerous_entry_names() {
        let dir = temp_test_dir("slip");
        let mut png = Vec::new();
        RgbaImage::from_pixel(60, 80, Rgba([255, 255, 255, 255]))
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let input = dir.join("in.cbz");
        write_cbz(&input, &[("../001.jpg", &png), ("001.jpg", &png)]);
        let target = dir.join("out.cbz");
        let stats = test_pipeline()
            .run(&input, &target, &RunOptions::default())
            .unwrap();
        assert!(!stats.warnings.is_empty(), "sanitising must be reported");
        let mut archive =
            zip::ZipArchive::new(Cursor::new(fs::read(&target).unwrap())).unwrap();
        let names: Vec<String> = (0..archive.len())
            .map(|i| archive.by_index(i).unwrap().name().to_string())
            .collect();
        assert!(names.iter().all(|n| !n.contains("..")), "names: {names:?}");
        assert_eq!(names.len(), 2);
        assert_ne!(names[0], names[1], "duplicates renamed");
        // .jpg entries really contain JPEG now.
        let mut first = archive.by_index(0).unwrap();
        let mut head = [0u8; 2];
        first.read_exact(&mut head).unwrap();
        assert_eq!(head, [0xFF, 0xD8]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn missed_bubble_and_invalid_translation_warn_instead_of_silence() {
        // One bubble with OCR text whose translation backend is
        // passthrough (English stays English = invalid for Arabic), and
        // one detected bubble with no OCR line at all.
        let mut img = RgbaImage::from_pixel(500, 500, Rgba([60, 70, 100, 255]));
        for (cx, cy) in [(140, 140), (360, 360)] {
            for y in 0..500 {
                for x in 0..500 {
                    let dx = (x as f32 - cx as f32) / 100.0;
                    let dy = (y as f32 - cy as f32) / 80.0;
                    if dx * dx + dy * dy <= 1.0 {
                        img.put_pixel(x, y, Rgba([252, 252, 250, 255]));
                    }
                }
            }
        }
        let lines = vec![line(Rect::new(90, 120, 100, 24), "HELLO THERE")];
        let page = test_pipeline().process_page_with_lines(&img, lines).unwrap();
        assert!(
            page.warnings.iter().any(|w| w.contains("no OCR text")),
            "warnings: {:?}",
            page.warnings
        );
        assert!(
            page.bubbles.iter().any(|b| b.warning.is_some()),
            "invalid translation must be reported: {:?}",
            page.bubbles
        );
        // Original lettering area untouched (nothing drawn over it).
        assert_eq!(page.image.get_pixel(140, 140).0[..3], [252, 252, 250]);
    }


    /// Records every request; optionally fails contextual ones.
    struct FakeTranslator {
        log: std::sync::Arc<Mutex<Vec<(Vec<String>, Option<String>)>>>,
        fail_context: bool,
    }

    impl Translator for FakeTranslator {
        fn name(&self) -> &str {
            "fake"
        }
        fn supports_context(&self) -> bool {
            true
        }
        fn translate(&self, job: &TranslateJob) -> Result<Vec<String>> {
            self.log
                .lock()
                .unwrap()
                .push((job.items.clone(), job.context.clone()));
            if self.fail_context && job.context.is_some() {
                bail!("contextual request exploded");
            }
            Ok(job.items.iter().map(|item| format!("ترجمة: {item}")).collect())
        }
    }

    fn fake_pipeline(
        fail_context: bool,
        cache_path: Option<PathBuf>,
    ) -> (Pipeline, std::sync::Arc<Mutex<Vec<(Vec<String>, Option<String>)>>>) {
        let log = std::sync::Arc::new(Mutex::new(Vec::new()));
        let mut pipeline = test_pipeline();
        pipeline.translator = Box::new(FakeTranslator {
            log: log.clone(),
            fail_context,
        });
        pipeline.cache = Mutex::new(TranslationCache::new(
            cache_path.is_some(),
            cache_path,
            100,
        ));
        (pipeline, log)
    }

    #[test]
    fn contextual_request_sends_whole_page_dialogue() {
        let (pipeline, log) = fake_pipeline(false, None);
        let items = vec!["Where is Rowoon?".to_string(), "He left.".to_string()];
        let mut warnings = Vec::new();
        let out = pipeline.translate_all(&items, &mut warnings).unwrap();
        assert_eq!(out.len(), 2);
        assert!(warnings.is_empty(), "{warnings:?}");
        let log = log.lock().unwrap();
        assert_eq!(log.len(), 1, "one contextual request: {log:?}");
        let context = log[0].1.as_deref().expect("context sent");
        assert!(context.contains("1. Where is Rowoon?"), "{context}");
        assert!(context.contains("2. He left."), "{context}");
    }

    #[test]
    fn contextual_failure_falls_back_to_individual_with_warning() {
        let (pipeline, log) = fake_pipeline(true, None);
        let items = vec![
            "First.".to_string(),
            "Second.".to_string(),
            "Third.".to_string(),
        ];
        let mut warnings = Vec::new();
        let out = pipeline.translate_all(&items, &mut warnings).unwrap();
        assert_eq!(out.len(), 3, "page still translated: {out:?}");
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("contextual") && w.contains("individually")),
            "fallback must be reported: {warnings:?}"
        );
        let log = log.lock().unwrap();
        assert_eq!(log.len(), 4, "1 contextual + 3 individual: {log:?}");
        assert!(log[0].1.is_some());
        assert!(log[1..].iter().all(|(items, ctx)| items.len() == 1 && ctx.is_none()));
    }

    #[test]
    fn cache_and_dedupe_avoid_repeat_requests() {
        let dir = temp_test_dir("cache");
        let cache_path = dir.join("translations.json");
        let items = vec![
            "What?!".to_string(),
            "What?!".to_string(),
            "Why?".to_string(),
        ];
        let mut warnings = Vec::new();

        let (pipeline, log) = fake_pipeline(false, Some(cache_path.clone()));
        let out = pipeline.translate_all(&items, &mut warnings).unwrap();
        assert_eq!(out[0], out[1]);
        {
            let log = log.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0.len(), 2, "duplicate line sent once: {log:?}");
        }
        // Same run again: fully cached, no request at all.
        pipeline.translate_all(&items, &mut warnings).unwrap();
        assert_eq!(log.lock().unwrap().len(), 1);

        // New run (new Pipeline, same cache file): still no request.
        let (pipeline2, log2) = fake_pipeline(false, Some(cache_path.clone()));
        let out2 = pipeline2.translate_all(&items, &mut warnings).unwrap();
        assert_eq!(out, out2);
        assert!(log2.lock().unwrap().is_empty(), "cache file must hit");

        // A different style is a different translation: cache must miss.
        let (mut pipeline3, log3) = fake_pipeline(false, Some(cache_path));
        pipeline3.cfg.translate.style_prompt = Some("دارجة خفيفة".to_string());
        pipeline3.translate_all(&items, &mut warnings).unwrap();
        assert_eq!(log3.lock().unwrap().len(), 1, "style change must re-translate");
        let _ = fs::remove_dir_all(&dir);
    }
    #[test]
    fn chapter_report_counts_translated_skipped_and_warnings() {
        let mut stats = RunStats::default();
        stats.merge(stats_from_report(PageReport {
            page: "001.png".into(),
            bubbles: 3,
            translated: 2,
            skipped: 1,
            skipped_lines: 1,
            resumed: false,
            warnings: vec!["bubble 2 at 10,20: overflow".into()],
        }));
        stats.merge(stats_from_report(PageReport {
            page: "002.png".into(),
            bubbles: 1,
            translated: 1,
            skipped: 0,
            skipped_lines: 0,
            resumed: true,
            warnings: vec![],
        }));
        let report = stats.chapter_report();
        assert_eq!(report.pages, 2);
        assert_eq!(report.translated_bubbles, 3);
        assert_eq!(report.skipped_bubbles, 1);
        assert_eq!(report.resumed_pages, 1);
        let lines = stats.summary_lines().join("\n");
        assert!(lines.contains("001.png: bubbles=3 translated=2 skipped=1"), "{lines}");
        assert!(lines.contains("warning [001.png]: bubble 2 at 10,20"), "{lines}");
        assert!(lines.contains("(resumed)"), "{lines}");
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("\"skipped_bubbles\":1"), "{json}");
    }

    #[test]
    fn folder_chapter_resumes_without_reprocessing() {
        let dir = temp_test_dir("resume-dir");
        let input = dir.join("in");
        let out = dir.join("out");
        fs::create_dir_all(&input).unwrap();
        for name in ["001.png", "002.png"] {
            RgbaImage::from_pixel(60, 80, Rgba([255, 255, 255, 255]))
                .save(input.join(name))
                .unwrap();
        }
        let opts = RunOptions { resume: true, ..Default::default() };
        let first = test_pipeline().run(&input, &out, &opts).unwrap();
        assert_eq!(first.pages, 2);
        assert_eq!(first.resumed_pages, 0);
        assert_eq!(first.page_reports.len(), 2);
        assert!(out.join(".manhwa-progress.json").exists(), "manifest checkpointed");

        // Second run (as after an interruption): both pages resumed, and
        // the report still carries their original counts.
        let second = test_pipeline().run(&input, &out, &opts).unwrap();
        assert_eq!(second.pages, 2);
        assert_eq!(second.resumed_pages, 2);
        assert!(second.page_reports.iter().all(|r| r.resumed));

        // Without resume the pages are processed again.
        let third = test_pipeline().run(&input, &out, &RunOptions::default()).unwrap();
        assert_eq!(third.resumed_pages, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn preview_processes_one_page_without_writing_the_chapter() {
        let dir = temp_test_dir("preview");
        let mut png = Vec::new();
        RgbaImage::from_pixel(60, 80, Rgba([255, 255, 255, 255]))
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let input = dir.join("chapter.cbz");
        write_cbz(&input, &[("001.png", &png), ("002.png", &png), ("notes.txt", b"x")]);
        let archive_out = dir.join("chapter-translated.cbz");
        let opts = RunOptions {
            preview_page: Some(2),
            resume: true,
            ..Default::default()
        };
        let stats = test_pipeline().run(&input, &archive_out, &opts).unwrap();
        assert_eq!(stats.pages, 1);
        assert_eq!(stats.page_reports[0].page, "002.png");
        assert!(stats.warnings[0].contains("preview of page 2"), "{:?}", stats.warnings);
        // Preview image written beside the would-be archive; the archive
        // and any checkpoint state are not.
        assert!(dir.join("chapter-translated-preview.png").exists());
        assert!(!archive_out.exists(), "final archive not written");
        assert!(!dir.join(".chapter-translated.manhwa-progress").exists());

        // Out-of-range page is an error naming the real page count.
        let err = test_pipeline()
            .run(&input, &archive_out, &RunOptions { preview_page: Some(9), ..Default::default() })
            .unwrap_err();
        assert!(format!("{err:#}").contains("has 2 page(s)"), "{err:#}");

        // Folder preview writes <page>-preview.png inside the out folder
        // and no progress manifest.
        let pages = dir.join("pages");
        fs::create_dir_all(&pages).unwrap();
        RgbaImage::from_pixel(60, 80, Rgba([255, 255, 255, 255]))
            .save(pages.join("001.png"))
            .unwrap();
        let out_dir = dir.join("out");
        let stats = test_pipeline()
            .run(&pages, &out_dir, &RunOptions { preview_page: Some(1), resume: true, ..Default::default() })
            .unwrap();
        assert_eq!(stats.pages, 1);
        assert!(out_dir.join("001-preview.png").exists());
        assert!(!out_dir.join(".manhwa-progress.json").exists(), "no manifest in preview");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn archive_checkpoints_finished_pages_on_failure_and_cleans_up() {
        let dir = temp_test_dir("resume-cbz");
        let mut png = Vec::new();
        RgbaImage::from_pixel(60, 80, Rgba([255, 255, 255, 255]))
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        // Page 2 is corrupt: the run fails after page 1, which must be
        // checkpointed for a later resume.
        let input = dir.join("in.cbz");
        write_cbz(&input, &[("001.png", &png), ("002.png", b"not an image")]);
        let target = dir.join("out.cbz");
        let opts = RunOptions { resume: true, ..Default::default() };
        assert!(test_pipeline().run(&input, &target, &opts).is_err());
        let progress_dir = dir.join(".out.manhwa-progress");
        let manifest: ArchiveProgress = serde_json::from_str(
            &fs::read_to_string(progress_dir.join("manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest.pages.len(), 1, "finished page checkpointed");
        assert!(progress_dir.join("0.bin").exists());
        assert!(!target.exists(), "no partial chapter written");

        // A clean chapter completes and removes its checkpoints.
        let good = dir.join("good.cbz");
        write_cbz(&good, &[("001.png", &png), ("002.png", &png)]);
        let stats = test_pipeline().run(&good, &target, &opts).unwrap();
        assert_eq!(stats.pages, 2);
        assert_eq!(stats.page_reports.len(), 2);
        assert!(!progress_dir.exists(), "checkpoints cleaned after success");
        let _ = fs::remove_dir_all(&dir);
    }
}
