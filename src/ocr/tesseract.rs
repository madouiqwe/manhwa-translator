//! Tesseract CLI backend.
//!
//! Uses the `tsv` output mode so we get per-word boxes, then merges words back
//! into lines. No `libtesseract` linking is required, which keeps the build
//! portable (and lets the same code run under Termux).

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use anyhow::{bail, Context, Result};
use image::RgbaImage;

use crate::imageops;
use crate::ocr::OcrEngine;
use crate::types::{Rect, TextLine};

pub struct TesseractOcr {
    pub bin: String,
    pub languages: Vec<String>,
    pub psm: u8,
    pub min_confidence: f32,
    pub upscale: f32,
    pub enhance: bool,
}

impl OcrEngine for TesseractOcr {
    fn name(&self) -> &str {
        "tesseract"
    }

    fn recognize(&self, page: &RgbaImage, _source: Option<&Path>) -> Result<Vec<TextLine>> {
        // OCR gets an enhanced working copy (upscale + contrast +
        // sharpen); the page itself stays untouched for the later
        // stages, and boxes are scaled back by the effective factor.
        let (working, scale) = imageops::enhance_for_ocr(page, self.upscale, self.enhance);

        let tmp = std::env::temp_dir().join(format!(
            "manhwa-ocr-{}-{}.png",
            std::process::id(),
            unique_suffix()
        ));
        working
            .save(&tmp)
            .with_context(|| format!("cannot write {}", tmp.display()))?;

        let langs = if self.languages.is_empty() {
            "eng".to_string()
        } else {
            self.languages.join("+")
        };

        let output = Command::new(&self.bin)
            .arg(&tmp)
            .arg("stdout")
            .arg("-l")
            .arg(&langs)
            .arg("--psm")
            .arg(self.psm.to_string())
            .arg("tsv")
            .output();

        let _ = std::fs::remove_file(&tmp);

        let output = match output {
            Ok(o) => o,
            Err(e) => bail!(
                "cannot run `{}` ({e}). Install Tesseract and put it on PATH, \
                 or switch the OCR backend with --ocr http|none",
                self.bin
            ),
        };
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            bail!("tesseract failed: {}", err.trim());
        }

        let tsv = String::from_utf8_lossy(&output.stdout);
        Ok(parse_tesseract_tsv(&tsv, self.min_confidence, scale))
    }
}

fn unique_suffix() -> u128 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

#[derive(Default)]
struct Group {
    rect: Option<Rect>,
    words: Vec<String>,
    conf_sum: f32,
    conf_n: f32,
}

/// Merge Tesseract TSV words (level 5) into text lines.
pub fn parse_tesseract_tsv(tsv: &str, min_conf: f32, scale: f32) -> Vec<TextLine> {
    let mut groups: BTreeMap<(i32, i32, i32), Group> = BTreeMap::new();

    for (i, row) in tsv.lines().enumerate() {
        if i == 0 {
            continue; // header
        }
        let f: Vec<&str> = row.split('\t').collect();
        if f.len() < 12 || f[0].trim() != "5" {
            continue;
        }
        let confidence: f32 = f[10].trim().parse().unwrap_or(-1.0);
        if confidence < 0.0 || confidence / 100.0 < min_conf {
            continue;
        }
        let text = f[11].trim();
        if text.is_empty() {
            continue;
        }
        // Word rows carry `left top width height conf text` in columns 6..12.
        let (Ok(left), Ok(top), Ok(width), Ok(height)) = (
            f[6].trim().parse::<u32>(),
            f[7].trim().parse::<u32>(),
            f[8].trim().parse::<u32>(),
            f[9].trim().parse::<u32>(),
        ) else {
            continue;
        };

        let key = (
            f[2].trim().parse::<i32>().unwrap_or(0),
            f[3].trim().parse::<i32>().unwrap_or(0),
            f[4].trim().parse::<i32>().unwrap_or(0),
        );
        let word_rect = Rect::new(left, top, width, height);
        let g = groups.entry(key).or_default();
        g.rect = Some(match g.rect {
            Some(r) => r.union(&word_rect),
            None => word_rect,
        });
        g.words.push(text.to_string());
        g.conf_sum += confidence / 100.0;
        g.conf_n += 1.0;
    }

    let mut lines: Vec<TextLine> = groups
        .into_values()
        .filter_map(|g| {
            let rect = g.rect?;
            if g.words.is_empty() {
                return None;
            }
            Some(TextLine {
                rect: rect.scaled(scale),
                text: g.words.join(" "),
                confidence: if g.conf_n > 0.0 {
                    Some(g.conf_sum / g.conf_n)
                } else {
                    None
                },
            })
        })
        .collect();

    lines.sort_by_key(|l| (l.rect.y / 8, l.rect.x));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    const TSV: &str = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n\
1\t1\t0\t0\t0\t0\t0\t0\t400\t300\t-1\t\n\
5\t1\t1\t1\t1\t1\t20\t30\t40\t18\t96\tHello\n\
5\t1\t1\t1\t1\t2\t70\t30\t40\t18\t94\tworld\n\
5\t1\t1\t1\t2\t1\t20\t60\t80\t18\t90\tsecond\n\
5\t1\t1\t1\t2\t2\t110\t60\t50\t18\t12\tnoise\n";

    #[test]
    fn merges_words_into_lines() {
        let lines = parse_tesseract_tsv(TSV, 0.35, 1.0);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].text, "Hello world");
        assert_eq!(lines[1].text, "second"); // low confidence word dropped
        assert_eq!(lines[0].rect, Rect::new(20, 30, 90, 18));
        assert!((lines[0].confidence.unwrap() - 0.95).abs() < 0.01);
    }

    #[test]
    fn applies_scale() {
        let lines = parse_tesseract_tsv(TSV, 0.35, 2.0);
        assert_eq!(lines[0].rect, Rect::new(10, 15, 45, 9));
    }
}
