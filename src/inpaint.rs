//! Source-text removal ("cleaning").
//!
//! Webtoon bubbles are flat paper, so a shape-following fill of the
//! bubble's own connected component removes the lettering without
//! touching the bubble outline, in milliseconds. Coloured and gradient
//! bubbles keep their colour: pixels that are already bubble background
//! stay untouched and only the lettering is repainted, interpolated
//! from the background pixels around it in the same row/column, so a
//! vertical gradient survives cleaning instead of becoming one flat
//! colour. Strongly textured bubbles still suit the `http` mode
//! (LaMa / IOPaint style service).

use std::io::Cursor;

use anyhow::{bail, Context, Result};
use image::{ImageFormat, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::config::{InpaintConfig, InpaintMode};
use crate::detect::{Bubble, Detection};
use crate::types::Rect;
use crate::imageops;
use crate::net;

pub trait Inpainter: Send + Sync {
    fn name(&self) -> &str;
    fn inpaint(&self, page: &mut RgbaImage, detection: &Detection, bubbles: &[Bubble]) -> Result<()>;
}

pub fn build(cfg: &InpaintConfig) -> Result<Box<dyn Inpainter>> {
    Ok(match cfg.mode {
        InpaintMode::None => Box::new(NoneInpainter),
        InpaintMode::Fill => Box::new(FillInpainter {
            padding: cfg.padding_px,
        }),
        InpaintMode::Http => {
            let endpoint = cfg
                .http_endpoint
                .clone()
                .ok_or_else(|| anyhow::anyhow!("inpaint.http_endpoint is required for http mode"))?;
            net::ensure_secure_endpoint(&endpoint, cfg.http_api_key.is_some())?;
            Box::new(HttpInpainter {
                endpoint,
                api_key: cfg.http_api_key.clone(),
            })
        }
    })
}

pub struct NoneInpainter;

impl Inpainter for NoneInpainter {
    fn name(&self) -> &str {
        "none"
    }

    fn inpaint(&self, _page: &mut RgbaImage, _detection: &Detection, _bubbles: &[Bubble]) -> Result<()> {
        Ok(())
    }
}

pub struct FillInpainter {
    pub padding: u32,
}

impl Inpainter for FillInpainter {
    fn name(&self) -> &str {
        "fill"
    }

    fn inpaint(&self, page: &mut RgbaImage, detection: &Detection, bubbles: &[Bubble]) -> Result<()> {
        let (w, h) = (page.width(), page.height());
        if detection.width != w || detection.height != h {
            bail!("detection map does not match the page size");
        }
        for bubble in bubbles {
            let color = imageops::dominant_color(page, &detection.labels, bubble.label);
            let (bbox, mask) = bubble_shape_mask(
                &detection.labels,
                w,
                h,
                bubble.label,
                bubble.rect,
                self.padding,
            );
            // Known background = the labelled component pixels
            // themselves. Everything else inside the shape (lettering,
            // tinted patches, the padding ring) is interpolated from
            // them, preserving gradients.
            let (bw, bh) = (bbox.w as usize, bbox.h as usize);
            let mut known = vec![false; bw * bh];
            for y in 0..bh {
                for x in 0..bw {
                    let idx = (bbox.y as usize + y) * w as usize + bbox.x as usize + x;
                    known[y * bw + x] =
                        detection.labels.get(idx).copied().unwrap_or(0) == bubble.label;
                }
            }
            apply_gradient_mask(page, bbox, &mask, &known, color);
        }
        Ok(())
    }
}

/// Pixel mask of one bubble's interior, following its actual shape.
///
/// The old fill painted the full horizontal span of every row, which
/// erased artwork in the concave corners of overlapping/irregular
/// bubbles and still left lettering behind on rows where the paper mask
/// had no pixel (a stroke touching the outline, a tinted patch the paper
/// mask missed). This mask is the labelled paper plus everything it
/// encloses (flood-fill holes: the lettering itself) plus pixels inside
/// both the row span and the column span of the paper, so strokes are
/// covered even when the outline has a gap, while concave corners
/// outside the bubble stay untouched.
pub fn bubble_shape_mask(
    labels: &[u32],
    w: u32,
    h: u32,
    label: u32,
    rect: Rect,
    padding: u32,
) -> (Rect, Vec<bool>) {
    let bbox = rect.expand(padding + 1).clamp(w, h);
    let (bw, bh) = (bbox.w as usize, bbox.h as usize);
    let mut mask = vec![false; bw * bh];
    if label == 0 || bw == 0 || bh == 0 {
        return (bbox, mask);
    }
    for y in 0..bh {
        for x in 0..bw {
            let idx = (bbox.y as usize + y) * w as usize + bbox.x as usize + x;
            if labels.get(idx).copied().unwrap_or(0) == label {
                mask[y * bw + x] = true;
            }
        }
    }
    complete_shape(&mut mask, bw, bh);
    if padding > 0 {
        mask = dilate_mask(&mask, bw, bh, padding);
    }
    (bbox, mask)
}

/// Add enclosed holes and row∩column span pixels to a shape mask.
fn complete_shape(mask: &mut [bool], bw: usize, bh: usize) {
    // Holes: flood the outside from the bbox border; unreached non-mask
    // pixels are enclosed by the shape (lettering, tinted patches).
    let mut outside = vec![false; bw * bh];
    let mut stack: Vec<usize> = Vec::new();
    let seed = |i: usize, outside: &mut Vec<bool>, stack: &mut Vec<usize>| {
        if !mask[i] && !outside[i] {
            outside[i] = true;
            stack.push(i);
        }
    };
    for x in 0..bw {
        seed(x, &mut outside, &mut stack);
        seed((bh - 1) * bw + x, &mut outside, &mut stack);
    }
    for y in 0..bh {
        seed(y * bw, &mut outside, &mut stack);
        seed(y * bw + bw - 1, &mut outside, &mut stack);
    }
    while let Some(i) = stack.pop() {
        let (x, y) = (i % bw, i / bw);
        if x > 0 {
            seed(i - 1, &mut outside, &mut stack);
        }
        if x + 1 < bw {
            seed(i + 1, &mut outside, &mut stack);
        }
        if y > 0 {
            seed(i - bw, &mut outside, &mut stack);
        }
        if y + 1 < bh {
            seed(i + bw, &mut outside, &mut stack);
        }
    }

    // Row and column spans of the original shape.
    let mut row_span: Vec<Option<(usize, usize)>> = vec![None; bh];
    let mut col_span: Vec<Option<(usize, usize)>> = vec![None; bw];
    for y in 0..bh {
        for x in 0..bw {
            if mask[y * bw + x] {
                let r = row_span[y].get_or_insert((x, x));
                r.0 = r.0.min(x);
                r.1 = r.1.max(x);
                let c = col_span[x].get_or_insert((y, y));
                c.0 = c.0.min(y);
                c.1 = c.1.max(y);
            }
        }
    }
    for y in 0..bh {
        for x in 0..bw {
            let i = y * bw + x;
            if mask[i] {
                continue;
            }
            let enclosed = !outside[i];
            let in_spans = row_span[y].map(|(a, b)| x >= a && x <= b).unwrap_or(false)
                && col_span[x].map(|(a, b)| y >= a && y <= b).unwrap_or(false);
            if enclosed || in_spans {
                mask[i] = true;
            }
        }
    }
}

fn dilate_mask(mask: &[bool], bw: usize, bh: usize, radius: u32) -> Vec<bool> {
    let mut current = mask.to_vec();
    for _ in 0..radius {
        let mut next = current.clone();
        for y in 0..bh {
            for x in 0..bw {
                if current[y * bw + x] {
                    continue;
                }
                let near = (x > 0 && current[y * bw + x - 1])
                    || (x + 1 < bw && current[y * bw + x + 1])
                    || (y > 0 && current[(y - 1) * bw + x])
                    || (y + 1 < bh && current[(y + 1) * bw + x]);
                if near {
                    next[y * bw + x] = true;
                }
            }
        }
        current = next;
    }
    current
}

/// Repaint only the unknown pixels of a bubble shape, interpolating
/// each from the known background pixels bracketing it in its row
/// (falling back to its column, then to `fallback`). Known pixels are
/// left byte-identical, so flat bubbles stay flat and gradient bubbles
/// keep their gradient — including under where the lettering was.
fn apply_gradient_mask(
    page: &mut RgbaImage,
    bbox: Rect,
    mask: &[bool],
    known: &[bool],
    fallback: [u8; 4],
) {
    let (bw, bh) = (bbox.w as usize, bbox.h as usize);
    // Snapshot known colours first: painting must not feed on itself.
    let mut colours: Vec<Option<[u8; 4]>> = vec![None; bw * bh];
    for y in 0..bh {
        for x in 0..bw {
            if known[y * bw + x] {
                colours[y * bw + x] =
                    Some(page.get_pixel(bbox.x + x as u32, bbox.y + y as u32).0);
            }
        }
    }
    let interpolate = |a: Option<([u8; 4], usize)>, b: Option<([u8; 4], usize)>, at: usize| {
        match (a, b) {
            (Some((ca, pa)), Some((cb, pb))) if pb > pa => {
                let t = (at - pa) as f32 / (pb - pa) as f32;
                let mut out = [0u8; 4];
                for c in 0..3 {
                    out[c] = (ca[c] as f32 + (cb[c] as f32 - ca[c] as f32) * t).round() as u8;
                }
                out[3] = 255;
                Some(out)
            }
            (Some((ca, _)), _) => Some(ca),
            (_, Some((cb, _))) => Some(cb),
            _ => None,
        }
    };
    for y in 0..bh {
        for x in 0..bw {
            if !mask[y * bw + x] || known[y * bw + x] {
                continue;
            }
            let left = (0..x).rev().find_map(|xx| colours[y * bw + xx].map(|c| (c, xx)));
            let right = (x + 1..bw).find_map(|xx| colours[y * bw + xx].map(|c| (c, xx)));
            let colour = interpolate(left, right, x).or_else(|| {
                let up = (0..y).rev().find_map(|yy| colours[yy * bw + x].map(|c| (c, yy)));
                let down =
                    (y + 1..bh).find_map(|yy| colours[yy * bw + x].map(|c| (c, yy)));
                interpolate(up, down, y)
            });
            page.put_pixel(
                bbox.x + x as u32,
                bbox.y + y as u32,
                Rgba(colour.unwrap_or(fallback)),
            );
        }
    }
}

/// Clean a synthetic bubble (OCR text no detected bubble claimed).
///
/// Painting the whole rectangle used to leave white boxes over the
/// artwork. Instead, recover the bubble shape from the page: the largest
/// connected region of background-coloured pixels around the text,
/// completed like a detected bubble. When no such region exists
/// (free-floating text on artwork), fall back to a rounded superellipse
/// inscribed in the rect, which covers the text without square corners.
pub fn fill_synthetic(
    page: &mut RgbaImage,
    rect: Rect,
    color: [u8; 4],
    exclude: &[Rect],
) {
    let (w, h) = (page.width(), page.height());
    let bbox = rect.clamp(w, h);
    let (bw, bh) = (bbox.w as usize, bbox.h as usize);
    if bw == 0 || bh == 0 {
        return;
    }
    let mut mask = synthetic_shape_mask(page, bbox, color);
    for y in 0..bh {
        for x in 0..bw {
            if mask[y * bw + x]
                && exclude
                    .iter()
                    .any(|e| e.contains(bbox.x + x as u32, bbox.y + y as u32))
            {
                mask[y * bw + x] = false;
            }
        }
    }
    // Known background inside the recovered shape: pixels already close
    // to the bubble colour (or bright paper for gradient bubbles).
    // Lettering is interpolated from them instead of flat-filled.
    let bright = color[0] as u32 + color[1] as u32 + color[2] as u32 > 540;
    let mut known = vec![false; bw * bh];
    for y in 0..bh {
        for x in 0..bw {
            if !mask[y * bw + x] {
                continue;
            }
            let p = page.get_pixel(bbox.x + x as u32, bbox.y + y as u32).0;
            let close = (0..3).all(|c| (p[c] as i32 - color[c] as i32).abs() <= 48);
            let paper = bright && imageops::is_paper(p[0], p[1], p[2], 200, 64);
            known[y * bw + x] = close || paper;
        }
    }
    apply_gradient_mask(page, bbox, &mask, &known, color);
}

fn synthetic_shape_mask(page: &RgbaImage, bbox: Rect, color: [u8; 4]) -> Vec<bool> {
    let (bw, bh) = (bbox.w as usize, bbox.h as usize);
    // Background-like: close to the dominant colour, or bright neutral
    // paper when the dominant colour is bright (gradient bubbles shade
    // from white to pale grey/blue across their height).
    let bright = color[0] as u32 + color[1] as u32 + color[2] as u32 > 540;
    let mut bg_like = vec![false; bw * bh];
    for y in 0..bh {
        for x in 0..bw {
            let p = page.get_pixel(bbox.x + x as u32, bbox.y + y as u32).0;
            let close = (0..3).all(|c| (p[c] as i32 - color[c] as i32).abs() <= 36);
            let paper = bright && imageops::is_paper(p[0], p[1], p[2], 210, 48);
            bg_like[y * bw + x] = close || paper;
        }
    }
    // Largest connected bg-like component overlapping the central area.
    let mut seen = vec![false; bw * bh];
    let mut best: Vec<usize> = Vec::new();
    for start in 0..bw * bh {
        if !bg_like[start] || seen[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(i) = stack.pop() {
            comp.push(i);
            let (x, y) = (i % bw, i / bw);
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < bw && ny < bh {
                    let n = ny * bw + nx;
                    if bg_like[n] && !seen[n] {
                        seen[n] = true;
                        stack.push(n);
                    }
                }
            }
        }
        let touches_centre = comp.iter().any(|&i| {
            let (x, y) = (i % bw, i / bw);
            x >= bw / 4 && x < bw * 3 / 4 && y >= bh / 4 && y < bh * 3 / 4
        });
        if touches_centre && comp.len() > best.len() {
            best = comp;
        }
    }
    let coverage = best.len() as f32 / (bw * bh) as f32;
    // A component covering essentially the whole rect is the artwork
    // background itself, not a bubble shape: use the rounded fallback.
    if coverage >= 0.30 && coverage <= 0.97 {
        let mut mask = vec![false; bw * bh];
        for i in best {
            mask[i] = true;
        }
        complete_shape(&mut mask, bw, bh);
        return dilate_mask(&mask, bw, bh, 1);
    }
    // Superellipse (exponent 4): rounded rectangle inscribed in the rect.
    let mut mask = vec![false; bw * bh];
    let (cx, cy) = (bw as f32 / 2.0, bh as f32 / 2.0);
    for y in 0..bh {
        for x in 0..bw {
            let dx = ((x as f32 + 0.5) - cx) / cx.max(1.0);
            let dy = ((y as f32 + 0.5) - cy) / cy.max(1.0);
            if dx.powi(4) + dy.powi(4) <= 1.0 {
                mask[y * bw + x] = true;
            }
        }
    }
    mask
}

pub struct HttpInpainter {
    pub endpoint: String,
    pub api_key: Option<String>,
}

#[derive(Serialize)]
struct Request<'a> {
    image_base64: &'a str,
    regions: Vec<[u32; 4]>,
}

#[derive(Deserialize)]
struct Response {
    image_base64: String,
}

impl Inpainter for HttpInpainter {
    fn name(&self) -> &str {
        "http"
    }

    fn inpaint(&self, page: &mut RgbaImage, detection: &Detection, bubbles: &[Bubble]) -> Result<()> {
        use base64::Engine as _;

        // Nothing to clean: do not send the page anywhere, and never let
        // a service response replace a page it had no business touching.
        if bubbles.is_empty() {
            return Ok(());
        }

        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(page.clone())
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .context("cannot encode page")?;
        let encoded = base64::engine::general_purpose::STANDARD.encode(&png);

        let regions = bubbles
            .iter()
            .map(|b| [b.rect.x, b.rect.y, b.rect.w, b.rect.h])
            .collect();

        let resp: Response = net::post_json(
            &self.endpoint,
            self.api_key.as_deref(),
            &Request {
                image_base64: &encoded,
                regions,
            },
            180,
            2,
        )?;

        let bytes = base64::engine::general_purpose::STANDARD
            .decode(resp.image_base64.as_bytes())
            .context("invalid base64 in inpainting response")?;
        let decoded = imageops::decode_rgba_limited(&bytes)
            .context("cannot decode inpainted image")?;
        if decoded.dimensions() != page.dimensions() {
            bail!(
                "inpainting service returned {:?}, expected {:?}",
                decoded.dimensions(),
                page.dimensions()
            );
        }
        // Composite only the bubble interiors back onto the original:
        // whatever the service did to the rest of the page (recompression,
        // hallucinated artwork, a rectangular patch) is discarded.
        let (w, h) = (page.width(), page.height());
        for bubble in bubbles {
            if bubble.label == 0 {
                let r = bubble.rect.clamp(w, h);
                for y in r.y..r.bottom() {
                    for x in r.x..r.right() {
                        page.put_pixel(x, y, *decoded.get_pixel(x, y));
                    }
                }
            } else {
                let (bbox, mask) =
                    bubble_shape_mask(&detection.labels, w, h, bubble.label, bubble.rect, 1);
                for y in 0..bbox.h as usize {
                    for x in 0..bbox.w as usize {
                        if mask[y * bbox.w as usize + x] {
                            let (px, py) = (bbox.x + x as u32, bbox.y + y as u32);
                            page.put_pixel(px, py, *decoded.get_pixel(px, py));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DetectConfig;
    use crate::detect::detect;

    #[test]
    fn fill_removes_dark_lettering() {
        let mut img = RgbaImage::from_pixel(200, 200, Rgba([40, 40, 40, 255]));
        for y in 40..160 {
            for x in 40..160 {
                img.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        // "lettering"
        for y in 90..110 {
            for x in 60..140 {
                img.put_pixel(x, y, Rgba([10, 10, 10, 255]));
            }
        }
        let det = detect(&img, &DetectConfig::default());
        assert_eq!(det.bubbles.len(), 1, "should detect the white square");

        let mut out = img.clone();
        FillInpainter { padding: 0 }
            .inpaint(&mut out, &det, &det.bubbles)
            .unwrap();

        assert_eq!(out.get_pixel(100, 100).0[..3], [255, 255, 255]);
        // artwork outside the bubble untouched
        assert_eq!(out.get_pixel(10, 10).0[..3], [40, 40, 40]);
    }
    #[test]
    fn fill_follows_bubble_shape_and_covers_strokes() {
        // Ellipse bubble with dark lettering and a stroke touching the
        // outline; artwork in the bbox corners must survive.
        let mut img = RgbaImage::from_pixel(240, 200, Rgba([40, 60, 90, 255]));
        for y in 20..180 {
            for x in 20..220 {
                let dx = (x as f32 - 120.0) / 100.0;
                let dy = (y as f32 - 100.0) / 80.0;
                if dx * dx + dy * dy <= 1.0 {
                    img.put_pixel(x, y, Rgba([255, 255, 255, 255]));
                }
            }
        }
        for y in 85..115 {
            for x in 60..180 {
                img.put_pixel(x, y, Rgba([10, 10, 10, 255]));
            }
        }
        // Stroke running to the bubble edge (no paper on its rows at the tip).
        for y in 98..102 {
            for x in 180..218 {
                img.put_pixel(x, y, Rgba([10, 10, 10, 255]));
            }
        }
        let det = detect(&img, &DetectConfig::default());
        assert_eq!(det.bubbles.len(), 1, "bubbles: {:?}", det.bubbles);
        let mut out = img.clone();
        FillInpainter { padding: 1 }
            .inpaint(&mut out, &det, &det.bubbles)
            .unwrap();
        assert_eq!(out.get_pixel(120, 100).0[..3], [255, 255, 255], "lettering erased");
        assert_eq!(out.get_pixel(200, 100).0[..3], [255, 255, 255], "edge stroke erased");
        assert_eq!(out.get_pixel(25, 25).0[..3], [40, 60, 90], "corner artwork kept");
        assert_eq!(out.get_pixel(215, 175).0[..3], [40, 60, 90], "corner artwork kept");
    }

    #[test]
    fn fill_preserves_bubble_gradient_under_lettering() {
        // Lilac gradient bubble (light top, deeper bottom) with dark
        // lettering across the middle: after cleaning, where the
        // lettering was must continue the gradient, not become one
        // flat dominant colour, and untouched gradient stays identical.
        let mut img = RgbaImage::from_pixel(360, 320, Rgba([45, 55, 75, 255]));
        for y in 30..290 {
            for x in 40..320 {
                let dx = (x as f32 - 180.0) / 140.0;
                let dy = (y as f32 - 160.0) / 130.0;
                if dx * dx + dy * dy <= 1.0 {
                    let t = (y - 30) as f32 / 260.0;
                    img.put_pixel(
                        x,
                        y,
                        Rgba([
                            (245.0 - 85.0 * t) as u8,
                            (240.0 - 95.0 * t) as u8,
                            250,
                            255,
                        ]),
                    );
                }
            }
        }
        for row in 0..3 {
            for y in 135 + row * 22..135 + row * 22 + 11 {
                for x in 110..250 {
                    img.put_pixel(x, y, Rgba([20, 20, 35, 255]));
                }
            }
        }
        let det = detect(&img, &DetectConfig::default());
        assert_eq!(det.bubbles.len(), 1, "bubbles: {:?}", det.bubbles);
        let mut out = img.clone();
        FillInpainter { padding: 1 }
            .inpaint(&mut out, &det, &det.bubbles)
            .unwrap();
        // Lettering gone at its centre, colour near the local gradient
        // (t~0.42 => roughly [209, 200, 250]), not flat white/dominant.
        let centre = out.get_pixel(180, 158).0;
        assert!(
            (190..=230).contains(&centre[0]) && centre[2] > 235,
            "gradient continued under lettering: {centre:?}"
        );
        // Top stays lighter than bottom: gradient preserved overall.
        assert!(out.get_pixel(180, 60).0[0] > out.get_pixel(180, 260).0[0] + 40);
        // Artwork outside untouched.
        assert_eq!(out.get_pixel(10, 10).0[..3], [45, 55, 75]);
    }

    #[test]
    fn synthetic_fill_is_not_a_white_rectangle() {
        // Bubble detection missed this ellipse (say it was tinted); the
        // synthetic clean must follow the ellipse, not paint its bbox.
        let mut img = RgbaImage::from_pixel(300, 240, Rgba([70, 40, 80, 255]));
        for y in 30..210 {
            for x in 40..260 {
                let dx = (x as f32 - 150.0) / 110.0;
                let dy = (y as f32 - 120.0) / 90.0;
                if dx * dx + dy * dy <= 1.0 {
                    img.put_pixel(x, y, Rgba([250, 248, 240, 255]));
                }
            }
        }
        for y in 105..135 {
            for x in 90..210 {
                img.put_pixel(x, y, Rgba([15, 15, 15, 255]));
            }
        }
        let rect = Rect::new(40, 30, 220, 180);
        fill_synthetic(&mut img, rect, [250, 248, 240, 255], &[]);
        assert_eq!(img.get_pixel(150, 120).0[..3], [250, 248, 240], "text erased");
        assert_eq!(img.get_pixel(45, 35).0[..3], [70, 40, 80], "corner kept");
        assert_eq!(img.get_pixel(255, 205).0[..3], [70, 40, 80], "corner kept");
    }

    #[test]
    fn synthetic_fill_on_artwork_uses_rounded_shape() {
        // Free-floating text: no background region to recover, so the
        // fallback must at least not paint square corners.
        let mut img = RgbaImage::from_pixel(200, 160, Rgba([30, 90, 60, 255]));
        for y in 70..90 {
            for x in 60..140 {
                img.put_pixel(x, y, Rgba([240, 240, 240, 255]));
            }
        }
        fill_synthetic(&mut img, Rect::new(40, 40, 120, 80), [30, 90, 60, 255], &[]);
        assert_eq!(img.get_pixel(100, 80).0[..3], [30, 90, 60], "text erased");
        assert_eq!(img.get_pixel(41, 41).0[..3], [30, 90, 60]);
    }
}
