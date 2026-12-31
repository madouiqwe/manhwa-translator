//! Low-level pixel helpers shared by detection, inpainting and rendering.

use std::io::Cursor;

use anyhow::{bail, Context, Result};
use image::{imageops, ImageReader, Limits, Rgba, RgbaImage};

use crate::types::Rect;

/// Hard caps for decoding untrusted page images (archives, JNI, HTTP).
/// A tall webtoon page fits comfortably; a decompression bomb does not.
pub const MAX_ENCODED_IMAGE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_IMAGE_DIMENSION: u32 = 20_000;
pub const MAX_IMAGE_PIXELS: u64 = 64_000_000;
const MAX_DECODE_ALLOC_BYTES: u64 = 256 * 1024 * 1024;

pub fn decode_rgba_limited(bytes: &[u8]) -> Result<RgbaImage> {
    decode_rgba_with_limits(
        bytes,
        MAX_ENCODED_IMAGE_BYTES,
        MAX_IMAGE_DIMENSION,
        MAX_IMAGE_PIXELS,
    )
}

fn decode_rgba_with_limits(
    bytes: &[u8],
    max_encoded_bytes: usize,
    max_dimension: u32,
    max_pixels: u64,
) -> Result<RgbaImage> {
    if bytes.len() > max_encoded_bytes {
        bail!(
            "encoded image is {} bytes, over the {max_encoded_bytes}-byte limit",
            bytes.len()
        );
    }
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("cannot identify image format")?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(max_dimension);
    limits.max_image_height = Some(max_dimension);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    reader.limits(limits);
    let image = reader.decode().context("cannot decode image")?;
    let (width, height) = (image.width(), image.height());
    if width > max_dimension || height > max_dimension {
        bail!("image dimensions {width}x{height} exceed the {max_dimension}px limit");
    }
    if u64::from(width) * u64::from(height) > max_pixels {
        bail!("image dimensions {width}x{height} exceed the {max_pixels}-pixel limit");
    }
    Ok(image.to_rgba8())
}

/// Rec. 601 luma, integer math.
pub fn to_luma(img: &RgbaImage) -> Vec<u8> {
    let mut out = Vec::with_capacity((img.width() * img.height()) as usize);
    for px in img.pixels() {
        let [r, g, b, _] = px.0;
        let y = (77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8;
        out.push(y.min(255) as u8);
    }
    out
}

/// Is this pixel plain "paper": bright and low-saturation.
pub fn is_paper(r: u8, g: u8, b: u8, min_luma: u8, max_tint: u8) -> bool {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let luma = ((77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8).min(255) as u8;
    luma >= min_luma && mx - mn <= max_tint
}

/// 1 where the pixel looks like speech-bubble paper, 0 elsewhere.
pub fn paper_mask(img: &RgbaImage, min_luma: u8, max_tint: u8) -> Vec<u8> {
    img.pixels()
        .map(|p| {
            let [r, g, b, _] = p.0;
            u8::from(is_paper(r, g, b, min_luma, max_tint))
        })
        .collect()
}

/// 1 where the pixel sits in a locally smooth region: its colour barely
/// changes towards the right and down neighbours. Flat and gradient
/// bubble interiors are smooth; lettering strokes, outlines and textured
/// artwork are not. This is the coloured-bubble counterpart of
/// `paper_mask` — a pastel or dark bubble is not bright neutral paper,
/// but its interior is still one smooth region enclosing the lettering.
pub fn smooth_mask(img: &RgbaImage, max_step: u8) -> Vec<u8> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut out = vec![0u8; w * h];
    let step_ok = |a: [u8; 4], b: [u8; 4]| {
        (0..3).all(|c| (a[c] as i32 - b[c] as i32).abs() <= max_step as i32)
    };
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x as u32, y as u32).0;
            let right_ok = x + 1 >= w || step_ok(p, img.get_pixel(x as u32 + 1, y as u32).0);
            let down_ok = y + 1 >= h || step_ok(p, img.get_pixel(x as u32, y as u32 + 1).0);
            out[y * w + x] = u8::from(right_ok && down_ok);
        }
    }
    out
}

/// Working copy for OCR only: upscale (capped so a tall page cannot blow
/// up memory), percentile contrast stretch, and a mild unsharp mask, so
/// small grey lettering becomes large dark lettering. The original page
/// is never modified — detection, inpainting and rendering keep using it
/// untouched, and OCR boxes are scaled back by the returned factor.
pub fn enhance_for_ocr(img: &RgbaImage, scale: f32, enhance: bool) -> (RgbaImage, f32) {
    let mut scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    let pixels = img.width() as f64 * img.height() as f64;
    // OCR working copies are capped well below the decode limit: past
    // ~16MP the extra pixels cost memory/time without helping OCR.
    let max_scale = (16_000_000f64 / pixels.max(1.0)).sqrt() as f32;
    if scale > max_scale {
        scale = max_scale.max(0.25);
    }
    let mut working = resize(img, scale);
    if !enhance || working.width() < 3 || working.height() < 3 {
        return (working, scale);
    }
    // Contrast stretch from luma percentiles (1%..99%), applied as one
    // gain/offset to every channel so hues survive (coloured lettering
    // on a coloured bubble keeps its separation).
    let mut hist = [0u64; 256];
    for px in working.pixels() {
        let [r, g, b, _] = px.0;
        hist[((77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8).min(255) as usize] += 1;
    }
    let total: u64 = hist.iter().sum();
    let percentile = |frac: f64| -> f32 {
        let target = (total as f64 * frac) as u64;
        let mut acc = 0u64;
        for (value, count) in hist.iter().enumerate() {
            acc += count;
            if acc >= target {
                return value as f32;
            }
        }
        255.0
    };
    let (lo, hi) = (percentile(0.01), percentile(0.99));
    if hi - lo >= 32.0 {
        let gain = 255.0 / (hi - lo);
        for px in working.pixels_mut() {
            for c in 0..3 {
                px.0[c] = ((px.0[c] as f32 - lo) * gain).clamp(0.0, 255.0) as u8;
            }
        }
    }
    // Unsharp mask: original + 0.8 * (original - 3x3 box blur).
    let src = working.clone();
    let (w, h) = (src.width() as i32, src.height() as i32);
    for y in 0..h {
        for x in 0..w {
            let mut sums = [0i32; 3];
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nx = (x + dx).clamp(0, w - 1) as u32;
                    let ny = (y + dy).clamp(0, h - 1) as u32;
                    let p = src.get_pixel(nx, ny).0;
                    for c in 0..3 {
                        sums[c] += p[c] as i32;
                    }
                }
            }
            let px = working.get_pixel_mut(x as u32, y as u32);
            for c in 0..3 {
                let blur = sums[c] / 9;
                let value = px.0[c] as i32 + ((px.0[c] as i32 - blur) * 4) / 5;
                px.0[c] = value.clamp(0, 255) as u8;
            }
        }
    }
    (working, scale)
}

/// One connected blob of the paper mask.
#[derive(Debug, Clone, Copy)]
pub struct Component {
    pub label: u32,
    pub area: u32,
    pub min_x: u32,
    pub min_y: u32,
    pub max_x: u32,
    pub max_y: u32,
    pub touches_border: bool,
    /// Bitmask of page sides touched: 1=left, 2=right, 4=top, 8=bottom.
    /// A bubble clipped by one page edge touches one side; page background
    /// and margins touch three or four.
    pub border_sides: u8,
}

impl Component {
    pub fn new(label: u32) -> Self {
        Self {
            label,
            area: 0,
            min_x: u32::MAX,
            min_y: u32::MAX,
            max_x: 0,
            max_y: 0,
            touches_border: false,
            border_sides: 0,
        }
    }

    pub fn rect(&self) -> Rect {
        if self.area == 0 {
            return Rect::new(0, 0, 0, 0);
        }
        Rect::new(
            self.min_x,
            self.min_y,
            self.max_x - self.min_x + 1,
            self.max_y - self.min_y + 1,
        )
    }

    pub fn fill_ratio(&self) -> f32 {
        let area = self.rect().area() as f32;
        if area <= 0.0 {
            0.0
        } else {
            self.area as f32 / area
        }
    }

    pub fn aspect(&self) -> f32 {
        let r = self.rect();
        r.w as f32 / r.h.max(1) as f32
    }
}

/// 4-connected labelling of a binary mask. Returns `(labels, components)`.
/// Label 0 is background; component `i` has `labels[i] == components[i].label`.
pub fn label_components(mask: &[u8], w: usize, h: usize) -> (Vec<u32>, Vec<Component>) {
    debug_assert_eq!(mask.len(), w * h);
    let mut labels = vec![0u32; mask.len()];
    let mut comps: Vec<Component> = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    let mut next_label = 0u32;

    for start in 0..mask.len() {
        if mask[start] == 0 || labels[start] != 0 {
            continue;
        }
        next_label += 1;
        let mut comp = Component::new(next_label);
        labels[start] = next_label;
        stack.push(start as u32);

        while let Some(raw) = stack.pop() {
            let idx = raw as usize;
            let x = idx % w;
            let y = idx / w;

            comp.area += 1;
            let (x32, y32) = (x as u32, y as u32);
            comp.min_x = comp.min_x.min(x32);
            comp.min_y = comp.min_y.min(y32);
            comp.max_x = comp.max_x.max(x32);
            comp.max_y = comp.max_y.max(y32);
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                comp.touches_border = true;
                if x == 0 {
                    comp.border_sides |= 1;
                }
                if x + 1 == w {
                    comp.border_sides |= 2;
                }
                if y == 0 {
                    comp.border_sides |= 4;
                }
                if y + 1 == h {
                    comp.border_sides |= 8;
                }
            }

            let mut visit = |nx: usize, ny: usize, stack: &mut Vec<u32>| {
                let n = ny * w + nx;
                if mask[n] != 0 && labels[n] == 0 {
                    labels[n] = next_label;
                    stack.push(n as u32);
                }
            };
            if x > 0 {
                visit(x - 1, y, &mut stack);
            }
            if x + 1 < w {
                visit(x + 1, y, &mut stack);
            }
            if y > 0 {
                visit(x, y - 1, &mut stack);
            }
            if y + 1 < h {
                visit(x, y + 1, &mut stack);
            }
        }
        comps.push(comp);
    }

    (labels, comps)
}

/// The most common colour inside one labelled component.
pub fn dominant_color(img: &RgbaImage, labels: &[u32], label: u32) -> [u8; 4] {
    const B: usize = 32;
    let mut count = vec![0u32; B * B * B];
    let mut sums = vec![[0u64; 3]; B * B * B];

    for (i, px) in img.pixels().enumerate() {
        if labels.get(i).copied().unwrap_or(0) != label {
            continue;
        }
        let [r, g, b, _] = px.0;
        let k = ((r as usize >> 3) * B + (g as usize >> 3)) * B + (b as usize >> 3);
        count[k] += 1;
        sums[k][0] += r as u64;
        sums[k][1] += g as u64;
        sums[k][2] += b as u64;
    }

    let mut best = 0usize;
    for (k, c) in count.iter().enumerate() {
        if *c > count[best] {
            best = k;
        }
    }
    if count[best] == 0 {
        return [255, 255, 255, 255];
    }
    let n = count[best] as u64;
    [
        (sums[best][0] / n) as u8,
        (sums[best][1] / n) as u8,
        (sums[best][2] / n) as u8,
        255,
    ]
}

pub fn crop(img: &RgbaImage, r: Rect) -> RgbaImage {
    let r = r.clamp(img.width(), img.height());
    if r.is_empty() {
        return RgbaImage::new(1, 1);
    }
    imageops::crop_imm(img, r.x, r.y, r.w, r.h).to_image()
}

/// Resize by a uniform `scale` using a triangle filter.
pub fn resize(img: &RgbaImage, scale: f32) -> RgbaImage {
    if (scale - 1.0).abs() < f32::EPSILON || scale <= 0.0 {
        return img.clone();
    }
    let nw = ((img.width() as f32 * scale).round() as u32).max(1);
    let nh = ((img.height() as f32 * scale).round() as u32).max(1);
    imageops::resize(img, nw, nh, imageops::FilterType::Triangle)
}

/// Alpha-blend `color` over `canvas` with the given coverage (0-255).
pub fn blend(canvas: &mut RgbaImage, x: i64, y: i64, color: [u8; 4], coverage: u8) {
    let (w, h) = (canvas.width() as i64, canvas.height() as i64);
    if x < 0 || y < 0 || x >= w || y >= h || coverage == 0 {
        return;
    }
    let a = coverage as u32 * color[3] as u32 / 255;
    if a == 0 {
        return;
    }
    let px = canvas.get_pixel_mut(x as u32, y as u32);
    let [dr, dg, db, da] = px.0;
    let inv = 255 - a;
    px.0 = [
        ((color[0] as u32 * a + dr as u32 * inv) / 255) as u8,
        ((color[1] as u32 * a + dg as u32 * inv) / 255) as u8,
        ((color[2] as u32 * a + db as u32 * inv) / 255) as u8,
        (da as u32 + a.saturating_sub(da as u32 * a / 255)).min(255) as u8,
    ];
}

/// Separable max-filter (dilation) over a coverage mask.
pub fn dilate(mask: &[u8], w: usize, h: usize, radius: u32) -> Vec<u8> {
    if radius == 0 {
        return mask.to_vec();
    }
    let r = radius as usize;
    let mut tmp = vec![0u8; mask.len()];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let lo = x.saturating_sub(r);
            let hi = (x + r).min(w - 1);
            let mut m = 0u8;
            for xx in lo..=hi {
                m = m.max(mask[row + xx]);
            }
            tmp[row + x] = m;
        }
    }
    let mut out = vec![0u8; mask.len()];
    for y in 0..h {
        let lo = y.saturating_sub(r);
        let hi = (y + r).min(h - 1);
        for x in 0..w {
            let mut m = 0u8;
            for yy in lo..=hi {
                m = m.max(tmp[yy * w + x]);
            }
            out[y * w + x] = m;
        }
    }
    out
}

/// Debug helper: paint every detected bubble region in translucent red.
pub fn highlight_labels(img: &RgbaImage, labels: &[u32], label_set: &[u32]) -> RgbaImage {
    let mut out = img.clone();
    let mut hits = std::collections::HashSet::new();
    for l in label_set {
        hits.insert(*l);
    }
    for (i, px) in out.pixels_mut().enumerate() {
        if hits.contains(&labels[i]) {
            let [r, g, b, a] = px.0;
            px.0 = [
                r / 2 + 128,
                g / 2,
                b / 2,
                a,
            ];
        }
    }
    out
}

#[allow(dead_code)]
pub fn solid(w: u32, h: u32, color: [u8; 4]) -> RgbaImage {
    RgbaImage::from_pixel(w, h, Rgba(color))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn components_are_found() {
        let mut mask = vec![0u8; 20 * 20];
        for y in 2..8 {
            for x in 2..8 {
                mask[y * 20 + x] = 1;
            }
        }
        for y in 12..18 {
            for x in 12..18 {
                mask[y * 20 + x] = 1;
            }
        }
        let (labels, comps) = label_components(&mask, 20, 20);
        assert_eq!(comps.len(), 2);
        assert_eq!(comps[0].area, 36);
        assert_eq!(comps[0].rect(), Rect::new(2, 2, 6, 6));
        assert!((comps[0].fill_ratio() - 1.0).abs() < 1e-6);
        assert_eq!(labels[0], 0);
        assert_eq!(labels[2 * 20 + 2], 1);
    }

    #[test]
    fn paper_detection() {
        assert!(is_paper(250, 250, 248, 232, 40));
        assert!(!is_paper(240, 120, 120, 232, 40));
        assert!(!is_paper(20, 20, 20, 232, 40));
    }

    #[test]
    fn limited_decode_rejects_oversized_input_and_dimensions() {
        let mut png = Vec::new();
        RgbaImage::from_pixel(4, 3, Rgba([255, 255, 255, 255]))
            .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        assert_eq!(decode_rgba_limited(&png).unwrap().dimensions(), (4, 3));
        // Encoded-size cap.
        assert!(decode_rgba_with_limits(&png, 8, 20_000, 64_000_000).is_err());
        // Dimension cap (4px wide over a 3px limit).
        assert!(decode_rgba_with_limits(&png, usize::MAX, 3, 64_000_000).is_err());
        // Pixel-count cap (12 pixels over an 11-pixel limit).
        assert!(decode_rgba_with_limits(&png, usize::MAX, 20_000, 11).is_err());
    }

    #[test]
    fn smooth_mask_separates_gradient_from_lettering() {
        // Vertical gradient (smooth) with a dark lettering bar.
        let mut img = RgbaImage::new(60, 60);
        for y in 0..60 {
            for x in 0..60 {
                img.put_pixel(x, y, Rgba([200, 120 + (y as u8), 200, 255]));
            }
        }
        for y in 28..34 {
            for x in 15..45 {
                img.put_pixel(x, y, Rgba([10, 10, 10, 255]));
            }
        }
        let mask = smooth_mask(&img, 10);
        assert_eq!(mask[5 * 60 + 30], 1, "gradient interior is smooth");
        assert_eq!(mask[30 * 60 + 44], 0, "lettering edge is not smooth");
        assert_eq!(mask[27 * 60 + 30], 0, "pixel above lettering sees the step");
    }

    #[test]
    fn ocr_enhancement_upscales_and_darkens_small_grey_text() {
        // Washed-out page: light grey paper, mid-grey tiny lettering.
        let mut img = RgbaImage::from_pixel(100, 80, Rgba([225, 225, 225, 255]));
        for y in 38..42 {
            for x in 30..70 {
                img.put_pixel(x, y, Rgba([150, 150, 150, 255]));
            }
        }
        let before = img.clone();
        let (out, scale) = enhance_for_ocr(&img, 2.0, true);
        assert_eq!(scale, 2.0);
        assert_eq!(out.dimensions(), (200, 160));
        let centre = out.get_pixel(100, 80).0[0];
        assert!(centre < 110, "lettering darkened, got {centre}");
        let paper = out.get_pixel(10, 10).0[0];
        assert!(paper > 240, "paper brightened, got {paper}");
        assert_eq!(img, before, "original page untouched");
        // Enhancement off = plain resize; huge scale is capped.
        let (plain, _) = enhance_for_ocr(&img, 2.0, false);
        assert!(plain.get_pixel(100, 80).0[0] >= 140);
        let (_, capped) = enhance_for_ocr(&img, 100.0, false);
        assert!(capped < 100.0, "scale capped by pixel budget: {capped}");
    }

    #[test]
    fn dilation_grows_blob() {
        let mut mask = vec![0u8; 11 * 11];
        mask[5 * 11 + 5] = 255;
        let out = dilate(&mask, 11, 11, 1);
        let filled = out.iter().filter(|v| **v > 0).count();
        assert_eq!(filled, 9);
    }
}
