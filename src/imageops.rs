//! Low-level pixel helpers shared by detection, inpainting and rendering.

use crate::types::Rect;
use image::{imageops, Rgba, RgbaImage};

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
    fn dilation_grows_blob() {
        let mut mask = vec![0u8; 11 * 11];
        mask[5 * 11 + 5] = 255;
        let out = dilate(&mask, 11, 11, 1);
        let filled = out.iter().filter(|v| **v > 0).count();
        assert_eq!(filled, 9);
    }
}
