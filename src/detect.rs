//! Speech-bubble segmentation.
//!
//! Webtoon bubbles are large, near-white, convex blobs surrounded by darker
//! artwork, which makes a mask + connected-component pass surprisingly
//! effective and fast (a few milliseconds per page). Filters reject page
//! margins, panels and tiny highlights.

use image::RgbaImage;

use crate::config::DetectConfig;
use crate::imageops::{self, Component};
use crate::types::Rect;

/// A detected speech bubble.
#[derive(Debug, Clone, Copy)]
pub struct Bubble {
    pub id: u32,
    /// Label in `Detection::labels`.
    pub label: u32,
    pub rect: Rect,
    pub area: u32,
}

/// Result of one detection pass, kept around so later stages can reuse the
/// pixel-accurate label map (inpainting needs it).
pub struct Detection {
    pub width: u32,
    pub height: u32,
    pub labels: Vec<u32>,
    pub bubbles: Vec<Bubble>,
}

impl Detection {
    pub fn bubble(&self, id: u32) -> Option<&Bubble> {
        self.bubbles.iter().find(|b| b.id == id)
    }
}

pub fn detect(img: &RgbaImage, cfg: &DetectConfig) -> Detection {
    let (w, h) = (img.width(), img.height());
    let (wus, hus) = (w as usize, h as usize);
    let page_area = (w as f32) * (h as f32);

    let mask = imageops::paper_mask(img, cfg.min_luma, cfg.max_tint);
    let (labels, comps) = imageops::label_components(&mask, wus, hus);

    let mut bubbles: Vec<Bubble> = comps
        .iter()
        .filter(|c| accept(c, cfg, w, h, page_area))
        .map(|c| Bubble {
            id: 0,
            label: c.label,
            rect: c.rect().expand(cfg.pad_px).clamp(w, h),
            area: c.area,
        })
        .collect();

    // Reading order: top-to-bottom, then left-to-right, with a row tolerance
    // so two bubbles on the same visual line are ordered by x.
    let row = cfg.reading_order_row.max(1);
    bubbles.sort_by_key(|b| (b.rect.y / row, b.rect.x, b.rect.y));
    for (i, b) in bubbles.iter_mut().enumerate() {
        b.id = i as u32;
    }

    Detection {
        width: w,
        height: h,
        labels,
        bubbles,
    }
}

fn accept(c: &Component, cfg: &DetectConfig, w: u32, h: u32, page_area: f32) -> bool {
    let r = c.rect();
    if r.is_empty() {
        return false;
    }
    let area = c.area as f32;
    if area < page_area * cfg.min_area_pct || area > page_area * cfg.max_area_pct {
        return false;
    }
    if r.w < cfg.min_dim_px || r.h < cfg.min_dim_px {
        return false;
    }
    if c.fill_ratio() < cfg.min_fill_ratio {
        return false;
    }
    let aspect = c.aspect();
    if aspect > cfg.max_aspect || aspect < 1.0 / cfg.max_aspect {
        return false;
    }
    // A blob that hugs the page edge is a margin or a gutter, not a bubble.
    if cfg.border_margin_px > 0 {
        let m = cfg.border_margin_px;
        let near_edge = r.x <= m || r.y <= m || r.right() + m >= w || r.bottom() + m >= h;
        if near_edge && c.touches_border {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    fn page_with_bubbles() -> RgbaImage {
        let mut img = RgbaImage::from_pixel(400, 600, Rgba([90, 110, 90, 255]));
        // bubble 1
        for y in 50..150 {
            for x in 40..200 {
                let dx = (x as i32 - 120) as f32 / 80.0;
                let dy = (y as i32 - 100) as f32 / 50.0;
                if dx * dx + dy * dy <= 1.0 {
                    img.put_pixel(x, y, Rgba([252, 252, 250, 255]));
                }
            }
        }
        // bubble 2
        for y in 300..420 {
            for x in 220..360 {
                let dx = (x as i32 - 290) as f32 / 70.0;
                let dy = (y as i32 - 360) as f32 / 60.0;
                if dx * dx + dy * dy <= 1.0 {
                    img.put_pixel(x, y, Rgba([255, 255, 255, 255]));
                }
            }
        }
        img
    }

    #[test]
    fn finds_bubbles_in_reading_order() {
        let img = page_with_bubbles();
        let det = detect(&img, &DetectConfig::default());
        assert_eq!(det.bubbles.len(), 2, "bubbles: {:?}", det.bubbles);
        assert!(det.bubbles[0].rect.y < det.bubbles[1].rect.y);
        assert!(det.bubbles[0].rect.w > 100);
        // label map is page sized and non-zero inside the bubble
        let b = det.bubbles[0];
        let idx = (b.rect.y + b.rect.h / 2) as usize * det.width as usize
            + (b.rect.x + b.rect.w / 2) as usize;
        assert_ne!(det.labels[idx], 0);
    }

    #[test]
    fn ignores_page_background_and_art() {
        let mut img = RgbaImage::from_pixel(400, 600, Rgba([250, 250, 250, 255]));
        // dark art on a white page: the white area touches the border and is huge
        for y in 100..500 {
            for x in 100..300 {
                img.put_pixel(x, y, Rgba([30, 40, 60, 255]));
            }
        }
        let det = detect(&img, &DetectConfig::default());
        assert!(det.bubbles.is_empty());
    }
}
