//! Source-text removal ("cleaning").
//!
//! Webtoon bubbles are flat paper, so a per-row span fill of the bubble's own
//! connected component removes the lettering without touching the bubble
//! outline, in milliseconds. Gradients and textured bubbles need the `http`
//! mode (LaMa / IOPaint style service).

use std::io::Cursor;

use anyhow::{bail, Context, Result};
use image::{ImageFormat, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::config::{InpaintConfig, InpaintMode};
use crate::detect::{Bubble, Detection};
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
        InpaintMode::Http => Box::new(HttpInpainter {
            endpoint: cfg
                .http_endpoint
                .clone()
                .ok_or_else(|| anyhow::anyhow!("inpaint.http_endpoint is required for http mode"))?,
            api_key: cfg.http_api_key.clone(),
        }),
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
        let wus = w as usize;

        for bubble in bubbles {
            let color = imageops::dominant_color(page, &detection.labels, bubble.label);
            let r = bubble.rect.clamp(w, h);
            let pad = self.padding;

            for y in r.y..r.bottom() {
                let row = y as usize * wus;
                let mut first: Option<u32> = None;
                let mut last = 0u32;
                for x in r.x..r.right() {
                    if detection.labels[row + x as usize] == bubble.label {
                        if first.is_none() {
                            first = Some(x);
                        }
                        last = x;
                    }
                }
                let Some(x0) = first else { continue };
                // Stroke pixels are dark and unlabelled, so filling the whole
                // row span is what actually erases the lettering.
                let from = x0.saturating_sub(pad);
                let to = (last + pad).min(w - 1);
                for x in from..=to {
                    page.put_pixel(x, y, Rgba(color));
                }
            }
        }
        Ok(())
    }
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

    fn inpaint(&self, page: &mut RgbaImage, _detection: &Detection, bubbles: &[Bubble]) -> Result<()> {
        use base64::Engine as _;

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
        let decoded = image::load_from_memory(&bytes)
            .context("cannot decode inpainted image")?
            .to_rgba8();
        if decoded.dimensions() != page.dimensions() {
            bail!(
                "inpainting service returned {:?}, expected {:?}",
                decoded.dimensions(),
                page.dimensions()
            );
        }
        *page = decoded;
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
}
