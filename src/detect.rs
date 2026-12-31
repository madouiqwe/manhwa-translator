//! Speech-bubble segmentation.
//!
//! Webtoon bubbles are large, near-white, convex blobs surrounded by darker
//! artwork, which makes a mask + connected-component pass surprisingly
//! effective and fast (a few milliseconds per page). Filters reject page
//! margins, panels and tiny highlights.
//!
//! Two cases the plain component pass used to miss, both common in real
//! chapters (and visible in reader screenshots):
//! * bubbles clipped by a page edge — they touch the border, but only on
//!   one or two sides, unlike page background/margins which touch three
//!   or four;
//! * overlapping/touching bubbles — the paper mask merges them into one
//!   component, so they were lettered as a single bubble and the text
//!   overflowed into the neighbour. Merged components are split at the
//!   neck between their distance-transform peaks (a small watershed);
//! * coloured / gradient bubbles — pastel, tinted or dark bubbles are
//!   not bright neutral paper, so a second pass looks for locally
//!   *smooth* regions (flat or slowly grading colour) that enclose
//!   contrasting lettering and are ringed by a contrasting outline.
///   The lettering+outline requirements are what keep flat artwork
///   (sky, clothing, hair) from becoming phantom bubbles.

use std::collections::{HashMap, VecDeque};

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
    let (mut labels, comps) = imageops::label_components(&mask, wus, hus);
    let mut next_label = comps.iter().map(|c| c.label).max().unwrap_or(0);

    // Pixel lists for candidate components only, gathered in one scan.
    let candidates: Vec<&Component> = comps
        .iter()
        .filter(|c| classify(c, cfg, w, h, page_area) != Class::Reject)
        .collect();
    let wanted: std::collections::HashSet<u32> = candidates.iter().map(|c| c.label).collect();
    let mut pixels_of: HashMap<u32, Vec<u32>> = HashMap::new();
    for (idx, &label) in labels.iter().enumerate() {
        if label != 0 && wanted.contains(&label) {
            pixels_of.entry(label).or_default().push(idx as u32);
        }
    }

    let mut bubbles: Vec<Bubble> = Vec::new();
    for comp in candidates {
        let class = classify(comp, cfg, w, h, page_area);
        let pixels = pixels_of.remove(&comp.label).unwrap_or_default();
        let parts = split_component(
            &mut labels,
            wus,
            hus,
            comp.label,
            pixels,
            comp.rect(),
            cfg,
            &mut next_label,
            0,
        );
        // A component that only qualified as "maybe two merged bubbles"
        // must actually split into plausible bubbles; unsplit, it stays
        // rejected (sky, clothing highlights, panel paper…).
        if class == Class::SplittableOnly && parts.len() < 2 {
            continue;
        }
        for (label, rect, area) in parts {
            if class == Class::SplittableOnly
                && !part_plausible(rect, area, cfg, page_area)
            {
                continue;
            }
            bubbles.push(Bubble {
                id: 0,
                label,
                rect: rect.expand(cfg.pad_px).clamp(w, h),
                area,
            });
        }
    }

    if cfg.colored {
        detect_colored(img, cfg, &mut labels, &mut next_label, &mut bubbles);
    }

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


/// Second detection pass for coloured / gradient bubbles.
///
/// A candidate is a locally smooth component (see `imageops::smooth_mask`)
/// with bubble geometry that (a) is not already a paper bubble, (b)
/// encloses contrasting lettering — enclosed non-smooth pixels whose
/// colour is far from the bubble's mean — and (c) is mostly ringed by
/// pixels contrasting with that mean (the outline / surrounding art).
/// Flat sky or clothing fails (b); a smooth patch of artwork without an
/// outline fails (c).
fn detect_colored(
    img: &RgbaImage,
    cfg: &DetectConfig,
    labels: &mut [u32],
    next_label: &mut u32,
    bubbles: &mut Vec<Bubble>,
) {
    let (w, h) = (img.width(), img.height());
    let (wus, hus) = (w as usize, h as usize);
    let page_area = w as f32 * h as f32;
    let mask = imageops::smooth_mask(img, 10);
    let (smooth_labels, comps) = imageops::label_components(&mask, wus, hus);

    for comp in &comps {
        let r = comp.rect();
        let area = comp.area as f32;
        if r.is_empty()
            || area < page_area * cfg.min_area_pct
            || area > page_area * cfg.max_area_pct
            || r.w < cfg.min_dim_px
            || r.h < cfg.min_dim_px
            || comp.fill_ratio() < 0.35
            || comp.aspect() > cfg.max_aspect
            || comp.aspect() < 1.0 / cfg.max_aspect
            || comp.border_sides.count_ones() >= 3
        {
            continue;
        }
        // Already claimed by the paper pass? A gradient bubble is the
        // exception: its bright top is claimed as a small paper bubble
        // while the smooth region is the whole bubble — then the
        // coloured candidate replaces the partial paper claim.
        let (cx, cy) = r.center();
        let overlapping: Vec<usize> = bubbles
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.rect.contains(cx, cy)
                    || b.rect
                        .intersection(&r)
                        .map(|i| i.area() as f32 > 0.3 * r.area() as f32 || i.area() as f32 > 0.5 * b.rect.area() as f32)
                        .unwrap_or(false)
            })
            .map(|(i, _)| i)
            .collect();
        let replaces_partial = !overlapping.is_empty()
            && overlapping
                .iter()
                .all(|&i| r.area() as f32 > 1.5 * bubbles[i].rect.area() as f32);
        if !overlapping.is_empty() && !replaces_partial {
            continue;
        }
        // Mean colour of the smooth interior; paper-coloured means the
        // first pass owns it (or rejected it for a reason).
        let mut sums = [0u64; 3];
        let mut pixels: Vec<u32> = Vec::with_capacity(comp.area as usize);
        for y in r.y..r.bottom() {
            for x in r.x..r.right() {
                let idx = y as usize * wus + x as usize;
                if smooth_labels[idx] == comp.label {
                    let p = img.get_pixel(x, y).0;
                    for c in 0..3 {
                        sums[c] += p[c] as u64;
                    }
                    pixels.push(idx as u32);
                }
            }
        }
        if pixels.is_empty() {
            continue;
        }
        let n = pixels.len() as u64;
        let mean = [
            (sums[0] / n) as i32,
            (sums[1] / n) as i32,
            (sums[2] / n) as i32,
        ];
        if imageops::is_paper(mean[0] as u8, mean[1] as u8, mean[2] as u8, cfg.min_luma, cfg.max_tint) {
            continue;
        }
        let colour_distance = |p: [u8; 4]| -> i32 {
            (0..3).map(|c| (p[c] as i32 - mean[c]).abs()).max().unwrap_or(0)
        };

        // Enclosed lettering: non-component pixels inside the bbox that
        // cannot reach the bbox border without crossing the component.
        let (bw, bh) = (r.w as usize, r.h as usize);
        let mut outside = vec![false; bw * bh];
        let mut stack: Vec<usize> = Vec::new();
        let mut seed = |i: usize, stack: &mut Vec<usize>| {
            let (x, y) = (r.x as usize + i % bw, r.y as usize + i / bw);
            if smooth_labels[y * wus + x] != comp.label && !outside[i] {
                outside[i] = true;
                stack.push(i);
            }
        };
        for x in 0..bw {
            seed(x, &mut stack);
            seed((bh - 1) * bw + x, &mut stack);
        }
        for y in 0..bh {
            seed(y * bw, &mut stack);
            seed(y * bw + bw - 1, &mut stack);
        }
        while let Some(i) = stack.pop() {
            let (x, y) = (i % bw, i / bw);
            if x > 0 {
                seed(i - 1, &mut stack);
            }
            if x + 1 < bw {
                seed(i + 1, &mut stack);
            }
            if y > 0 {
                seed(i - bw, &mut stack);
            }
            if y + 1 < bh {
                seed(i + bw, &mut stack);
            }
        }
        let (mut holes, mut hole_distance) = (0u64, 0u64);
        for y in 0..bh {
            for x in 0..bw {
                let (px, py) = (r.x as usize + x, r.y as usize + y);
                if smooth_labels[py * wus + px] != comp.label && !outside[y * bw + x] {
                    holes += 1;
                    hole_distance +=
                        colour_distance(img.get_pixel(px as u32, py as u32).0) as u64;
                }
            }
        }
        let hole_ratio = holes as f32 / (comp.area as f32 + holes as f32);
        if !(0.01..=0.35).contains(&hole_ratio)
            || holes == 0
            || hole_distance / holes.max(1) < 60
        {
            continue;
        }

        // Outline ring: pixels a few steps outside the component should
        // mostly contrast with the bubble colour. (Immediate neighbours
        // are the smooth mask's own erosion band — same colour — so the
        // ring is sampled at distance 3, past outline and lettering
        // edges alike.)
        let mut distance: std::collections::HashMap<u32, u8> =
            pixels.iter().map(|&idx| (idx, 0)).collect();
        let mut frontier: Vec<u32> = pixels.clone();
        for step in 1..=3u8 {
            let mut next = Vec::new();
            for &idx in &frontier {
                let (x, y) = ((idx as usize % wus) as i32, (idx as usize / wus) as i32);
                for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let nidx = (ny as usize * wus + nx as usize) as u32;
                    if !distance.contains_key(&nidx) {
                        distance.insert(nidx, step);
                        next.push(nidx);
                    }
                }
            }
            frontier = next;
        }
        let (mut ring, mut ring_contrast) = (0u64, 0u64);
        for (&idx, &d) in &distance {
            if d == 3 {
                ring += 1;
                let (x, y) = ((idx as usize % wus) as u32, (idx as usize / wus) as u32);
                if colour_distance(img.get_pixel(x, y).0) > 50 {
                    ring_contrast += 1;
                }
            }
        }
        if ring == 0 || (ring_contrast as f32 / ring as f32) < 0.45 {
            continue;
        }

        if replaces_partial {
            let mut keep = Vec::with_capacity(bubbles.len());
            for (i, b) in bubbles.drain(..).enumerate() {
                if !overlapping.contains(&i) {
                    keep.push(b);
                }
            }
            *bubbles = keep;
        }
        // Claim the pixels in the shared label map (never overwriting a
        // paper bubble). No watershed split here: the smooth mask wraps
        // the lettering, so its distance peaks are lobes around the
        // text block and splitting would shred one bubble into pieces.
        // (Two merged coloured bubbles therefore stay one bubble — a
        // known limit.) The smooth mask erodes ~2px around
        // lettering/outline, so pad a little more.
        *next_label += 1;
        let label = *next_label;
        for &idx in &pixels {
            if labels[idx as usize] == 0 {
                labels[idx as usize] = label;
            }
        }
        bubbles.push(Bubble {
            id: 0,
            label,
            rect: r.expand(cfg.pad_px + 2).clamp(w, h),
            area: comp.area,
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Accept,
    /// Fails fill/aspect alone: could be two merged bubbles. Kept only if
    /// the watershed split produces plausible parts.
    SplittableOnly,
    Reject,
}

fn classify(c: &Component, cfg: &DetectConfig, w: u32, h: u32, page_area: f32) -> Class {
    let r = c.rect();
    if r.is_empty() {
        return Class::Reject;
    }
    let area = c.area as f32;
    if area < page_area * cfg.min_area_pct || area > page_area * cfg.max_area_pct {
        return Class::Reject;
    }
    if r.w < cfg.min_dim_px || r.h < cfg.min_dim_px {
        return Class::Reject;
    }
    // Page background and margins hug the border on three or four sides
    // (or span the whole page). A real bubble clipped by the page edge
    // touches one side, a corner bubble two — those must be kept, they
    // carry dialogue like any other bubble.
    if cfg.border_margin_px > 0 && c.touches_border {
        let sides = c.border_sides.count_ones();
        let spans_w = r.w as f32 >= w as f32 * 0.94;
        let spans_h = r.h as f32 >= h as f32 * 0.94;
        if sides >= 3 || (spans_w && spans_h) {
            return Class::Reject;
        }
    }
    let fill_ok = c.fill_ratio() >= cfg.min_fill_ratio;
    let aspect = c.aspect();
    let aspect_ok = aspect <= cfg.max_aspect && aspect >= 1.0 / cfg.max_aspect;
    if fill_ok && aspect_ok {
        return Class::Accept;
    }
    // Merged overlapping bubbles are L- or peanut-shaped: low fill and/or
    // elongated. Give the splitter a chance before rejecting.
    if c.fill_ratio() >= 0.25 && aspect <= cfg.max_aspect * 2.0 && aspect >= 1.0 / (cfg.max_aspect * 2.0) {
        return Class::SplittableOnly;
    }
    Class::Reject
}

fn part_plausible(rect: Rect, area: u32, cfg: &DetectConfig, page_area: f32) -> bool {
    if rect.w < cfg.min_dim_px || rect.h < cfg.min_dim_px {
        return false;
    }
    if (area as f32) < page_area * cfg.min_area_pct * 0.6 {
        return false;
    }
    let fill = area as f32 / rect.area().max(1) as f32;
    fill >= cfg.min_fill_ratio * 0.8
}

/// Split one paper component into one or more bubbles.
///
/// A single convex bubble has one distance-transform peak (or a ridge);
/// two overlapping bubbles have two peaks joined by a saddle that is
/// clearly narrower than either peak. When such a pair exists, pixels are
/// assigned to the nearer peak by geodesic BFS inside the component, the
/// second part gets a fresh label, and each part is re-examined.
#[allow(clippy::too_many_arguments)]
fn split_component(
    labels: &mut [u32],
    w: usize,
    h: usize,
    label: u32,
    pixels: Vec<u32>,
    rect: Rect,
    cfg: &DetectConfig,
    next_label: &mut u32,
    depth: u32,
) -> Vec<(u32, Rect, u32)> {
    let single = |pixels: &Vec<u32>| vec![(label, rect, pixels.len() as u32)];
    if depth >= 2 || pixels.len() < 400 {
        return single(&pixels);
    }
    let Some((peak_a, peak_b)) = find_peak_pair(&pixels, rect, w, h, cfg) else {
        return single(&pixels);
    };

    // Geodesic assignment: BFS from both peaks, staying inside the part.
    let member: std::collections::HashSet<u32> = pixels.iter().copied().collect();
    let mut owner: HashMap<u32, u8> = HashMap::with_capacity(pixels.len());
    let mut queue: VecDeque<u32> = VecDeque::new();
    owner.insert(peak_a, 0);
    owner.insert(peak_b, 1);
    queue.push_back(peak_a);
    queue.push_back(peak_b);
    while let Some(idx) = queue.pop_front() {
        let side = owner[&idx];
        let (x, y) = ((idx as usize) % w, (idx as usize) / w);
        let mut visit = |nx: usize, ny: usize, queue: &mut VecDeque<u32>| {
            let n = (ny * w + nx) as u32;
            if member.contains(&n) && !owner.contains_key(&n) {
                owner.insert(n, side);
                queue.push_back(n);
            }
        };
        if x > 0 {
            visit(x - 1, y, &mut queue);
        }
        if x + 1 < w {
            visit(x + 1, y, &mut queue);
        }
        if y > 0 {
            visit(x, y - 1, &mut queue);
        }
        if y + 1 < h {
            visit(x, y + 1, &mut queue);
        }
    }
    let (mut part_a, mut part_b): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    for &idx in &pixels {
        match owner.get(&idx) {
            Some(1) => part_b.push(idx),
            _ => part_a.push(idx),
        }
    }
    let rect_a = pixels_rect(&part_a, w);
    let rect_b = pixels_rect(&part_b, w);
    // Both halves must look like bubbles on their own; otherwise the
    // "second peak" was a lobe of one bubble and splitting would invent
    // a phantom bubble.
    let plausible = |rect: Rect, area: usize| {
        rect.w >= cfg.min_dim_px
            && rect.h >= cfg.min_dim_px
            && area as f32 / rect.area().max(1) as f32 >= cfg.min_fill_ratio * 0.75
    };
    if !plausible(rect_a, part_a.len()) || !plausible(rect_b, part_b.len()) {
        return single(&pixels);
    }

    *next_label += 1;
    let label_b = *next_label;
    for &idx in &part_b {
        labels[idx as usize] = label_b;
    }
    let mut out = split_component(labels, w, h, label, part_a, rect_a, cfg, next_label, depth + 1);
    out.extend(split_component(
        labels,
        w,
        h,
        label_b,
        part_b,
        rect_b,
        cfg,
        next_label,
        depth + 1,
    ));
    out
}

fn pixels_rect(pixels: &[u32], w: usize) -> Rect {
    let (mut min_x, mut min_y) = (u32::MAX, u32::MAX);
    let (mut max_x, mut max_y) = (0u32, 0u32);
    for &idx in pixels {
        let (x, y) = ((idx as usize % w) as u32, (idx as usize / w) as u32);
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    if pixels.is_empty() {
        return Rect::new(0, 0, 0, 0);
    }
    Rect::new(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
}

/// Find two distance peaks joined by a narrow saddle, if they exist.
/// Returns page pixel indices of the peaks.
fn find_peak_pair(
    pixels: &[u32],
    rect: Rect,
    w: usize,
    h: usize,
    cfg: &DetectConfig,
) -> Option<(u32, u32)> {
    // Distance to the nearest non-member pixel, over the bounding box
    // expanded by one pixel (the page edge itself counts as boundary).
    let x0 = rect.x.saturating_sub(1);
    let y0 = rect.y.saturating_sub(1);
    let x1 = (rect.right() + 1).min(w as u32);
    let y1 = (rect.bottom() + 1).min(h as u32);
    let (bw, bh) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let mut member = vec![false; bw * bh];
    for &idx in pixels {
        let (x, y) = ((idx as usize % w) as u32, (idx as usize / w) as u32);
        member[(y - y0) as usize * bw + (x - x0) as usize] = true;
    }
    let mut dist = vec![-1i32; bw * bh];
    let mut queue: VecDeque<usize> = VecDeque::new();
    for i in 0..bw * bh {
        if !member[i] {
            dist[i] = 0;
            queue.push_back(i);
        }
    }
    // Member pixels on the page border are one step from outside.
    for &idx in pixels {
        let (x, y) = ((idx as usize % w) as u32, (idx as usize / w) as u32);
        if x == 0 || y == 0 || x + 1 == w as u32 || y + 1 == h as u32 {
            let i = (y - y0) as usize * bw + (x - x0) as usize;
            if dist[i] < 0 {
                dist[i] = 1;
                queue.push_back(i);
            }
        }
    }
    while let Some(i) = queue.pop_front() {
        let (x, y) = (i % bw, i / bw);
        let d = dist[i] + 1;
        let mut visit = |nx: usize, ny: usize, queue: &mut VecDeque<usize>| {
            let n = ny * bw + nx;
            if dist[n] < 0 {
                dist[n] = d;
                queue.push_back(n);
            }
        };
        if x > 0 {
            visit(x - 1, y, &mut queue);
        }
        if x + 1 < bw {
            visit(x + 1, y, &mut queue);
        }
        if y > 0 {
            visit(x, y - 1, &mut queue);
        }
        if y + 1 < bh {
            visit(x, y + 1, &mut queue);
        }
    }
    let dist_at = |x: u32, y: u32| -> i32 {
        if x < x0 || y < y0 || x >= x1 || y >= y1 {
            0
        } else {
            dist[(y - y0) as usize * bw + (x - x0) as usize]
        }
    };

    // Candidate peaks: deepest pixels first, suppressed near a deeper peak.
    let min_peak = ((cfg.min_dim_px / 2) as i32).max(10);
    let mut by_depth: Vec<u32> = pixels.to_vec();
    by_depth.sort_by_key(|&idx| {
        let (x, y) = ((idx as usize % w) as u32, (idx as usize / w) as u32);
        -dist_at(x, y)
    });
    let mut peaks: Vec<(u32, u32, i32)> = Vec::new(); // x, y, radius
    for idx in by_depth {
        let (x, y) = ((idx as usize % w) as u32, (idx as usize / w) as u32);
        let r = dist_at(x, y);
        if r < min_peak || peaks.len() >= 8 {
            break;
        }
        let suppressed = peaks.iter().any(|&(px, py, pr)| {
            let dx = x as f32 - px as f32;
            let dy = y as f32 - py as f32;
            (dx * dx + dy * dy).sqrt() < pr as f32 * 0.75
        });
        if !suppressed {
            peaks.push((x, y, r));
        }
    }
    if peaks.len() < 2 {
        return None;
    }

    // Best pair = narrowest saddle relative to the smaller peak. A ridge
    // inside one convex bubble has saddle ≈ peak (ratio ~1) and is
    // rejected; a neck between two bubbles is clearly narrower.
    let mut best: Option<(f32, u32, u32)> = None;
    for i in 0..peaks.len() {
        for j in (i + 1)..peaks.len() {
            let (ax, ay, ar) = peaks[i];
            let (bx, by, br) = peaks[j];
            let min_r = ar.min(br) as f32;
            if min_r < peaks[0].2 as f32 * 0.45 {
                continue;
            }
            let sep = ((ax as f32 - bx as f32).powi(2) + (ay as f32 - by as f32).powi(2)).sqrt();
            if sep < min_r * 0.85 {
                continue;
            }
            let mut valley = i32::MAX;
            for step in 0..=64 {
                let t = step as f32 / 64.0;
                let x = (ax as f32 + (bx as f32 - ax as f32) * t).round() as u32;
                let y = (ay as f32 + (by as f32 - ay as f32) * t).round() as u32;
                valley = valley.min(dist_at(x, y));
            }
            let ratio = valley as f32 / min_r;
            // The saddle must be a real neck of paper, not a crossing
            // over lettering: lobes of paper around a text block have
            // peaks too, but the line between them crosses strokes
            // (valley ~0) or squeezes through a line gap. A neck
            // between two bubbles is narrower than either bubble yet
            // still wide in absolute terms.
            if ratio <= 0.86 && ratio >= 0.35 && valley >= 6 && (valley as f32) < min_r - 2.0 {
                let a_idx = (ay as usize * w + ax as usize) as u32;
                let b_idx = (by as usize * w + bx as usize) as u32;
                if best.map(|(r, _, _)| ratio < r).unwrap_or(true) {
                    best = Some((ratio, a_idx, b_idx));
                }
            }
        }
    }
    best.map(|(_, a, b)| (a, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    fn ellipse(img: &mut RgbaImage, cx: i32, cy: i32, rx: f32, ry: f32) {
        let (w, h) = (img.width() as i32, img.height() as i32);
        for y in (cy - ry as i32 - 1)..=(cy + ry as i32 + 1) {
            for x in (cx - rx as i32 - 1)..=(cx + rx as i32 + 1) {
                if x < 0 || y < 0 || x >= w || y >= h {
                    continue;
                }
                let dx = (x - cx) as f32 / rx;
                let dy = (y - cy) as f32 / ry;
                if dx * dx + dy * dy <= 1.0 {
                    img.put_pixel(x as u32, y as u32, Rgba([252, 252, 250, 255]));
                }
            }
        }
    }

    fn page_with_bubbles() -> RgbaImage {
        let mut img = RgbaImage::from_pixel(400, 600, Rgba([90, 110, 90, 255]));
        ellipse(&mut img, 120, 100, 80.0, 50.0);
        ellipse(&mut img, 290, 360, 70.0, 60.0);
        img
    }

    #[test]
    fn finds_bubbles_in_reading_order() {
        let img = page_with_bubbles();
        let det = detect(&img, &DetectConfig::default());
        assert_eq!(det.bubbles.len(), 2, "bubbles: {:?}", det.bubbles);
        assert!(det.bubbles[0].rect.y < det.bubbles[1].rect.y);
        assert!(det.bubbles[0].rect.w > 100);
        let b = det.bubbles[0];
        let idx = (b.rect.y + b.rect.h / 2) as usize * det.width as usize
            + (b.rect.x + b.rect.w / 2) as usize;
        assert_ne!(det.labels[idx], 0);
    }

    #[test]
    fn ignores_page_background_and_art() {
        let mut img = RgbaImage::from_pixel(400, 600, Rgba([250, 250, 250, 255]));
        for y in 100..500 {
            for x in 100..300 {
                img.put_pixel(x, y, Rgba([30, 40, 60, 255]));
            }
        }
        let det = detect(&img, &DetectConfig::default());
        assert!(det.bubbles.is_empty());
    }

    #[test]
    fn bubble_clipped_by_page_edge_is_kept() {
        // Half a bubble hanging off the left edge, and one in the corner:
        // both carry dialogue and used to be rejected as "margin".
        let mut img = RgbaImage::from_pixel(400, 600, Rgba([70, 60, 90, 255]));
        ellipse(&mut img, 0, 150, 90.0, 70.0);
        ellipse(&mut img, 400, 600, 80.0, 80.0);
        let det = detect(&img, &DetectConfig::default());
        assert_eq!(det.bubbles.len(), 2, "bubbles: {:?}", det.bubbles);
    }

    #[test]
    fn overlapping_bubbles_are_split() {
        // Two circles overlapping like the stacked thought bubbles in
        // reader screenshots: one paper component, two bubbles.
        let mut img = RgbaImage::from_pixel(500, 500, Rgba([60, 70, 100, 255]));
        ellipse(&mut img, 180, 200, 110.0, 110.0);
        ellipse(&mut img, 320, 280, 100.0, 100.0);
        let det = detect(&img, &DetectConfig::default());
        assert_eq!(det.bubbles.len(), 2, "bubbles: {:?}", det.bubbles);
        assert_ne!(det.bubbles[0].label, det.bubbles[1].label);
        // Each centre belongs to a different label.
        let l0 = det.labels[200 * 500 + 180];
        let l1 = det.labels[280 * 500 + 320];
        assert_ne!(l0, 0);
        assert_ne!(l1, 0);
        assert_ne!(l0, l1);
    }

    #[test]
    fn single_wide_bubble_is_not_split() {
        let mut img = RgbaImage::from_pixel(600, 400, Rgba([60, 70, 100, 255]));
        ellipse(&mut img, 300, 200, 220.0, 90.0);
        let det = detect(&img, &DetectConfig::default());
        assert_eq!(det.bubbles.len(), 1, "bubbles: {:?}", det.bubbles);
    }

    fn coloured_ellipse(
        img: &mut RgbaImage,
        cx: i32,
        cy: i32,
        rx: f32,
        ry: f32,
        colour: impl Fn(f32) -> [u8; 4],
    ) {
        let (w, h) = (img.width() as i32, img.height() as i32);
        for y in (cy - ry as i32 - 1)..=(cy + ry as i32 + 1) {
            for x in (cx - rx as i32 - 1)..=(cx + rx as i32 + 1) {
                if x < 0 || y < 0 || x >= w || y >= h {
                    continue;
                }
                let dx = (x - cx) as f32 / rx;
                let dy = (y - cy) as f32 / ry;
                if dx * dx + dy * dy <= 1.0 {
                    let t = ((y - (cy - ry as i32)) as f32 / (2.0 * ry)).clamp(0.0, 1.0);
                    img.put_pixel(x as u32, y as u32, Rgba(colour(t)));
                }
            }
        }
    }

    fn lettering(img: &mut RgbaImage, x0: u32, y0: u32, colour: [u8; 4]) {
        for row in 0..3 {
            for y in y0 + row * 18..y0 + row * 18 + 9 {
                for x in x0..x0 + 90 {
                    img.put_pixel(x, y, Rgba(colour));
                }
            }
        }
    }

    #[test]
    fn pastel_and_dark_bubbles_are_detected() {
        // Pastel pink bubble with dark lettering, dark navy bubble with
        // light lettering: neither is bright neutral paper.
        let mut img = RgbaImage::from_pixel(500, 700, Rgba([60, 70, 60, 255]));
        coloured_ellipse(&mut img, 160, 140, 120.0, 80.0, |_| [248, 205, 220, 255]);
        lettering(&mut img, 115, 110, [30, 20, 30, 255]);
        coloured_ellipse(&mut img, 330, 420, 120.0, 85.0, |_| [35, 40, 90, 255]);
        lettering(&mut img, 285, 390, [245, 245, 240, 255]);
        let det = detect(&img, &DetectConfig::default());
        assert_eq!(det.bubbles.len(), 2, "bubbles: {:?}", det.bubbles);
        // And the pass can be switched off.
        let mut cfg = DetectConfig::default();
        cfg.colored = false;
        assert!(detect(&img, &cfg).bubbles.is_empty());
    }

    #[test]
    fn gradient_bubble_is_detected() {
        // White-to-lilac gradient: the lower half is too tinted/dark for
        // the paper mask, but the interior is locally smooth throughout.
        let mut img = RgbaImage::from_pixel(460, 420, Rgba([50, 60, 80, 255]));
        coloured_ellipse(&mut img, 230, 210, 160.0, 120.0, |t| {
            [
                (252.0 - 70.0 * t) as u8,
                (250.0 - 80.0 * t) as u8,
                252,
                255,
            ]
        });
        lettering(&mut img, 185, 180, [25, 25, 40, 255]);
        let det = detect(&img, &DetectConfig::default());
        assert_eq!(det.bubbles.len(), 1, "bubbles: {:?}", det.bubbles);
        assert!(det.bubbles[0].rect.h > 180, "whole gradient claimed: {:?}", det.bubbles[0].rect);
    }

    #[test]
    fn flat_artwork_without_lettering_is_not_a_bubble() {
        // A big smooth sky/clothing region with no enclosed lettering
        // must not become a phantom coloured bubble.
        let mut img = RgbaImage::from_pixel(500, 500, Rgba([40, 40, 40, 255]));
        coloured_ellipse(&mut img, 250, 250, 180.0, 150.0, |_| [150, 190, 235, 255]);
        let det = detect(&img, &DetectConfig::default());
        assert!(det.bubbles.is_empty(), "bubbles: {:?}", det.bubbles);
    }

    #[test]
    fn narration_box_touching_bubble_splits_or_stays_one_clean_region() {
        // Rectangular narration box overlapping a round bubble.
        let mut img = RgbaImage::from_pixel(500, 500, Rgba([50, 50, 70, 255]));
        for y in 60..180 {
            for x in 60..300 {
                img.put_pixel(x, y, Rgba([252, 252, 250, 255]));
            }
        }
        ellipse(&mut img, 330, 260, 100.0, 100.0);
        let det = detect(&img, &DetectConfig::default());
        assert!(!det.bubbles.is_empty(), "region must not be dropped");
        assert!(det.bubbles.len() <= 2, "bubbles: {:?}", det.bubbles);
    }
}
