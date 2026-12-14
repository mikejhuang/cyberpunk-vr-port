//! FOVEATED DLSS 5 NEURAL RENDERING (neural_render.rs): the model runs on a region of each eye instead of the whole
//! eye, and the rest keeps the game's own DLSS picture. The technique -- a smaller model input around the gaze, a
//! soft edge, and history kept valid by moving the motion vectors with the region -- follows what
//! CheekyFoveatedDLSS offers for flat DLSS-NR (ClarkCheekyKent/CheekyFoveatedDLSS); this is written for the port's
//! own region and gaze code.
//!
//! THE REGION is foveated::center_region on the eye's render and output sizes, so it lands on whole output pixels like
//! foveated DLSS's centre does. It has its own width and height, and shares the centre offsets and region tracking.
//!
//! HISTORY. The model accumulates in the region's own pixels. When the region moves by (dx, dy), a point now at p was
//! at p + mv in the eye, so in the region's pixels it was at (p - new) + mv + (new - old): the move is added to the
//! motion vectors. A jump too large to follow resets the history instead (foveated::compute_crop_step).
//!
//! Like the model's other knobs, none of this is saved: it starts off at every launch.
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use crate::foveated::{self, Region};

static ENABLED: AtomicBool = AtomicBool::new(false);
/// f32 bits: the region's width and height in percent of the eye, and the soft edge in percent of its smaller side.
static WIDTH: AtomicU32 = AtomicU32::new(56.0f32.to_bits());
static HEIGHT: AtomicU32 = AtomicU32::new(56.0f32.to_bits());
static EDGE: AtomicU32 = AtomicU32::new(8.0f32.to_bits());

/// Where an eye is in the resources its evaluate hands NGX.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct EyeArea {
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
}
/// The eye's output, depth and motion areas (in pixels of each resource) and the motion scale its DLSS was given.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct EyeAreas {
    pub color: EyeArea,
    pub output: EyeArea,
    pub depth: EyeArea,
    pub motion: EyeArea,
    pub motion_scale: [f32; 2],
}

pub const MIN_SIZE: f32 = 20.0;
pub const MAX_EDGE: f32 = 25.0;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Settings {
    pub enabled: bool,
    pub width_percent: f32,
    pub height_percent: f32,
    pub edge_percent: f32,
}

pub fn settings() -> Settings {
    Settings {
        enabled: ENABLED.load(Relaxed),
        width_percent: f32::from_bits(WIDTH.load(Relaxed)),
        height_percent: f32::from_bits(HEIGHT.load(Relaxed)),
        edge_percent: f32::from_bits(EDGE.load(Relaxed)),
    }
}

pub fn set_settings(s: Settings) {
    let size = |v: f32| if v.is_finite() { v.clamp(MIN_SIZE, 100.0) } else { 56.0 };
    let edge = if s.edge_percent.is_finite() { s.edge_percent.clamp(0.0, MAX_EDGE) } else { 8.0 };
    ENABLED.store(s.enabled, Relaxed);
    WIDTH.store(size(s.width_percent).to_bits(), Relaxed);
    HEIGHT.store(size(s.height_percent).to_bits(), Relaxed);
    EDGE.store(edge.to_bits(), Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

/// Where one eye's foveated pass reads and writes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Plan {
    /// The region within the eye: output pixels, and its source in render pixels.
    pub region: Region,
    /// The eye's render size.
    pub render: [u32; 2],
    /// The region in the DLSS output, depth and motion resources.
    pub output: EyeArea,
    pub depth: EyeArea,
    pub motion: EyeArea,
}

/// The pass for a region of `areas` (one eye) around `axis` (fractions of the eye image), moved by `offset` percent.
/// None when the areas are empty.
pub fn plan(areas: &EyeAreas, s: Settings, axis: [f32; 2], offset: [f32; 2]) -> Option<Plan> {
    let (render, out, motion) = (areas.depth, areas.output, areas.motion);
    if render.width == 0 || render.height == 0 || out.width == 0 || out.height == 0 || motion.width == 0 || motion.height == 0 {
        return None;
    }
    let wanted = foveated::Settings {
        width_percent: s.width_percent,
        height_percent: s.height_percent,
        offset_x_percent: offset[0],
        offset_y_percent: offset[1],
        ..Default::default()
    };
    let region = foveated::center_region(wanted, render.width, render.height, out.width, out.height, axis);
    // motion may be at another resolution than depth: the same part of it
    let part = |origin: u32, len: u32, from: u32, full: u32| -> (u32, u32) {
        let scale = f64::from(full) / f64::from(from);
        let start = ((f64::from(origin) * scale).round() as u32).min(full - 1);
        let size = ((f64::from(len) * scale).round() as u32).clamp(1, full - start);
        (start, size)
    };
    let (mx, mw) = part(region.source_x, region.input_w, render.width, motion.width);
    let (my, mh) = part(region.source_y, region.input_h, render.height, motion.height);
    Some(Plan {
        region,
        render: [render.width, render.height],
        output: EyeArea { left: out.left + region.x, top: out.top + region.y, width: region.width, height: region.height },
        depth: EyeArea { left: render.left + region.source_x, top: render.top + region.source_y, width: region.input_w, height: region.input_h },
        motion: EyeArea { left: motion.left + mx, top: motion.top + my, width: mw, height: mh },
    })
}

/// The region a context last evaluated, and the eye's render size then.
pub type History = Option<(Region, [u32; 2])>;

/// What the history needs for this frame: a reset, or the amount to add to the stored motion vectors.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Step {
    Keep,
    Shift([f32; 2]),
    Reset,
}

/// `motion_scale` turns a stored motion vector into a fraction of the eye image (the engine's mvecScale).
pub fn step(previous: History, region: Region, render: [u32; 2], motion_scale: [f32; 2]) -> Step {
    let Some((old, old_render)) = previous else { return Step::Reset };
    if old_render != render || old.input_w != region.input_w || old.input_h != region.input_h {
        return Step::Reset;
    }
    let (moved, center_reset, _, pixels) = foveated::compute_crop_step(false, old, region);
    if center_reset {
        return Step::Reset;
    }
    if !moved || pixels == [0.0, 0.0] {
        return Step::Keep;
    }
    let stored = |axis: usize| {
        if pixels[axis] == 0.0 {
            0.0
        } else {
            pixels[axis] / (motion_scale[axis] * render[axis] as f32)
        }
    };
    let shift = [stored(0), stored(1)];
    if shift.iter().all(|v| v.is_finite()) {
        Step::Shift(shift)
    } else {
        Step::Reset
    }
}

/// The region's sides that lie inside the eye image, so take the soft edge (bit 0 left, 1 top, 2 right, 3 bottom).
pub fn soft_sides(region: Region, eye_w: u32, eye_h: u32) -> u32 {
    u32::from(region.x > 0)
        | u32::from(region.y > 0) << 1
        | u32::from(region.x + region.width < eye_w) << 2
        | u32::from(region.y + region.height < eye_h) << 3
}

/// The soft edge's width in output pixels.
pub fn edge_pixels(region: Region, edge_percent: f32) -> f32 {
    region.width.min(region.height) as f32 * edge_percent / 100.0
}

/// The video memory, in MB, one context of this size is taken to cost: the NR feature and its textures. A fit from
/// above to what a 32 GB RTX 5090 showed, from 400-540 MB at 2284x954 to 1.6-2.4 GB at 4080x4768.
pub fn context_mb(w: u32, h: u32) -> f64 {
    400.0 + f64::from(w) * f64::from(h) * 100.0 / 1_048_576.0
}

/// Whether `contexts` new contexts of this size fit in what is left of the process's video memory budget (MB). Past the
/// budget the driver pages, and a card that runs far past it has crashed the game.
pub fn fits(used_mb: f64, budget_mb: f64, w: u32, h: u32, contexts: u32) -> bool {
    used_mb + context_mb(w, h) * f64::from(contexts) <= budget_mb
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(left: u32, top: u32, width: u32, height: u32) -> EyeArea {
        EyeArea { left, top, width, height }
    }
    /// The right eye of a side-by-side output, DLSS Performance.
    fn right_eye() -> EyeAreas {
        EyeAreas {
            color: area(0, 0, 2040, 2384),
            output: area(4080, 0, 4080, 4768),
            depth: area(2040, 0, 2040, 2384),
            motion: area(2040, 0, 2040, 2384),
            motion_scale: [1.0, 1.0],
        }
    }
    fn settings(width: f32, height: f32) -> Settings {
        Settings { enabled: true, width_percent: width, height_percent: height, edge_percent: 8.0 }
    }

    #[test]
    fn the_region_is_a_part_of_the_eye_in_every_resource() {
        let p = plan(&right_eye(), settings(50.0, 50.0), [0.5, 0.5], [0.0, 0.0]).unwrap();
        let r = p.region;
        assert!(r.width.abs_diff(2040) <= 16 && r.height.abs_diff(2384) <= 16);
        assert_eq!(p.output, area(4080 + r.x, r.y, r.width, r.height));
        assert_eq!(p.depth, area(2040 + r.source_x, r.source_y, r.input_w, r.input_h));
        assert_eq!(p.motion, p.depth);
        assert_eq!(p.render, [2040, 2384]);
    }

    #[test]
    fn motion_at_output_resolution_takes_the_same_part() {
        let mut areas = right_eye();
        areas.motion = area(4080, 0, 4080, 4768);
        let p = plan(&areas, settings(50.0, 50.0), [0.5, 0.5], [0.0, 0.0]).unwrap();
        let r = p.region;
        assert_eq!(p.motion, area(4080 + 2 * r.source_x, 2 * r.source_y, 2 * r.input_w, 2 * r.input_h));
    }

    #[test]
    fn the_region_keeps_its_size_wherever_the_gaze_is() {
        let size = |axis| {
            let p = plan(&right_eye(), settings(40.0, 30.0), axis, [0.0, 0.0]).unwrap();
            (p.region.width, p.region.height, p.region.input_w, p.region.input_h)
        };
        assert_eq!(size([0.5, 0.5]), size([0.0, 1.0]));
        assert_eq!(size([0.5, 0.5]), size([0.613, 0.287]));
    }

    #[test]
    fn a_move_shifts_the_motion_by_the_move_in_stored_units() {
        let at = |axis| plan(&right_eye(), settings(50.0, 50.0), axis, [0.0, 0.0]).unwrap().region;
        let (old, new) = (at([0.5, 0.5]), at([0.55, 0.47]));
        let render = [2040, 2384];
        let dx = new.source_x as f32 - old.source_x as f32;
        let dy = new.source_y as f32 - old.source_y as f32;
        assert!(dx > 0.0 && dy < 0.0);
        // stored vectors already in render pixels: scale = 1 / size
        let in_pixels = [1.0 / 2040.0, 1.0 / 2384.0];
        match step(Some((old, render)), new, render, in_pixels) {
            Step::Shift([x, y]) => assert!((x - dx).abs() < 1e-3 && (y - dy).abs() < 1e-3),
            other => panic!("{other:?}"),
        }
        // normalised vectors, one axis flipped
        match step(Some((old, render)), new, render, [1.0, -1.0]) {
            Step::Shift([x, y]) => assert!((x - dx / 2040.0).abs() < 1e-7 && (y + dy / 2384.0).abs() < 1e-7),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_history_resets_when_it_cannot_follow() {
        let at = |w, axis| plan(&right_eye(), settings(w, 50.0), axis, [0.0, 0.0]).unwrap().region;
        let render = [2040, 2384];
        let here = at(30.0, [0.5, 0.5]);
        assert_eq!(step(None, here, render, [1.0, 1.0]), Step::Reset);
        assert_eq!(step(Some((here, render)), here, render, [1.0, 1.0]), Step::Keep);
        // a saccade across the image, a new size, a new render resolution, an unknown motion scale
        assert_eq!(step(Some((here, render)), at(30.0, [0.9, 0.5]), render, [1.0, 1.0]), Step::Reset);
        assert_eq!(step(Some((here, render)), at(40.0, [0.5, 0.5]), render, [1.0, 1.0]), Step::Reset);
        assert_eq!(step(Some((here, [1020, 1192])), here, render, [1.0, 1.0]), Step::Reset);
        assert_eq!(step(Some((here, render)), at(30.0, [0.52, 0.5]), render, [0.0, 0.0]), Step::Reset);
    }

    #[test]
    fn a_size_that_does_not_fit_the_budget_is_refused() {
        // the two logged crashes: both eyes at full size
        assert!(!fits(27929.0, 30014.0, 4080, 4768, 2));
        assert!(!fits(28115.0, 30083.0, 4080, 4768, 2));
        // the first start of a session, both eyes at 56 %
        assert!(fits(26554.0, 29019.0, 2284, 2670, 2));
    }

    #[test]
    fn only_sides_inside_the_image_are_soft() {
        let mut r = Region { x: 0, y: 10, width: 100, height: 90, ..Default::default() };
        assert_eq!(soft_sides(r, 200, 100), 0b0110);
        r.x = 100;
        assert_eq!(soft_sides(r, 200, 100), 0b0011);
        assert_eq!(edge_pixels(r, 10.0), 9.0);
    }
}
