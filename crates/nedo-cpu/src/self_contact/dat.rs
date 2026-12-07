// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Rust adaptation of NeDO's Newton-derived division planes and DAT projection.
use super::{Bounds, Pair, Snapshot};
use crate::{ClothModel, Error};
use glam::Vec3;

fn separation_eps(scale: f32) -> f32 {
    1e-6_f32.max(4.0 * f32::EPSILON * scale)
}

fn motion_bounds(positions: &[Vec3], motion: &[Vec3]) -> Bounds {
    let b = Bounds::of(positions);
    let scale = b.lo.abs().max(b.hi.abs()).max_element().max(1.0);
    let travel = motion.iter().map(|d| d.length()).fold(0.0, f32::max);
    let pad = (travel + 24.0 * separation_eps(scale) + 0.01 * (b.hi - b.lo).max_element()) / 0.94
        + 1e-5 * scale;
    Bounds {
        lo: b.lo - pad,
        hi: b.hi + pad,
    }
}

#[derive(Clone, Copy)]
struct Separator {
    normal: Vec3,
    support: Vec3,
    gap: f32,
}

fn certify(axis: Vec3, positive: &[Vec3], negative: &[Vec3]) -> Option<Separator> {
    let length = axis.length();
    if length <= 1e-9 || !length.is_finite() {
        return None;
    }
    let origin = negative[0];
    for n in [axis / length, -axis / length] {
        let low = positive
            .iter()
            .map(|&p| n.dot(p - origin))
            .fold(f32::INFINITY, f32::min);
        let mut high = 0.0;
        let mut support = origin;
        for &p in &negative[1..] {
            let s = n.dot(p - origin);
            if s > high {
                high = s;
                support = p;
            }
        }
        if low > high {
            return Some(Separator {
                normal: n,
                support,
                gap: low - high,
            });
        }
    }
    None
}

fn feature_cross(u: Vec3, v: Vec3) -> Vec3 {
    let (uu, vv) = (u.length_squared(), v.length_squared());
    let c = u.cross(v);
    if uu <= 1e-18 || vv <= 1e-18 || c.length_squared() <= 1e-8 * uu * vv {
        Vec3::ZERO
    } else {
        c.normalize()
    }
}

fn closest_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let (near, far) = if p.distance_squared(a) <= p.distance_squared(b) {
        (a, b)
    } else {
        (b, a)
    };
    let d = far - near;
    if d.length_squared() <= 1e-18 {
        near
    } else {
        near + d * ((p - near).dot(d) / d.length_squared()).clamp(0.0, 1.0)
    }
}

fn reject_along(v: Vec3, axis: Vec3) -> Vec3 {
    if axis.length_squared() <= 1e-18 {
        Vec3::ZERO
    } else {
        v - (v.dot(axis) / axis.length_squared()) * axis
    }
}

fn separator(pair: Pair, x: [Vec3; 4], eps: f32) -> Option<Separator> {
    let (pos, neg) = x.split_at(pair.split());
    let (axis, _) = pair.closest(x, 1e-18);
    let mut best = certify(axis, pos, neg);
    if best.is_some_and(|s| s.gap >= 2.0 * eps) {
        return best;
    }
    // Nearly coincident features need additional separating-axis candidates.
    let mut consider = |axis| {
        if let Some(s) = certify(axis, pos, neg)
            && best.is_none_or(|old| s.gap > old.gap)
        {
            best = Some(s);
        }
    };
    match pair {
        Pair::Vt(_) => {
            let [_, a, b, c] = x;
            let n = feature_cross(b - a, c - a);
            for axis in [n, n.cross(b - a), n.cross(c - a), n.cross(c - b)] {
                consider(axis);
            }
        }
        Pair::Ee(_) => {
            let [a, b, c, d] = x;
            for axis in [
                feature_cross(d - c, b - a),
                a - closest_on_segment(a, c, d),
                b - closest_on_segment(b, c, d),
                closest_on_segment(c, a, b) - c,
                closest_on_segment(d, a, b) - d,
                reject_along(axis, b - a),
                reject_along(axis, d - c),
            ] {
                consider(axis);
            }
        }
    }
    best
}

fn plane_fraction(start: f32, motion: f32, gamma: f32) -> f32 {
    let end = start + motion;
    if start < 0.0 {
        if end >= start { 1.0 } else { 0.0 }
    } else if end >= 0.0 {
        1.0
    } else {
        (gamma * (start / (start - end))).clamp(0.0, 1.0)
    }
}

fn clip_pair(pair: Pair, x: [Vec3; 4], d: [Vec3; 4], gamma: f32, fractions: &mut [f32]) {
    let split = pair.split();
    if !motion_bounds(&x[..split], &d[..split])
        .overlaps(motion_bounds(&x[split..], &d[split..]), 0.0)
    {
        return;
    }
    let eps = separation_eps(x.iter().map(|p| p.abs().max_element()).fold(1.0, f32::max));
    let Some(s) = separator(pair, x, eps) else {
        return;
    };
    let mut ratio = 0.5;
    if s.gap >= 2.0 * eps {
        let a = d[..split]
            .iter()
            .map(|v| -s.normal.dot(*v))
            .fold(0.0, f32::max);
        let b = d[split..]
            .iter()
            .map(|v| s.normal.dot(*v))
            .fold(0.0, f32::max);
        let lower = (eps / s.gap).max(0.05);
        if a + b > 0.0 {
            ratio = (b / (a + b)).clamp(lower, 1.0 - lower);
        }
    }
    let plane = s.support + (ratio * s.gap) * s.normal;
    for (k, i) in pair.ids().into_iter().enumerate() {
        let n = if k < split { s.normal } else { -s.normal };
        let t = plane_fraction(n.dot(x[k] - plane) - eps, n.dot(d[k]), gamma);
        fractions[i] = fractions[i].min(t);
    }
}

fn budget_fraction(offset: Vec3, direction: Vec3, radius: f32) -> f32 {
    let a = direction.length_squared();
    if a == 0.0 || (offset + direction).length() <= radius {
        return 1.0;
    }
    let b = 2.0 * offset.dot(direction);
    let c = offset.length_squared() - radius * radius;
    let disc = (b * b - 4.0 * a * c).max(0.0).sqrt();
    let t = if b >= 0.0 {
        -2.0 * c / (b + disc).max(1e-30)
    } else {
        (-b + disc) / (2.0 * a).max(1e-30)
    };
    t.clamp(0.0, 1.0)
}

/// DAT activity over the predictor and all optimizer iterations of a step.
#[derive(Clone, Copy, Default, Debug)]
pub struct DatReport {
    /// Number of vertex displacements shortened by a separator or motion budget.
    pub truncated_vertex_updates: usize,
    /// Additional pair searches triggered by reaching the snapshot motion budget.
    pub snapshot_refreshes: usize,
}

impl Snapshot {
    pub(crate) fn apply_dat(
        &mut self,
        model: &ClothModel,
        current: &[[f32; 3]],
        proposed: &mut [[f32; 3]],
        report: &mut DatReport,
    ) -> Result<(), Error> {
        if let Some(gamma) = self.settings.dat_gamma {
            let (count, refresh) = self.project(current, proposed, gamma)?;
            report.truncated_vertex_updates += count;
            if refresh {
                *self = Self::detect(model, proposed, self.settings)?;
                report.snapshot_refreshes += 1;
            }
        }
        Ok(())
    }

    /// Project a predictor or optimizer proposal relative to the current iterate.
    /// Return the number of clipped vertex updates and whether to rebuild pairs.
    pub(super) fn project(
        &self,
        current: &[[f32; 3]],
        proposed: &mut [[f32; 3]],
        gamma: f32,
    ) -> Result<(usize, bool), Error> {
        let motion: Vec<_> = proposed
            .iter()
            .zip(current)
            .map(|(&p, &c)| Vec3::from_array(p) - Vec3::from_array(c))
            .collect();
        if !motion.iter().all(|d| d.length_squared().is_finite()) {
            return Err(Error("non-finite DAT motion".into()));
        }
        let mut fractions = vec![1.0; current.len()];
        for &pair in &self.pairs {
            let ids = pair.ids();
            let d = ids.map(|i| motion[i]);
            if d.iter().any(|v| *v != Vec3::ZERO) {
                clip_pair(
                    pair,
                    ids.map(|i| Vec3::from_array(current[i])),
                    d,
                    gamma,
                    &mut fractions,
                );
            }
        }
        let radius = gamma * self.settings.query_radius * 0.5;
        let mut clipped = 0;
        let mut refresh = false;
        for (i, p) in proposed.iter_mut().enumerate() {
            let origin = Vec3::from_array(current[i]);
            let reference = Vec3::from_array(self.reference[i]);
            let direction = motion[i] * fractions[i];
            let budget = budget_fraction(origin - reference, direction, radius);
            let pos = origin + direction * budget;
            if !pos.is_finite() {
                return Err(Error("non-finite DAT result".into()));
            }
            clipped += usize::from(fractions[i] < 1.0 || budget < 1.0);
            refresh |= budget < 1.0 || pos.distance(reference) >= radius * (1.0 - 1e-6);
            *p = pos.to_array();
        }
        Ok((clipped, refresh))
    }
}
