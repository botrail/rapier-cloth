//! NeDO self-contact for vertex–triangle and edge–edge pairs.
mod dat;
mod geometry;
use crate::{ClothModel, Error, contact::friction_work};
pub use dat::DatReport;
use geometry::{Bounds, segments, triangle};
use glam::Vec3;

/// Self-contact parameters for a single triangle cloth, in metres and seconds.
#[derive(Clone, Copy, Debug)]
pub struct SelfContactSettings {
    /// Distance at which the cubic contact potential becomes active (m).
    pub activation_radius: f32,
    /// Normal stiffness in N/m.
    pub stiffness: f32,
    /// Coulomb coefficient between cloth layers.
    pub friction: f32,
    /// Tangential smoothing speed (m/s).
    pub friction_eps: f32,
    /// Radius of the candidate-pair search at each collision snapshot (m).
    pub query_radius: f32,
    /// DAT relaxation in (0, 1). None runs the penalty alone with one inertial snapshot.
    pub dat_gamma: Option<f32>,
}

impl Default for SelfContactSettings {
    fn default() -> Self {
        Self {
            activation_radius: 0.002,
            stiffness: 1000.0,
            friction: 0.6,
            friction_eps: 0.01,
            query_radius: 0.02,
            dat_gamma: Some(0.85),
        }
    }
}
impl SelfContactSettings {
    pub(crate) fn validate(self, dt: f32) -> Result<(), Error> {
        let eps = self.friction_eps * dt;
        if !self.activation_radius.is_finite()
            || self.activation_radius <= 0.0
            || !self.query_radius.is_finite()
            || self.query_radius < self.activation_radius
            || !self.stiffness.is_finite()
            || self.stiffness < 0.0
            || !self.friction.is_finite()
            || self.friction < 0.0
            || !eps.is_finite()
            || eps <= 0.0
            || self
                .dat_gamma
                .is_some_and(|g| !(0.0 < g && g < 1.0) || g * self.query_radius * 0.5 == 0.0)
        {
            return Err(Error("invalid cloth self-contact settings".into()));
        }
        Ok(())
    }
}

/// Contact potential and friction work at the accepted physical state.
#[derive(Default, Clone, Copy, Debug)]
pub struct SelfContactReport {
    /// Vertex–triangle pairs inside the activation band at the accepted positions.
    pub active_vt: usize,
    /// Edge–edge pairs inside the activation band at the accepted positions.
    pub active_ee: usize,
    /// Sum of cubic normal penalty potentials (J).
    pub normal_energy: f32,
    /// Sum of smoothed friction work over this physical step (J).
    pub friction_work: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Pair {
    Vt([usize; 4]),
    Ee([usize; 4]),
}
impl Pair {
    fn ids(self) -> [usize; 4] {
        match self {
            Self::Vt(ids) | Self::Ee(ids) => ids,
        }
    }
    fn split(self) -> usize {
        match self {
            Self::Vt(_) => 1,
            Self::Ee(_) => 2,
        }
    }
    fn closest(self, x: [Vec3; 4], edge_eps: f32) -> (Vec3, [f32; 4]) {
        match self {
            Self::Vt(_) => {
                let [p, a, b, c] = x;
                let (q, [u, v, w]) = triangle(p, [a, b, c]);
                (p - q, [1.0, -u, -v, -w])
            }
            Self::Ee(_) => segments(x, edge_eps),
        }
    }
}

// Warp's regularization threshold for squared edge lengths in the force law.
const EDGE_EPS: f32 = 1e-5;

#[derive(Clone, Copy)]
enum Primitive {
    Vertex(usize),
    Face([usize; 3]),
    Edge([usize; 2]),
}
impl Primitive {
    fn pair(self, other: Self) -> Option<Pair> {
        match (self, other) {
            (Self::Vertex(v), Self::Face([a, b, c])) | (Self::Face([a, b, c]), Self::Vertex(v)) => {
                Some(Pair::Vt([v, a, b, c]))
            }
            (Self::Edge(a), Self::Edge(b)) => {
                let ([i, j], [k, l]) = if a < b { (a, b) } else { (b, a) };
                Some(Pair::Ee([i, j, k, l]))
            }
            _ => None,
        }
    }
}

pub(crate) struct Snapshot {
    reference: Vec<[f32; 3]>,
    pairs: Vec<Pair>,
    settings: SelfContactSettings,
}
impl Snapshot {
    pub(crate) fn detect(
        model: &ClothModel,
        x: &[[f32; 3]],
        settings: SelfContactSettings,
    ) -> Result<Self, Error> {
        if !x.iter().flatten().all(|p| p.is_finite()) {
            return Err(Error("non-finite self-contact positions".into()));
        }
        // Sweep the longest coordinate axis. Only overlapping intervals reach
        // the remaining AABB, two-ring topology and closest-feature tests.
        let points: Vec<_> = x.iter().copied().map(Vec3::from_array).collect();
        let world = Bounds::of(&points);
        let axis = (world.hi - world.lo).max_position();
        let mut entries = Vec::new();
        for (v, &p) in points.iter().enumerate() {
            entries.push((Primitive::Vertex(v), Bounds { lo: p, hi: p }));
        }
        for face in model.faces() {
            entries.push((Primitive::Face(face), Bounds::of(&face.map(|v| points[v]))));
        }
        for &edge in &model.edges {
            entries.push((Primitive::Edge(edge), Bounds::of(&edge.map(|v| points[v]))));
        }
        entries.sort_by(|a, b| a.1.lo[axis].total_cmp(&b.1.lo[axis]));
        let radius = settings.query_radius;
        let mut pairs = Vec::new();
        for (i, &(prim, bounds)) in entries.iter().enumerate() {
            for &(other, ob) in &entries[i + 1..] {
                if ob.lo[axis] - bounds.hi[axis] > radius {
                    break;
                }
                let Some(pair) = prim.pair(other) else {
                    continue;
                };
                if !bounds.overlaps(ob, radius) {
                    continue;
                }
                let ids = pair.ids();
                let (a, b) = ids.split_at(pair.split());
                if a.iter()
                    .any(|&i| b.iter().any(|&j| model.graph.neighbors(i).contains(&j)))
                {
                    continue;
                }
                let pts = ids.map(|v| points[v]);
                // DAT uses geometric edges even below the force law's length threshold.
                let eps = if settings.dat_gamma.is_some() {
                    1e-18
                } else {
                    EDGE_EPS
                };
                let distance = pair.closest(pts, eps).0.length();
                if !distance.is_finite() {
                    return Err(Error("non-finite self-contact query distance".into()));
                }
                if distance < radius {
                    pairs.push(pair);
                }
            }
        }
        pairs.sort_unstable();
        Ok(Self {
            reference: x.to_vec(),
            pairs,
            settings,
        })
    }

    pub(crate) fn accumulate(
        &self,
        x: &[[f32; 3]],
        previous: &[[f32; 3]],
        dt: f32,
        gradient: &mut [[f32; 3]],
    ) -> Result<SelfContactReport, Error> {
        let mut report = SelfContactReport::default();
        let law = self.settings;
        if law.stiffness == 0.0 {
            return Ok(report);
        }
        for &pair in &self.pairs {
            let ids = pair.ids();
            let (delta, weights) = pair.closest(ids.map(|i| Vec3::from_array(x[i])), EDGE_EPS);
            let distance = delta.length();
            if !distance.is_finite() {
                return Err(Error("non-finite self-contact distance".into()));
            }
            let compression = law.activation_radius - distance;
            if compression <= 0.0 {
                continue;
            }
            match pair {
                Pair::Vt(_) => report.active_vt += 1,
                Pair::Ee(_) => report.active_ee += 1,
            };
            let load = law.stiffness * (compression / law.activation_radius) * compression;
            report.normal_energy += load * compression / 3.0;
            if distance == 0.0 {
                continue;
            }
            let normal = delta / distance;
            let slip = ids
                .into_iter()
                .zip(weights)
                .map(|(i, w)| w * (Vec3::from_array(x[i]) - Vec3::from_array(previous[i])))
                .sum();
            let (work, friction) =
                friction_work(slip, normal, law.friction * load, law.friction_eps * dt)?;
            report.friction_work += work;
            let force = friction - load * normal;
            for (i, w) in ids.into_iter().zip(weights) {
                let g = Vec3::from_array(gradient[i]) + w * force;
                if !g.is_finite() {
                    return Err(Error("non-finite self-contact gradient".into()));
                }
                gradient[i] = g.to_array();
            }
        }
        if !report.normal_energy.is_finite() || !report.friction_work.is_finite() {
            return Err(Error("non-finite self-contact energy".into()));
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests;
