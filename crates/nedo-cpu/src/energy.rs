//! Rest geometry and the contact-free incremental potential from NeDO.
use crate::contact::FixedContacts;
use crate::{BodyContactReport, Error, MeshGraph};
use glam::{Mat2, Vec2, Vec3};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub struct ClothMaterial {
    /// Areal mass density in kg/m².
    pub density: f32,
    /// Membrane shear coefficient in N/m (thickness included).
    pub tri_ke: f32,
    /// Additional area-change stiffness in N/m.
    pub tri_ka: f32,
    /// Hinge stiffness, multiplied by rest edge length.
    pub edge_ke: f32,
}

impl Default for ClothMaterial {
    fn default() -> Self {
        Self {
            density: 0.2,
            tri_ke: 10.0,
            tri_ka: 20.0,
            edge_ke: 0.001,
        }
    }
}

/// Energies in joules. Stretching includes the change of triangle area.
#[derive(Debug, Default, Clone, Copy)]
pub struct EnergyTerms {
    pub inertia: f32,
    pub gravity: f32,
    pub stretching: f32,
    pub bending: f32,
}

struct Triangle {
    indices: [usize; 3],
    area: f32,
    inverse: Mat2,
}

struct Hinge {
    // Opposite vertices followed by the sorted shared edge, as in ModelBuilder.
    indices: [usize; 4],
    weight: f32,
}

/// Precomputed mass, rest geometry and network graph for a triangle surface.
pub struct ClothModel {
    pub(crate) graph: MeshGraph,
    pub(crate) edges: Vec<[usize; 2]>,
    masses: Vec<f32>,
    triangles: Vec<Triangle>,
    hinges: Vec<Hinge>,
    shear: f32,
    bulk: f32,
    slope: f32,
}

impl ClothModel {
    pub fn new(
        rest: &[[f32; 3]],
        faces: &[[usize; 3]],
        material: ClothMaterial,
    ) -> Result<Self, Error> {
        let bulk = material.tri_ke + material.tri_ka;
        let slope = (bulk * (1e-10 - 1.0) - material.tri_ke) / 2e-10;
        if !material.density.is_finite()
            || material.density <= 0.0
            || [material.tri_ke, material.tri_ka, material.edge_ke]
                .iter()
                .any(|k| !k.is_finite() || *k < 0.0)
            || !slope.is_finite()
        {
            return Err(Error("invalid cloth material".into()));
        }
        if faces.is_empty() || !rest.iter().flatten().all(|x| x.is_finite()) {
            return Err(Error(
                "expected finite rest positions and triangle faces".into(),
            ));
        }
        let mut triangles = Vec::with_capacity(faces.len());
        let mut masses = vec![0.0; rest.len()];
        let mut edge_ids = BTreeMap::new();
        // Keep first-seen order for the hinges and sorted order for graph edges.
        let mut incident = Vec::<([usize; 2], usize, Option<usize>)>::new();
        for &[i, j, k] in faces {
            if [i, j, k].iter().any(|&v| v >= rest.len()) {
                return Err(Error("face index out of range".into()));
            }
            let [x, y, z] = [i, j, k].map(|v| Vec3::from_array(rest[v]));
            let (u, v) = (y - x, z - x);
            let normal = u.cross(v);
            let area = 0.5 * normal.length();
            if !area.is_finite() || area <= 1e-12 {
                return Err(Error("degenerate rest triangle".into()));
            }
            let t = u.normalize();
            let b = normal.normalize().cross(t).normalize();
            let dm = Mat2::from_cols(Vec2::new(t.dot(u), b.dot(u)), Vec2::new(t.dot(v), b.dot(v)));
            if !dm.determinant().is_finite() || dm.determinant() <= 0.0 {
                return Err(Error("singular rest basis".into()));
            }
            let inverse = dm.inverse();
            if !inverse.is_finite() {
                return Err(Error("invalid inverse rest matrix".into()));
            }
            triangles.push(Triangle {
                indices: [i, j, k],
                area,
                inverse,
            });
            for vertex in [i, j, k] {
                masses[vertex] += area / 3.0;
            }
            for (a, b, opposite) in [(i, j, k), (j, k, i), (k, i, j)] {
                let edge = [a.min(b), a.max(b)];
                match edge_ids.entry(edge) {
                    std::collections::btree_map::Entry::Vacant(e) => {
                        e.insert(incident.len());
                        incident.push((edge, opposite, None));
                    }
                    std::collections::btree_map::Entry::Occupied(e) => {
                        let (_, first, second) = &mut incident[*e.get()];
                        if *first == opposite || second.is_some() {
                            return Err(Error("duplicate triangle or non-manifold edge".into()));
                        }
                        *second = Some(opposite);
                    }
                }
            }
        }
        for m in &mut masses {
            *m *= material.density;
            if !m.is_finite() || *m <= 0.0 {
                return Err(Error("every vertex must have positive finite mass".into()));
            }
        }
        let edges: Vec<_> = edge_ids.into_keys().collect();
        let graph = MeshGraph::from_edges(rest.len(), &edges)?;
        let mut hinges = Vec::new();
        for ([a, b], first, second) in incident {
            if let Some(second) = second {
                let weight = material.edge_ke
                    * Vec3::from_array(rest[a]).distance(Vec3::from_array(rest[b]));
                if !weight.is_finite() {
                    return Err(Error("invalid hinge weight".into()));
                }
                hinges.push(Hinge {
                    indices: [first, second, a, b],
                    weight,
                });
            }
        }
        Ok(Self {
            graph,
            edges,
            masses,
            triangles,
            hinges,
            shear: material.tri_ke,
            bulk,
            slope,
        })
    }

    pub(crate) fn faces(&self) -> impl Iterator<Item = [usize; 3]> + '_ {
        self.triangles.iter().map(|t| t.indices)
    }

    /// Evaluate energy and overwrite its unmasked position gradient (N).
    /// The inertial target is fixed for the duration of a physical step.
    pub fn evaluate(
        &self,
        positions: &[[f32; 3]],
        inertial: &[[f32; 3]],
        dt: f32,
        gravity: f32,
        gradient: &mut [[f32; 3]],
    ) -> Result<EnergyTerms, Error> {
        Ok(self
            .evaluate_for_step(positions, inertial, dt, gravity, gradient, None)?
            .0)
    }

    pub(crate) fn evaluate_for_step(
        &self,
        positions: &[[f32; 3]],
        inertial: &[[f32; 3]],
        dt: f32,
        gravity: f32,
        gradient: &mut [[f32; 3]],
        contacts: Option<&FixedContacts<'_>>,
    ) -> Result<(EnergyTerms, BodyContactReport), Error> {
        let n = self.masses.len();
        let dt2 = dt * dt;
        if [positions.len(), inertial.len(), gradient.len()] != [n; 3]
            || !dt.is_finite()
            || dt <= 0.0
            || dt2 == 0.0
            || !dt2.is_finite()
            || !gravity.is_finite()
        {
            return Err(Error(
                "invalid evaluation shape, gravity or time step".into(),
            ));
        }
        let mut terms = EnergyTerms::default();
        for i in 0..n {
            let m = self.masses[i];
            let displacement = Vec3::from_array(positions[i]) - Vec3::from_array(inertial[i]);
            terms.inertia += m * displacement.length_squared() / (2.0 * dt2);
            terms.gravity += gravity * m * positions[i][1];
            gradient[i] = (m * displacement / dt2 + Vec3::Y * (gravity * m)).to_array();
        }
        // The CUDA vertex kernel accumulates body contacts before the
        // elasticity kernel scatters the triangle and hinge contributions.
        let contact = match contacts {
            Some(planes) => planes.accumulate(positions, gradient)?,
            None => BodyContactReport::default(),
        };
        for triangle in &self.triangles {
            let [i, j, k] = triangle.indices;
            let [a, b, c] = [i, j, k].map(|v| Vec3::from_array(positions[v]));
            let inv = triangle.inverse;
            let u = b - a;
            let v = c - a;
            let f0 = u * inv.x_axis.x + v * inv.x_axis.y;
            let f1 = u * inv.y_axis.x + v * inv.y_axis.y;
            let cross = f0.cross(f1);
            let det = cross.length_squared();
            let ratio = det.max(1e-20).sqrt();
            let mut density =
                0.5 * self.shear * (f0.length_squared() + f1.length_squared() - 2.0 * ratio)
                    + 0.5 * self.bulk * (ratio - 1.0).powi(2);
            let derivative = if det < 1e-20 {
                density += self.slope * (det - 1e-20);
                self.slope
            } else {
                (self.bulk * (ratio - 1.0) - self.shear) / (2.0 * ratio)
            };
            terms.stretching += triangle.area * density;
            let p0 = triangle.area * (self.shear * f0 + 2.0 * derivative * f1.cross(cross));
            let p1 = triangle.area * (self.shear * f1 + 2.0 * derivative * cross.cross(f0));
            let g1 = p0 * inv.x_axis.x + p1 * inv.y_axis.x;
            let g2 = p0 * inv.x_axis.y + p1 * inv.y_axis.y;
            accumulate(&mut gradient[i], -g1 - g2);
            accumulate(&mut gradient[j], g1);
            accumulate(&mut gradient[k], g2);
        }
        for hinge in &self.hinges {
            let x = hinge.indices.map(|i| Vec3::from_array(positions[i]));
            let (energy, derivatives) = bending(x, hinge.weight);
            terms.bending += energy;
            for (i, g) in hinge.indices.into_iter().zip(derivatives) {
                accumulate(&mut gradient[i], g);
            }
        }
        if ![
            terms.inertia,
            terms.gravity,
            terms.stretching,
            terms.bending,
        ]
        .iter()
        .chain(gradient.iter().flatten())
        .all(|v| v.is_finite())
        {
            return Err(Error("non-finite energy or gradient".into()));
        }
        Ok((terms, contact))
    }
}

fn accumulate(dst: &mut [f32; 3], g: Vec3) {
    *dst = (Vec3::from_array(*dst) + g).to_array();
}

fn bending([x0, x1, x2, x3]: [Vec3; 4], weight: f32) -> (f32, [Vec3; 4]) {
    let (a, b, c, d) = (x2 - x0, x3 - x0, x3 - x1, x2 - x1);
    let (first, second, edge) = (a.cross(b), c.cross(d), x3 - x2);
    let (al, bl, el) = (first.length(), second.length(), edge.length());
    if al < 1e-6 || bl < 1e-6 || el < 1e-6 {
        return (0.0, [Vec3::ZERO; 4]);
    }
    let (n1, n2, t) = (first / al, second / bl, edge / el);
    let cross = n1.cross(n2);
    let (cos, sin) = (n1.dot(n2), t.dot(cross));
    let angle = sin.atan2(cos);
    let scale = weight * angle / (cos * cos + sin * sin);
    let (dc, ds) = (-sin * scale, cos * scale);
    let project = |n: Vec3, length: f32, g: Vec3| (g - n * n.dot(g)) / length;
    let g1 = project(n1, al, dc * n2 + ds * n2.cross(t));
    let g2 = project(n2, bl, dc * n1 + ds * t.cross(n1));
    let ge = project(t, el, ds * cross);
    let (ga, gb, gc, gd) = (b.cross(g1), g1.cross(a), d.cross(g2), g2.cross(c));
    (
        0.5 * weight * angle * angle,
        [-ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge],
    )
}
