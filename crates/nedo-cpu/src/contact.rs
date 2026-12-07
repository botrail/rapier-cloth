//! Fixed obstacle queries and the NeDO body-contact and friction terms.
use crate::Error;
use glam::Vec3;

/// Analytic, stationary obstacles in world coordinates (metres).
#[derive(Clone, Copy, Debug)]
pub enum FixedObstacle {
    /// Infinite horizontal half-space with outward normal +Y.
    Floor {
        height: f32,
    },
    Sphere {
        center: [f32; 3],
        radius: f32,
    },
}

/// Contact law shared by all fixed obstacles in a step.
#[derive(Clone, Copy, Debug)]
pub struct BodyContactSettings {
    /// Contact band measured outwards from the obstacle surface (m).
    pub activation_radius: f32,
    /// Body-contact stiffness (N/m).
    pub stiffness: f32,
    /// Coulomb friction coefficient.
    pub friction: f32,
    /// Slip speed where smoothed friction reaches its Coulomb limit (m/s).
    pub friction_eps: f32,
}

impl BodyContactSettings {
    pub fn validate(self, dt: f32) -> Result<(), Error> {
        let epsilon = self.friction_eps * dt;
        if !dt.is_finite()
            || dt <= 0.0
            || !self.activation_radius.is_finite()
            || self.activation_radius <= 0.0
            || !self.stiffness.is_finite()
            || self.stiffness < 0.0
            || !self.friction.is_finite()
            || self.friction < 0.0
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(Error(
                "invalid body contact settings or smoothing distance".into(),
            ));
        }
        Ok(())
    }
}

impl Default for BodyContactSettings {
    fn default() -> Self {
        Self {
            activation_radius: 0.002,
            stiffness: 1000.0,
            friction: 0.6,
            friction_eps: 0.01,
        }
    }
}

/// Contact contributions at the final accepted positions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BodyContactReport {
    /// Number of vertex–obstacle pairs carrying a positive normal load.
    pub active_pairs: usize,
    /// Normal penalty potential (J).
    pub normal_energy: f32,
    /// Smoothed friction work for this physical step (J).
    pub friction_work: f32,
}

#[derive(Clone, Copy)]
struct Plane {
    point: Vec3,
    normal: Vec3,
}

impl FixedObstacle {
    fn validate(&self) -> Result<(), Error> {
        match self {
            Self::Floor { height } if height.is_finite() => Ok(()),
            Self::Sphere { center, radius }
                if center.iter().all(|x| x.is_finite()) && radius.is_finite() && *radius > 0.0 =>
            {
                Ok(())
            }
            _ => Err(Error("invalid fixed obstacle geometry".into())),
        }
    }

    fn project(self, x: Vec3) -> Result<Plane, Error> {
        match self {
            Self::Floor { height } => Ok(Plane {
                point: Vec3::new(x.x, height, x.z),
                normal: Vec3::Y,
            }),
            Self::Sphere { center, radius } => {
                let center = Vec3::from_array(center);
                let radial = x - center;
                // Every surface point is equally close at the exact center.
                let normal = if radial == Vec3::ZERO {
                    Vec3::Y
                } else {
                    radial
                        .try_normalize()
                        .ok_or_else(|| Error("unrepresentable sphere normal".into()))?
                };
                let point = center + radius * normal;
                if !point.is_finite() {
                    return Err(Error("unrepresentable sphere contact point".into()));
                }
                Ok(Plane { point, normal })
            }
        }
    }
}

pub(crate) struct FixedContacts<'a> {
    previous: &'a [[f32; 3]],
    planes: Vec<Vec<Plane>>,
    settings: BodyContactSettings,
    epsilon: f32,
}

impl<'a> FixedContacts<'a> {
    pub(crate) fn prepare(
        previous: &'a [[f32; 3]],
        obstacles: &[FixedObstacle],
        settings: BodyContactSettings,
        dt: f32,
    ) -> Result<Self, Error> {
        settings.validate(dt)?;
        let epsilon = settings.friction_eps * dt;
        let mut planes = Vec::with_capacity(obstacles.len());
        for &obstacle in obstacles {
            obstacle.validate()?;
            planes.push(
                previous
                    .iter()
                    .map(|&x| obstacle.project(Vec3::from_array(x)))
                    .collect::<Result<_, _>>()?,
            );
        }
        Ok(Self {
            previous,
            planes,
            settings,
            epsilon,
        })
    }

    // NeDO freezes each closest point and normal for the physical step.
    // Friction uses the current normal load but differentiates only the slip.
    pub(crate) fn accumulate(
        &self,
        candidate: &[[f32; 3]],
        gradient: &mut [[f32; 3]],
    ) -> Result<BodyContactReport, Error> {
        let mut report = BodyContactReport::default();
        if self.planes.is_empty() || self.settings.stiffness == 0.0 {
            return Ok(report);
        }
        for obstacle in &self.planes {
            for (i, plane) in obstacle.iter().enumerate() {
                let x = Vec3::from_array(candidate[i]);
                let gap = (x - plane.point).dot(plane.normal);
                accumulate_plane(
                    self.settings,
                    self.epsilon,
                    gap,
                    plane.normal,
                    x - Vec3::from_array(self.previous[i]),
                    &mut gradient[i],
                    &mut report,
                )?;
            }
        }
        if !report.normal_energy.is_finite() || !report.friction_work.is_finite() {
            return Err(Error("non-finite body contact energy".into()));
        }
        Ok(report)
    }
}

/// Apply one host-provided contact plane. Relative displacement includes
/// the motion of the rigid surface during this physical step.
pub fn accumulate_contact_plane(
    law: BodyContactSettings,
    dt: f32,
    gap: f32,
    normal: [f32; 3],
    relative: [f32; 3],
    gradient: &mut [f32; 3],
    report: &mut BodyContactReport,
) -> Result<(), Error> {
    law.validate(dt)?;
    let normal = Vec3::from_array(normal);
    if (normal.length_squared() - 1.0).abs() > 1e-4 || !normal.is_finite() {
        return Err(Error("expected unit contact normal".into()));
    }
    accumulate_plane(
        law,
        law.friction_eps * dt,
        gap,
        normal,
        Vec3::from_array(relative),
        gradient,
        report,
    )?;
    if !report.normal_energy.is_finite() || !report.friction_work.is_finite() {
        return Err(Error("non-finite contact energy".into()));
    }
    Ok(())
}

fn accumulate_plane(
    law: BodyContactSettings,
    epsilon: f32,
    gap: f32,
    normal: Vec3,
    relative: Vec3,
    gradient: &mut [f32; 3],
    report: &mut BodyContactReport,
) -> Result<(), Error> {
    if !gap.is_finite() {
        return Err(Error("non-finite contact gap".into()));
    }
    let compression = law.activation_radius - gap;
    if compression <= 0.0 {
        return Ok(());
    }
    let load = law.stiffness * (compression / law.activation_radius) * compression;
    if load == 0.0 {
        return Ok(());
    }
    report.active_pairs += 1;
    report.normal_energy += load * compression / 3.0;
    let (work, slip_gradient) = friction_work(relative, normal, law.friction * load, epsilon)?;
    report.friction_work += work;
    let g = Vec3::from_array(*gradient) + (-load * normal + slip_gradient);
    if !g.is_finite() {
        return Err(Error("non-finite body contact gradient".into()));
    }
    *gradient = g.to_array();
    Ok(())
}

pub(crate) fn friction_work(
    relative: Vec3,
    normal: Vec3,
    limit: f32,
    epsilon: f32,
) -> Result<(f32, Vec3), Error> {
    if limit == 0.0 {
        return Ok((0.0, Vec3::ZERO));
    }
    let tangent = relative - relative.dot(normal) * normal;
    let slip = tangent.length();
    if !slip.is_finite() || !limit.is_finite() {
        return Err(Error("non-finite tangential slip or friction load".into()));
    }
    if slip == 0.0 {
        return Ok((0.0, Vec3::ZERO));
    }
    let (work, derivative) = if slip < epsilon {
        let ratio = slip / epsilon;
        (
            limit * slip * ratio * (1.0 - ratio / 3.0),
            limit * ratio * (2.0 - ratio),
        )
    } else {
        (limit * (slip - epsilon / 3.0), limit)
    };
    let g = derivative * (tangent / slip);
    Ok((work, g - g.dot(normal) * normal))
}

#[cfg(test)]
mod tests;
