//! FP32 NeDO stepping for the engine-independent cloth state.
use crate::{
    Cloth, ClothError, ClothMesh, Contact, ContactSource, ContactStage, Real, SolverSettings,
    StepReport, Target, Vec3,
};
pub use nedo_cpu::{ClothMaterial as NedoMaterial, NedoModel, SelfContactSettings};
use nedo_cpu::{
    ClothModel, History, LearnedOptimizer, QueryStage, StepInput, StepSettings, Workspace,
};
use std::{
    fmt,
    sync::{Arc, OnceLock},
};

/// NeDO material and numerical controls. The cloth owns density, damping,
/// particle contact radius and forces. Elastic coefficients are in NeDO units.
#[derive(Debug, Clone, Copy)]
pub struct NedoSettings {
    /// Bundled network used for each optimizer iteration.
    pub model: NedoModel,
    /// Membrane shear coefficient (N/m).
    pub tri_ke: f32,
    /// Additional area-change stiffness (N/m).
    pub tri_ka: f32,
    /// Hinge stiffness per metre of rest edge.
    pub edge_ke: f32,
    pub iterations: usize,
    /// Rigid-body normal penalty stiffness (N/m).
    pub body_stiffness: f32,
    /// Tangential smoothing speed (m/s).
    pub friction_eps: f32,
    pub self_contact: Option<SelfContactSettings>,
}
impl Default for NedoSettings {
    fn default() -> Self {
        let m = NedoMaterial::default();
        Self {
            model: NedoModel::default(),
            tri_ke: m.tri_ke,
            tri_ka: m.tri_ka,
            edge_ke: m.edge_ke,
            iterations: 30,
            body_stiffness: 1000.0,
            friction_eps: 0.01,
            self_contact: Some(Default::default()),
        }
    }
}

// NeDO always evaluates in FP32, including in a double-precision host.
#[cfg(feature = "f64")]
fn fp32(value: Real) -> f32 {
    value as f32
}
#[cfg(not(feature = "f64"))]
fn fp32(value: Real) -> f32 {
    value
}

fn point(v: Vec3) -> [f32; 3] {
    #[cfg(feature = "f64")]
    {
        v.as_vec3().to_array()
    }
    #[cfg(not(feature = "f64"))]
    {
        v.to_array()
    }
}
fn host(p: [f32; 3]) -> Vec3 {
    Vec3::from_array(p.map(|v| v as Real))
}

#[derive(Clone)]
pub(crate) struct Backend {
    model: Arc<ClothModel>,
    network: Arc<LearnedOptimizer>,
    history: Arc<History>,
    settings: NedoSettings,
}
impl fmt::Debug for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NeDO")
            .field("settings", &self.settings)
            .finish_non_exhaustive()
    }
}
impl Backend {
    pub(crate) fn reset_history(&mut self, n: usize) {
        self.history = Arc::new(History::initial(n));
    }
}

#[derive(Default)]
pub(crate) struct Scratch {
    network: Option<(usize, Workspace)>,
    trial: Vec<Vec3>,
    contacts: Vec<Contact>,
    stretches: Vec<Real>,
}
impl fmt::Debug for Scratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NeDO workspace")
            .field("vertices", &self.trial.len())
            .finish_non_exhaustive()
    }
}

impl Cloth {
    /// Create a cloth using NeDO and the bundled FP32 checkpoint.
    pub fn new_nedo(
        mesh: ClothMesh,
        material: crate::ClothMaterial,
        settings: NedoSettings,
    ) -> Result<Self, ClothError> {
        let mut cloth = Self::new(mesh, material)?;
        cloth.set_nedo_solver(Some(settings))?;
        Ok(cloth)
    }
    pub fn nedo_settings(&self) -> Option<NedoSettings> {
        self.nedo.as_ref().map(|b| b.settings)
    }
    /// Select the per-cloth backend and reset its optimizer history. None selects XPBD.
    pub fn set_nedo_solver(&mut self, settings: Option<NedoSettings>) -> Result<(), ClothError> {
        let backend = if let Some(settings) = settings {
            if !self.mesh.stitches().is_empty() || self.contact_settings.is_some() {
                return Err(ClothError::InvalidParameter(
                    "NeDO requires triangle cloth with NeDO contact settings",
                ));
            }
            if settings.iterations == 0
                || settings.iterations > 1024
                || !settings.body_stiffness.is_finite()
                || settings.body_stiffness < 0.0
                || !settings.friction_eps.is_finite()
                || settings.friction_eps <= 0.0
            {
                return Err(ClothError::InvalidParameter("NeDO settings"));
            }
            if let Some(law) = settings.self_contact {
                law.validate(1.0).map_err(error)?;
            }
            let rest = self
                .mesh
                .rest_positions()
                .iter()
                .copied()
                .map(point)
                .collect::<Vec<_>>();
            let faces = self
                .mesh
                .triangles()
                .iter()
                .map(|t| t.map(|i| i as usize))
                .collect::<Vec<_>>();
            let model = ClothModel::new(
                &rest,
                &faces,
                NedoMaterial {
                    density: fp32(self.material.surface_density),
                    tri_ke: settings.tri_ke,
                    tri_ka: settings.tri_ka,
                    edge_ke: settings.edge_ke,
                },
            )
            .map_err(error)?;
            type Weights = OnceLock<Result<Arc<LearnedOptimizer>, String>>;
            static FULL: Weights = OnceLock::new();
            static COMPACT: Weights = OnceLock::new();
            let weights = match settings.model {
                NedoModel::Full => &FULL,
                NedoModel::Compact => &COMPACT,
            };
            let network = weights
                .get_or_init(|| {
                    settings
                        .model
                        .load()
                        .map(Arc::new)
                        .map_err(|e| e.to_string())
                })
                .clone()
                .map_err(ClothError::External)?;
            Some(Backend {
                model: Arc::new(model),
                network,
                history: Arc::new(History::initial(rest.len())),
                settings,
            })
        } else {
            None
        };
        self.nedo = backend;
        #[cfg(feature = "implicit")]
        {
            self.implicit_settings = None;
        }
        self.contact_history.clear();
        Ok(())
    }
}
fn error(e: nedo_cpu::Error) -> ClothError {
    ClothError::External(e.to_string())
}

pub(crate) fn step(
    cloth: &mut Cloth,
    h: Real,
    gravity: Vec3,
    solver: &SolverSettings,
    external: &[Target],
    source: &mut impl ContactSource,
    scratch: &mut Scratch,
) -> Result<StepReport, ClothError> {
    let backend = cloth.nedo.as_ref().unwrap();
    let settings = backend.settings;
    if !gravity.is_finite() || source.continuous_motion() {
        return Err(ClothError::InvalidParameter(
            "NeDO requires finite gravity and particle contact planes",
        ));
    }
    let n = cloth.positions.len();
    let x: Vec<_> = cloth.positions.iter().copied().map(point).collect();
    let v: Vec<_> = cloth.velocities.iter().copied().map(point).collect();
    let mut targets = x.clone();
    let mut pinned = vec![false; n];
    let mut soft = Vec::new();
    let mut prescribed = vec![None; n];
    for t in cloth
        .pins
        .iter()
        .map(|(&particle, &position)| Target {
            particle,
            position,
            compliance: 0.0,
        })
        .chain(external.iter().copied())
    {
        let i = t.particle as usize;
        if i >= n {
            return Err(ClothError::InvalidParticle(t.particle));
        }
        if !t.position.is_finite() || !t.compliance.is_finite() || t.compliance < 0.0 {
            return Err(ClothError::InvalidParameter("target"));
        }
        if prescribed[i].is_some() {
            return Err(ClothError::ConflictingTarget(t.particle));
        }
        prescribed[i] = Some(t.position);
        targets[i] = point(t.position);
        pinned[i] = t.compliance == 0.0;
        if !pinned[i] {
            soft.push((i, t.position, t.compliance));
        }
    }
    let body = nedo_cpu::BodyContactSettings {
        activation_radius: fp32(cloth.material.contact_radius),
        stiffness: settings.body_stiffness,
        friction_eps: settings.friction_eps,
        ..Default::default()
    };
    body.validate(fp32(h)).map_err(error)?;
    if scratch.network.as_ref().is_none_or(|s| s.0 != n) {
        scratch.network = Some((n, backend.model.workspace()));
    }
    let mut penetration: Real = 0.0;
    let mut source_error = None;
    let mut evaluate = |phase: QueryStage,
                        candidate: &[[f32; 3]],
                        g: &mut [[f32; 3]]|
     -> Result<_, nedo_cpu::Error> {
        let stage = match phase {
            QueryStage::Prediction => ContactStage::Prediction,
            QueryStage::Iteration => ContactStage::Iteration,
            QueryStage::Final => ContactStage::Final,
        };
        scratch.trial.clear();
        scratch.trial.extend(candidate.iter().copied().map(host));
        scratch.contacts.clear();
        source
            .contacts(
                &cloth.positions,
                &scratch.trial,
                cloth.material.contact_radius,
                stage,
                &mut scratch.contacts,
            )
            .map_err(|e| {
                let msg = e.to_string();
                source_error = Some(e);
                nedo_cpu::Error::from(msg)
            })?;
        if scratch.contacts.len() > solver.max_contacts {
            source_error = Some(ClothError::ContactBudgetExceeded {
                limit: solver.max_contacts,
            });
            return Err("NeDO external contact budget exceeded".to_owned().into());
        }
        for (i, gi) in g.iter_mut().enumerate() {
            let applied = cloth.forces[i] + Vec3::new(gravity.x, 0.0, gravity.z) * cloth.masses[i];
            *gi = point(host(*gi) - applied);
        }
        for &(i, target, compliance) in &soft {
            g[i] = point(host(g[i]) + (scratch.trial[i] - target) / compliance);
        }
        let mut report = nedo_cpu::BodyContactReport::default();
        scratch.contacts.sort_unstable_by_key(|c| c.key);
        for (k, c) in scratch.contacts.iter().enumerate() {
            let i = c.key.particle as usize;
            if i >= n
                || !c.point.is_finite()
                || !c.surface_velocity.is_finite()
                || (k > 0 && scratch.contacts[k - 1].key == c.key)
            {
                return Err("invalid NeDO particle contact".to_owned().into());
            }
            let gap = (scratch.trial[i] - c.point).dot(c.normal);
            let motion = source.particle_surface_displacement(c, h).map_err(|e| {
                let msg = e.to_string();
                source_error = Some(e);
                nedo_cpu::Error::from(msg)
            })?;
            let relative = scratch.trial[i] - cloth.positions[i] - motion;
            nedo_cpu::accumulate_contact_plane(
                nedo_cpu::BodyContactSettings {
                    friction: fp32(c.friction),
                    ..body
                },
                fp32(h),
                fp32(gap),
                point(c.normal),
                point(relative),
                &mut g[i],
                &mut report,
            )?;
            if phase == QueryStage::Final {
                penetration = penetration.max(cloth.material.contact_radius - gap);
            }
        }
        Ok(report)
    };
    let next = backend
        .model
        .step_driven(
            &backend.network,
            &mut scratch.network.as_mut().unwrap().1,
            StepSettings {
                dt: fp32(h),
                gravity: -fp32(gravity.y),
                damping_rate: fp32(cloth.material.damping),
                iterations: settings.iterations,
            },
            StepInput {
                positions: &x,
                velocities: &v,
                pinned: &pinned,
                target_positions: &targets,
                history: &backend.history,
            },
            settings.self_contact,
            &mut evaluate,
        )
        .map_err(|e| source_error.unwrap_or_else(|| error(e)))?;
    let mut positions: Vec<_> = next.positions.into_iter().map(host).collect();
    let mut velocities: Vec<_> = next.velocities.into_iter().map(host).collect();
    let mut report = StepReport {
        iterations: settings.iterations,
        contacts: next.report.contact.active_pairs
            + next.report.self_contact.active_vt
            + next.report.self_contact.active_ee,
        max_penetration: penetration,
        nedo: Some(next.report),
        ..Default::default()
    };
    for i in 0..n {
        if let Some(target) = prescribed[i] {
            if pinned[i] {
                // DAT may stop a grasp before its goal. Check the position that
                // NeDO can represent, then commit the prescribed host pose.
                if positions[i].distance(host(targets[i])) > 1e-6 {
                    return Err(ClothError::ConflictingTarget(i as u32));
                }
                positions[i] = target;
                velocities[i] = (target - cloth.positions[i]) / h;
                if !velocities[i].is_finite() {
                    return Err(ClothError::NonFiniteState);
                }
            }
            report.max_target_error = report.max_target_error.max(positions[i].distance(target));
        }
    }
    crate::solver::shape_report(&cloth.mesh, &positions, &mut scratch.stretches, &mut report)?;
    report.scratch_bytes = scratch.network.as_ref().unwrap().1.buffer_bytes()
        + scratch.trial.capacity() * size_of::<Vec3>()
        + scratch.contacts.capacity() * size_of::<Contact>()
        + scratch.stretches.capacity() * size_of::<Real>();
    cloth.previous.clone_from(&cloth.positions);
    cloth.positions = positions;
    cloth.velocities = velocities;
    cloth.nedo.as_mut().unwrap().history = Arc::new(next.history);
    Ok(report)
}
