use crate::contact::FixedContacts;
use crate::{
    BodyContactReport, BodyContactSettings, ClothModel, EnergyTerms, Error, FixedObstacle, History,
    LearnedOptimizer, Workspace,
};
use glam::Vec3;

/// Fixed-budget optimizer settings for one physical step.
#[derive(Debug, Clone, Copy)]
pub struct StepSettings {
    pub dt: f32,
    /// Downward acceleration on the Y axis, in m/s².
    pub gravity: f32,
    /// Exponential velocity damping rate in 1/s.
    pub damping_rate: f32,
    pub iterations: usize,
}

impl Default for StepSettings {
    fn default() -> Self {
        Self {
            dt: 1.0 / 300.0,
            gravity: 9.81,
            damping_rate: 0.0,
            iterations: 30,
        }
    }
}

/// Diagnostics evaluated at the final accepted positions.
#[derive(Debug, Clone, Copy)]
pub struct StepReport {
    pub energy: EnergyTerms,
    /// Root mean square of free-vertex gradient magnitudes (N). Zero for all pins.
    pub residual_rms: f32,
}

/// Material energies, contact contributions and the total free-vertex residual.
#[derive(Debug, Clone, Copy)]
pub struct ContactStepReport {
    pub cloth: StepReport,
    pub contact: BodyContactReport,
}

/// Original name for a cloth stepped with the contact-free `step` method.
pub type ContactFreeCloth = Cloth;

/// One triangle cloth with fixed position pins and optional fixed obstacles.
pub struct Cloth {
    model: ClothModel,
    positions: Vec<[f32; 3]>,
    velocities: Vec<[f32; 3]>,
    pinned: Vec<bool>,
    history: History,
    workspace: Workspace,
}

impl Cloth {
    /// Start from the given position and velocity of every particle. Pinned
    /// vertices stay at their initial positions and have zero physical velocity.
    pub fn new(
        model: ClothModel,
        positions: Vec<[f32; 3]>,
        mut velocities: Vec<[f32; 3]>,
        pinned: Vec<bool>,
    ) -> Result<Self, Error> {
        let n = model.graph.vertices();
        if [positions.len(), velocities.len(), pinned.len()] != [n; 3]
            || !positions
                .iter()
                .chain(&velocities)
                .flatten()
                .all(|x| x.is_finite())
        {
            return Err(Error("invalid initial cloth state".into()));
        }
        for (v, pin) in velocities.iter_mut().zip(&pinned) {
            if *pin {
                *v = [0.0; 3];
            }
        }
        let workspace = Workspace::new(&model.graph);
        Ok(Self {
            model,
            positions,
            velocities,
            pinned,
            history: History::initial(n),
            workspace,
        })
    }

    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }
    pub fn velocities(&self) -> &[[f32; 3]] {
        &self.velocities
    }

    /// Take one backward Euler step using the configured number of proposals.
    /// Failure leaves the physical state and accepted optimizer history intact.
    pub fn step(
        &mut self,
        network: &LearnedOptimizer,
        settings: StepSettings,
    ) -> Result<StepReport, Error> {
        Ok(self
            .step_with_contacts(network, settings, &[], BodyContactSettings::default())?
            .cloth)
    }

    /// Advance with stationary floor and sphere contacts. Tangent planes are
    /// queried at the previous positions and held fixed for all iterations.
    /// The residual includes both contact and material contributions.
    pub fn step_with_contacts(
        &mut self,
        network: &LearnedOptimizer,
        settings: StepSettings,
        obstacles: &[FixedObstacle],
        contact: BodyContactSettings,
    ) -> Result<ContactStepReport, Error> {
        let StepSettings {
            dt,
            gravity,
            damping_rate,
            iterations,
        } = settings;
        if !dt.is_finite()
            || dt <= 0.0
            || !gravity.is_finite()
            || !damping_rate.is_finite()
            || damping_rate < 0.0
            || iterations == 0
        {
            return Err(Error("invalid step settings".into()));
        }
        let contacts = FixedContacts::prepare(&self.positions, obstacles, contact, dt)?;
        let h = dt * (-damping_rate * dt).exp();
        let inertial: Vec<_> = self
            .positions
            .iter()
            .zip(&self.velocities)
            .map(|(&x, &v)| (Vec3::from_array(x) + h * Vec3::from_array(v)).to_array())
            .collect();
        let mut candidate = inertial.clone();
        let mut history = self.history.clone();
        let mut gradient = vec![[0.0; 3]; candidate.len()];
        for _ in 0..iterations {
            self.model.evaluate_for_step(
                &candidate,
                &inertial,
                dt,
                gravity,
                &mut gradient,
                Some(&contacts),
            )?;
            let p = network.predict(
                &self.model.graph,
                &gradient,
                &self.pinned,
                &history,
                &mut self.workspace,
            )?;
            for (i, x) in candidate.iter_mut().enumerate() {
                let before = Vec3::from_array(*x);
                let after = if self.pinned[i] {
                    Vec3::from_array(self.positions[i])
                } else {
                    before + Vec3::from_array(p.update[i])
                };
                *x = after.to_array();
                history.last_update[i] = (after - before).to_array();
            }
            history.last_gradient.copy_from_slice(p.masked_gradient);
            history.log_scale = p.log_scale;
        }
        let (energy, contact) = self.model.evaluate_for_step(
            &candidate,
            &inertial,
            dt,
            gravity,
            &mut gradient,
            Some(&contacts),
        )?;
        let mut squares = 0.0;
        let mut free = 0usize;
        for (g, pin) in gradient.iter().zip(&self.pinned) {
            if !pin {
                free += 1;
                squares += g.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
            }
        }
        let residual_rms = (squares / free.max(1) as f64).sqrt() as f32;
        let velocities: Vec<_> = candidate
            .iter()
            .zip(&self.positions)
            .map(|(&x, &prev)| ((Vec3::from_array(x) - Vec3::from_array(prev)) / dt).to_array())
            .collect();
        if !residual_rms.is_finite() || !velocities.iter().flatten().all(|v| v.is_finite()) {
            return Err(Error("non-finite step outcome".into()));
        }
        self.positions = candidate;
        self.velocities = velocities;
        self.history = history;
        Ok(ContactStepReport {
            cloth: StepReport {
                energy,
                residual_rms,
            },
            contact,
        })
    }
}
