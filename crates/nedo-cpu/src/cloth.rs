use crate::contact::FixedContacts;
use crate::self_contact::{DatReport, SelfContactReport, SelfContactSettings, Snapshot};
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

/// Diagnostics for a step with cloth self-contact.
#[derive(Debug, Clone, Copy)]
pub struct SelfContactStepReport {
    pub cloth: StepReport,
    /// Fixed-obstacle contributions.
    pub contact: BodyContactReport,
    pub self_contact: SelfContactReport,
    pub dat: DatReport,
}

/// Original name for a cloth stepped with the contact-free `step` method.
pub type ContactFreeCloth = Cloth;

/// One triangle cloth with fixed position pins, optional obstacles and self-contact.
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
        let report = self.advance(network, settings, obstacles, contact, None)?;
        Ok(ContactStepReport {
            cloth: report.cloth,
            contact: report.contact,
        })
    }

    /// Advance with vertex–triangle and edge–edge self-contact, optional DAT,
    /// and any fixed obstacles. The gradient includes all three contributions.
    pub fn step_with_self_contact(
        &mut self,
        network: &LearnedOptimizer,
        settings: StepSettings,
        obstacles: &[FixedObstacle],
        body: BodyContactSettings,
        cloth: SelfContactSettings,
    ) -> Result<SelfContactStepReport, Error> {
        self.advance(network, settings, obstacles, body, Some(cloth))
    }

    fn advance(
        &mut self,
        network: &LearnedOptimizer,
        settings: StepSettings,
        obstacles: &[FixedObstacle],
        contact: BodyContactSettings,
        self_contact: Option<SelfContactSettings>,
    ) -> Result<SelfContactStepReport, Error> {
        let contacts = FixedContacts::prepare(&self.positions, obstacles, contact, settings.dt)?;
        let state = StepInput {
            positions: &self.positions,
            velocities: &self.velocities,
            pinned: &self.pinned,
            target_positions: &self.positions,
            history: &self.history,
        };
        let next = self.model.advance(
            network,
            &mut self.workspace,
            settings,
            state,
            Some(&contacts),
            self_contact,
            |_, _, _| Ok(BodyContactReport::default()),
        )?;
        self.positions = next.positions;
        self.velocities = next.velocities;
        self.history = next.history;
        Ok(next.report)
    }
}

/// Inputs borrowed from the host at the beginning of a physical step.
pub struct StepInput<'a> {
    pub positions: &'a [[f32; 3]],
    pub velocities: &'a [[f32; 3]],
    pub pinned: &'a [bool],
    /// End-of-step targets for the entries marked as pinned.
    pub target_positions: &'a [[f32; 3]],
    pub history: &'a History,
}

/// A successfully advanced state. Hosts commit these values together.
pub struct AdvancedStep {
    pub positions: Vec<[f32; 3]>,
    pub velocities: Vec<[f32; 3]>,
    pub history: History,
    pub report: SelfContactStepReport,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QueryStage {
    Prediction,
    Iteration,
    Final,
}

impl ClothModel {
    pub fn workspace(&self) -> Workspace {
        Workspace::new(&self.graph)
    }

    /// Advance a host-owned state. The callback adds external potential gradients
    /// in N at each trial position, returning the rigid-contact contribution.
    pub fn step_driven(
        &self,
        network: &LearnedOptimizer,
        workspace: &mut Workspace,
        settings: StepSettings,
        state: StepInput<'_>,
        self_contact: Option<SelfContactSettings>,
        evaluate: impl FnMut(
            QueryStage,
            &[[f32; 3]],
            &mut [[f32; 3]],
        ) -> Result<BodyContactReport, Error>,
    ) -> Result<AdvancedStep, Error> {
        self.advance(
            network,
            workspace,
            settings,
            state,
            None,
            self_contact,
            evaluate,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn advance(
        &self,
        network: &LearnedOptimizer,
        workspace: &mut Workspace,
        settings: StepSettings,
        state: StepInput<'_>,
        contacts: Option<&FixedContacts<'_>>,
        self_contact: Option<SelfContactSettings>,
        mut evaluate: impl FnMut(
            QueryStage,
            &[[f32; 3]],
            &mut [[f32; 3]],
        ) -> Result<BodyContactReport, Error>,
    ) -> Result<AdvancedStep, Error> {
        let StepInput {
            positions,
            velocities,
            pinned,
            target_positions,
            history,
        } = state;
        let n = self.graph.vertices();
        if [
            positions.len(),
            velocities.len(),
            pinned.len(),
            target_positions.len(),
        ] != [n; 4]
            || !positions
                .iter()
                .chain(velocities)
                .chain(target_positions)
                .flatten()
                .all(|x| x.is_finite())
        {
            return Err(Error("invalid driven state".into()));
        }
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
        let h = dt * (-damping_rate * dt).exp();
        let inertial: Vec<_> = (0..n)
            .map(|i| {
                if pinned[i] {
                    target_positions[i]
                } else {
                    (Vec3::from_array(positions[i]) + h * Vec3::from_array(velocities[i]))
                        .to_array()
                }
            })
            .collect();
        let mut candidate = inertial.clone();
        let mut snapshot = if let Some(law) = self_contact {
            law.validate(dt)?;
            let reference = if law.dat_gamma.is_some() {
                positions
            } else {
                inertial.as_slice()
            };
            Some(Snapshot::detect(self, reference, law)?)
        } else {
            None
        };
        let mut dat = DatReport::default();
        if let Some(s) = &mut snapshot {
            s.apply_dat(self, positions, &mut candidate, &mut dat)?;
        }
        let mut proposal = candidate.clone();
        let mut history = history.clone();
        let mut gradient = vec![[0.0; 3]; candidate.len()];
        for iteration in 0..iterations {
            self.evaluate_for_step(&candidate, &inertial, dt, gravity, &mut gradient, contacts)?;
            if let Some(s) = &snapshot {
                s.accumulate(&candidate, positions, dt, &mut gradient)?;
            }
            let phase = if iteration == 0 {
                QueryStage::Prediction
            } else {
                QueryStage::Iteration
            };
            evaluate(phase, &candidate, &mut gradient)?;
            let p = network.predict(&self.graph, &gradient, pinned, &history, workspace)?;
            for (i, dest) in proposal.iter_mut().enumerate() {
                *dest = if pinned[i] {
                    target_positions[i]
                } else {
                    (Vec3::from_array(candidate[i]) + Vec3::from_array(p.update[i])).to_array()
                };
            }
            if let Some(s) = &mut snapshot {
                s.apply_dat(self, &candidate, &mut proposal, &mut dat)?;
            }
            for ((last, &new), &old) in history
                .last_update
                .iter_mut()
                .zip(&proposal)
                .zip(&candidate)
            {
                *last = (Vec3::from_array(new) - Vec3::from_array(old)).to_array();
            }
            std::mem::swap(&mut candidate, &mut proposal);
            history.last_gradient.copy_from_slice(p.masked_gradient);
            history.log_scale = p.log_scale;
        }
        let (energy, mut contact) =
            self.evaluate_for_step(&candidate, &inertial, dt, gravity, &mut gradient, contacts)?;
        let self_contact = match snapshot {
            Some(s) => s.accumulate(&candidate, positions, dt, &mut gradient)?,
            None => SelfContactReport::default(),
        };
        let external = evaluate(QueryStage::Final, &candidate, &mut gradient)?;
        contact.active_pairs += external.active_pairs;
        contact.normal_energy += external.normal_energy;
        contact.friction_work += external.friction_work;
        if !contact.normal_energy.is_finite()
            || !contact.friction_work.is_finite()
            || !gradient.iter().flatten().all(|g| g.is_finite())
        {
            return Err(Error("non-finite driven contact or load".into()));
        }
        let mut squares = 0.0;
        let mut free = 0usize;
        for (g, pin) in gradient.iter().zip(pinned) {
            if !pin {
                free += 1;
                squares += g.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
            }
        }
        let residual_rms = (squares / free.max(1) as f64).sqrt() as f32;
        let velocities: Vec<_> = candidate
            .iter()
            .zip(positions)
            .map(|(&x, &prev)| ((Vec3::from_array(x) - Vec3::from_array(prev)) / dt).to_array())
            .collect();
        if !residual_rms.is_finite() || !velocities.iter().flatten().all(|v| v.is_finite()) {
            return Err(Error("non-finite step outcome".into()));
        }
        Ok(AdvancedStep {
            positions: candidate,
            velocities,
            history,
            report: SelfContactStepReport {
                dat,
                self_contact,
                cloth: StepReport {
                    energy,
                    residual_rms,
                },
                contact,
            },
        })
    }
}
