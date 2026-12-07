#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod cloth;
mod contact;
mod energy;
mod graph;
mod self_contact;
mod weights;

pub use cloth::SelfContactStepReport;
pub use cloth::{
    AdvancedStep, Cloth, ContactFreeCloth, ContactStepReport, QueryStage, StepInput, StepReport,
    StepSettings,
};
pub use contact::{
    BodyContactReport, BodyContactSettings, FixedObstacle, accumulate_contact_plane,
};
pub use energy::{ClothMaterial, ClothModel, EnergyTerms};
pub use graph::MeshGraph;
use ndarray::{Array2, ArrayViewMut2};
pub use self_contact::{DatReport, SelfContactReport, SelfContactSettings};
use std::fmt;
use weights::{LayerNorm, Linear};

const WIDTH: usize = 96;

/// Bundled FP32 optimizers with a 96-channel graph state.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum NedoModel {
    /// Original checkpoint with a 384-channel feed-forward layer.
    #[default]
    Full,
    /// Calibrated CPU checkpoint with a 192-channel feed-forward layer.
    Compact,
}

/// Invalid input, incompatible weights or a non-finite prediction.
#[derive(Debug)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<String> for Error {
    fn from(value: String) -> Self {
        Self(value)
    }
}

/// Inputs from the preceding optimizer iteration.
#[derive(Clone, Debug)]
pub struct History {
    /// Previous gradient with pinned entries masked to zero.
    pub last_gradient: Vec<[f32; 3]>,
    /// Displacement actually accepted after applying pins and collision constraints.
    pub last_update: Vec<[f32; 3]>,
    /// Per-axis log step scale returned by the preceding forward pass.
    pub log_scale: [f32; 3],
}

impl History {
    /// Initial history for the bundled checkpoint.
    pub fn initial(vertices: usize) -> Self {
        Self {
            last_gradient: vec![[0.0; 3]; vertices],
            last_update: vec![[0.0; 3]; vertices],
            log_scale: [1e-4_f32.ln(); 3],
        }
    }
}

/// Proposed vertex displacements plus the inputs needed to advance history.
pub struct Prediction<'a> {
    /// Raw network output. The caller applies pin and contact constraints.
    pub update: &'a [[f32; 3]],
    /// Current gradient after masking the pinned vertices.
    pub masked_gradient: &'a [[f32; 3]],
    /// The updated per-axis log step scale.
    pub log_scale: [f32; 3],
}

/// Reusable forward-pass buffers sized for one mesh.
pub struct Workspace {
    features: Array2<f32>,
    hidden: Array2<f32>,
    residual: Array2<f32>,
    norm: Array2<f32>,
    neighbors: Array2<f32>,
    expanded: Vec<f32>,
    directions: Array2<f32>,
    pooled: Array2<f32>,
    scale_hidden: Array2<f32>,
    scale: Array2<f32>,
    masked_gradient: Vec<[f32; 3]>,
    update: Vec<[f32; 3]>,
}

impl Workspace {
    /// Bytes occupied by the reusable numeric arrays of this forward workspace.
    pub fn buffer_bytes(&self) -> usize {
        let matrices = [
            &self.features,
            &self.hidden,
            &self.residual,
            &self.norm,
            &self.neighbors,
            &self.directions,
            &self.pooled,
            &self.scale_hidden,
            &self.scale,
        ];
        (matrices.iter().map(|a| a.len()).sum::<usize>() + self.expanded.capacity())
            * size_of::<f32>()
            + (self.masked_gradient.capacity() + self.update.capacity()) * size_of::<[f32; 3]>()
    }

    pub fn new(graph: &MeshGraph) -> Self {
        let n = graph.vertices();
        Self {
            features: Array2::zeros((n, 9)),
            hidden: Array2::zeros((n, WIDTH)),
            residual: Array2::zeros((n, WIDTH)),
            norm: Array2::zeros((n, WIDTH)),
            neighbors: Array2::zeros((n, WIDTH)),
            expanded: Vec::new(),
            directions: Array2::zeros((n, 3)),
            pooled: Array2::zeros((1, WIDTH)),
            scale_hidden: Array2::zeros((1, WIDTH)),
            scale: Array2::zeros((1, 3)),
            masked_gradient: vec![[0.0; 3]; n],
            update: vec![[0.0; 3]; n],
        }
    }
}

fn soft_clip(x: f32) -> f32 {
    10.0 * (x / 10.0).tanh()
}
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn node_features(
    gradient: &[[f32; 3]],
    pinned: &[bool],
    history: &History,
    masked: &mut [[f32; 3]],
    features: &mut Array2<f32>,
) {
    let mut peak = 0.0_f32;
    let mut free = 0usize;
    for ((dest, grad), pin) in masked.iter_mut().zip(gradient).zip(pinned) {
        *dest = if *pin {
            [0.0; 3]
        } else {
            free += 1;
            *grad
        };
        for x in dest {
            peak = peak.max(x.abs());
        }
    }
    // Scale before squaring so finite gradients near f32::MAX can be normalized.
    let rms = if peak == 0.0 {
        f32::MIN_POSITIVE
    } else {
        let squares: f32 = masked.iter().flatten().map(|x| (x / peak).powi(2)).sum();
        (peak * (squares / (3 * free) as f32).max(f32::MIN_POSITIVE).sqrt()).max(f32::MIN_POSITIVE)
    };
    let step = history.log_scale.map(|x| x.exp().max(f32::MIN_POSITIVE));
    for (i, mut row) in features.rows_mut().into_iter().enumerate() {
        if pinned[i] {
            row.fill(0.0);
            continue;
        }
        for axis in 0..3 {
            row[axis] = soft_clip(masked[i][axis] / rms);
            row[3 + axis] = soft_clip(history.last_gradient[i][axis] / rms);
            row[6 + axis] = soft_clip(history.last_update[i][axis] / step[axis]);
        }
    }
}

/// Read-only weights for the width-96, single-block NeDO network.
pub struct LearnedOptimizer {
    input: Linear,
    encoded: Linear,
    norm1: LayerNorm,
    projection: Linear,
    norm2: LayerNorm,
    expand: Linear,
    contract: Linear,
    output_norm: LayerNorm,
    direction_hidden: Linear,
    direction: Linear,
    scale_hidden: Linear,
    scale: Linear,
}

impl LearnedOptimizer {
    /// Evaluate one iteration for one mesh. The caller owns the physical state
    /// and decides how much of the proposed displacement is accepted.
    pub fn predict<'a>(
        &self,
        graph: &MeshGraph,
        gradient: &[[f32; 3]],
        pinned: &[bool],
        history: &History,
        w: &'a mut Workspace,
    ) -> Result<Prediction<'a>, Error> {
        let n = graph.vertices();
        if [
            gradient.len(),
            pinned.len(),
            history.last_gradient.len(),
            history.last_update.len(),
            w.update.len(),
        ]
        .iter()
        .any(|&len| len != n)
        {
            return Err(Error(
                "graph, inputs and workspace must have the same vertex count".into(),
            ));
        }
        if !gradient
            .iter()
            .chain(&history.last_gradient)
            .chain(&history.last_update)
            .flatten()
            .chain(&history.log_scale)
            .all(|v| v.is_finite())
        {
            return Err(Error("non-finite network input".into()));
        }
        node_features(
            gradient,
            pinned,
            history,
            &mut w.masked_gradient,
            &mut w.features,
        );
        self.input.forward(&w.features, &mut w.hidden);
        w.hidden.mapv_inplace(silu);
        self.encoded.forward(&w.hidden, &mut w.residual);
        self.norm1.forward(&w.residual, &mut w.norm);
        graph.mean(&w.norm, &mut w.neighbors);
        self.projection.forward(&w.neighbors, &mut w.hidden);
        w.residual += &w.hidden;

        self.norm2.forward(&w.residual, &mut w.norm);
        // Share contiguous scratch across models and grow it only when needed.
        let width = self.expand.output_width();
        let len = n * width;
        if w.expanded.len() < len {
            w.expanded.resize(len, 0.0);
        }
        let mut expanded = ArrayViewMut2::from_shape((n, width), &mut w.expanded[..len]).unwrap();
        self.expand.forward(&w.norm, &mut expanded);
        expanded
            .mapv_inplace(|x| 0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2)));
        self.contract.forward(&expanded, &mut w.hidden);
        w.residual += &w.hidden;
        self.output_norm.forward(&w.residual, &mut w.norm);

        self.direction_hidden.forward(&w.norm, &mut w.hidden);
        w.hidden.mapv_inplace(silu);
        self.direction.forward(&w.hidden, &mut w.directions);
        w.pooled.fill(0.0);
        for row in w.norm.rows() {
            w.pooled.row_mut(0).scaled_add(1.0, &row);
        }
        w.pooled /= n as f32;
        self.scale_hidden.forward(&w.pooled, &mut w.scale_hidden);
        w.scale_hidden.mapv_inplace(silu);
        self.scale.forward(&w.scale_hidden, &mut w.scale);
        let log_scale = std::array::from_fn(|axis| {
            history.log_scale[axis] + (2.0 * (w.scale[[0, axis]] * 0.5).tanh() - 1.0)
        });
        let scale = log_scale.map(f32::exp);
        if !scale.iter().all(|x| x.is_finite()) {
            return Err(Error("non-finite predicted step scale".into()));
        }
        for (update, direction) in w.update.iter_mut().zip(w.directions.rows()) {
            *update = std::array::from_fn(|axis| scale[axis] * direction[axis].tanh());
            if !update.iter().all(|x| x.is_finite()) {
                return Err(Error("non-finite predicted displacement".into()));
            }
        }
        Ok(Prediction {
            update: &w.update,
            masked_gradient: &w.masked_gradient,
            log_scale,
        })
    }
}
