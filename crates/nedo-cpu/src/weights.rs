//! Weight layout and CPU implementations of the upstream dense layers.
use ndarray::{Array2, ArrayBase, Data, DataMut, Ix2, linalg::general_mat_mul};
use safetensors::{Dtype, SafeTensors};

use crate::{Error, LearnedOptimizer, NedoModel, WIDTH};

pub(crate) struct Linear {
    weights: Array2<f32>,
    bias: Vec<f32>,
}

pub(crate) struct LayerNorm {
    gain: Vec<f32>,
    bias: Vec<f32>,
}

fn values(tensors: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>, Error> {
    let tensor = tensors.tensor(name).map_err(|err| Error(err.to_string()))?;
    if tensor.dtype() != Dtype::F32 || tensor.shape() != shape {
        return Err(Error(format!("expected F32 {shape:?} for {name}")));
    }
    let values: Vec<_> = tensor
        .data()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    if !values.iter().all(|x| x.is_finite()) {
        return Err(Error(format!("non-finite weight in {name}")));
    }
    Ok(values)
}

impl Linear {
    fn load(
        tensors: &SafeTensors<'_>,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self, Error> {
        let data = values(tensors, &format!("{name}.weight"), &[output, input])?;
        let weights = Array2::from_shape_vec((output, input), data).unwrap();
        Ok(Self {
            weights: weights.t().as_standard_layout().into_owned(),
            bias: values(tensors, &format!("{name}.bias"), &[output])?,
        })
    }

    pub(crate) fn output_width(&self) -> usize {
        self.bias.len()
    }

    pub(crate) fn forward(
        &self,
        input: &ArrayBase<impl Data<Elem = f32>, Ix2>,
        output: &mut ArrayBase<impl DataMut<Elem = f32>, Ix2>,
    ) {
        general_mat_mul(1.0, input, &self.weights, 0.0, output);
        for mut row in output.rows_mut() {
            for (value, bias) in row.iter_mut().zip(&self.bias) {
                *value += bias;
            }
        }
    }
}

impl LayerNorm {
    fn load(tensors: &SafeTensors<'_>, name: &str) -> Result<Self, Error> {
        Ok(Self {
            gain: values(tensors, &format!("{name}.weight"), &[WIDTH])?,
            bias: values(tensors, &format!("{name}.bias"), &[WIDTH])?,
        })
    }

    pub(crate) fn forward(&self, input: &Array2<f32>, output: &mut Array2<f32>) {
        for (row, mut dest) in input.rows().into_iter().zip(output.rows_mut()) {
            let mean = row.sum() / WIDTH as f32;
            let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / WIDTH as f32;
            let inv_std = (variance + 1e-5).sqrt().recip();
            for i in 0..WIDTH {
                dest[i] = (row[i] - mean) * inv_std * self.gain[i] + self.bias[i];
            }
        }
    }
}

impl LearnedOptimizer {
    /// Load the FP32 safetensors produced by the reference exporter.
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self, Error> {
        let t = SafeTensors::deserialize(bytes).map_err(|err| Error(err.to_string()))?;
        if t.len() != 24 {
            return Err(Error(
                "expected 24 tensors for the width-96, depth-1 network".into(),
            ));
        }
        let expand = t
            .tensor("blocks.0.mlp.0.weight")
            .map_err(|err| Error(err.to_string()))?;
        let intermediate = match expand.shape() {
            &[width @ (192 | 384), WIDTH] => width,
            shape => {
                return Err(Error(format!(
                    "expected [192, 96] or [384, 96] for blocks.0.mlp.0.weight, got {shape:?}"
                )));
            }
        };
        Ok(Self {
            input: Linear::load(&t, "input_encoder.0", 9, WIDTH)?,
            encoded: Linear::load(&t, "input_encoder.2", WIDTH, WIDTH)?,
            norm1: LayerNorm::load(&t, "blocks.0.norm1")?,
            projection: Linear::load(&t, "blocks.0.projection", WIDTH, WIDTH)?,
            norm2: LayerNorm::load(&t, "blocks.0.norm2")?,
            expand: Linear::load(&t, "blocks.0.mlp.0", WIDTH, intermediate)?,
            contract: Linear::load(&t, "blocks.0.mlp.2", intermediate, WIDTH)?,
            output_norm: LayerNorm::load(&t, "output_norm")?,
            direction_hidden: Linear::load(&t, "direction_head.0", WIDTH, WIDTH)?,
            direction: Linear::load(&t, "direction_head.2", WIDTH, 3)?,
            scale_hidden: Linear::load(&t, "scale_head.0", WIDTH, WIDTH)?,
            scale: Linear::load(&t, "scale_head.2", WIDTH, 3)?,
        })
    }

    /// Load the converted 2026-12-05 research checkpoint embedded in this crate.
    pub fn pretrained() -> Result<Self, Error> {
        NedoModel::Full.load()
    }
}

impl NedoModel {
    /// Load the selected FP32 checkpoint embedded in this crate.
    pub fn load(self) -> Result<LearnedOptimizer, Error> {
        let bytes: &[u8] = match self {
            Self::Full => include_bytes!("../assets/nedo-f32.safetensors"),
            Self::Compact => include_bytes!("../assets/nedo-f32-compact.safetensors"),
        };
        LearnedOptimizer::from_safetensors(bytes)
    }
}
