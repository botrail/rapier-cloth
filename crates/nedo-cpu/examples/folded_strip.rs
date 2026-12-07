//! Drive the free end of a folded cloth toward its pinned lower layer.
#[path = "folded_strip/measure.rs"]
mod measure;
use nedo_cpu::{
    Cloth, ClothMaterial, ClothModel, LearnedOptimizer, SelfContactSettings, StepSettings,
};
use std::time::Instant;

fn main() -> Result<(), nedo_cpu::Error> {
    let mut rest = Vec::new();
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut pinned = Vec::new();
    let mut velocities = Vec::new();
    for row in 0..3 {
        for col in 0..7 {
            let x = 0.02 * col as f64;
            let z = 0.02 * row as f64 + 0.0007 * col as f64;
            rest.push([x as f32, 0.0, z as f32]);
            positions.push(
                match col {
                    0..=2 => [x, 0.0, z],
                    3 => [x, 0.0019, z],
                    _ => [0.1223 - x, 0.0037, z + 0.0013],
                }
                .map(|v| v as f32),
            );
            pinned.push(col < 3);
            velocities.push(if col > 3 {
                [0.08, -1.8, 0.02]
            } else {
                [0.0; 3]
            });
            if col < 6 && row < 2 {
                let i = row * 7 + col;
                faces.extend([[i, i + 7, i + 8], [i, i + 8, i + 1]]);
            }
        }
    }
    let net = LearnedOptimizer::pretrained()?;
    let step = StepSettings {
        iterations: 12,
        gravity: 0.0,
        ..Default::default()
    };
    let upper: Vec<_> = velocities.iter().map(|v| v[1] < 0.0).collect();
    let new_cloth = || {
        let model = ClothModel::new(
            &rest,
            &faces,
            ClothMaterial {
                edge_ke: 1e-5,
                ..Default::default()
            },
        )?;
        Cloth::new(model, positions.clone(), velocities.clone(), pinned.clone())
    };
    println!(
        "dat,step,min_upper_y_mm,intersecting_face_pairs,upper_vertices_crossing_base,max_layer_penetration_mm,residual_rms_N,active_vt,active_ee,normal_energy_J,friction_work_J,truncated_vertex_updates,snapshot_refreshes"
    );
    for gamma in [None, Some(0.85)] {
        let mut cloth = new_cloth()?;
        let law = SelfContactSettings {
            dat_gamma: gamma,
            stiffness: 150.0,
            friction: 0.45,
            query_radius: 0.023,
            ..Default::default()
        };
        for frame in 1..=5 {
            let previous = cloth.positions().to_vec();
            let out = cloth.step_with_self_contact(&net, step, &[], Default::default(), law)?;
            let height = cloth
                .positions()
                .iter()
                .zip(&velocities)
                .filter(|(_, v)| v[1] < 0.0)
                .map(|(p, _)| p[1])
                .fold(f32::INFINITY, f32::min);
            let (intersections, crossed, depth) =
                measure::geometry(&previous, cloth.positions(), &faces, &pinned, &upper);
            let s = out.self_contact;
            println!(
                "{},{frame},{:.4},{intersections},{crossed},{:.4},{:.5e},{},{},{:.5e},{:.5e},{},{}",
                gamma.is_some(),
                height * 1000.0,
                1000.0 * depth,
                out.cloth.residual_rms,
                s.active_vt,
                s.active_ee,
                s.normal_energy,
                s.friction_work,
                out.dat.truncated_vertex_updates,
                out.dat.snapshot_refreshes
            );
        }
        // Replay the same first physical step to find the earliest fixed
        // iteration budget meeting the residual. Time that budget separately.
        let target = 0.001;
        let mut first = None;
        for iterations in 1..=96 {
            let budget = StepSettings { iterations, ..step };
            let r =
                new_cloth()?.step_with_self_contact(&net, budget, &[], Default::default(), law)?;
            if r.cloth.residual_rms <= target {
                first = Some((budget, r.cloth.residual_rms));
                break;
            }
        }
        if let Some((budget, residual)) = first {
            let mut samples = Vec::new();
            for _ in 0..15 {
                let mut cloth = new_cloth()?;
                let now = Instant::now();
                cloth.step_with_self_contact(&net, budget, &[], Default::default(), law)?;
                samples.push(now.elapsed());
            }
            samples.sort_unstable();
            eprintln!(
                "dat={} first step to {target} N: {} iterations, {:.5e} N, median {:.3} ms (15 runs)",
                gamma.is_some(),
                budget.iterations,
                residual,
                samples[7].as_secs_f64() * 1000.0
            );
        } else {
            eprintln!(
                "dat={} first step did not reach {target} N in 96 iterations",
                gamma.is_some()
            );
        }
    }
    Ok(())
}
