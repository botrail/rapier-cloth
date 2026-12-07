//! Drive the free end of a folded cloth toward its pinned lower layer.
use nedo_cpu::{
    Cloth, ClothMaterial, ClothModel, LearnedOptimizer, SelfContactSettings, StepSettings,
};

fn main() -> Result<(), nedo_cpu::Error> {
    let mut rest = Vec::new();
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut pinned = Vec::new();
    let mut velocities = Vec::new();
    for row in 0..3 {
        for col in 0..7 {
            let x = 0.02 * col as f32;
            let z = 0.02 * row as f32 + 0.0007 * col as f32;
            rest.push([x, 0.0, z]);
            positions.push(match col {
                0..=2 => [x, 0.0, z],
                3 => [x, 0.0019, z],
                _ => [0.1223 - x, 0.0037, z + 0.0013],
            });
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
    println!(
        "dat,step,min_upper_y_mm,active_vt,active_ee,normal_energy_J,friction_work_J,truncated_vertex_updates,snapshot_refreshes"
    );
    for gamma in [None, Some(0.85)] {
        let model = ClothModel::new(
            &rest,
            &faces,
            ClothMaterial {
                edge_ke: 1e-5,
                ..Default::default()
            },
        )?;
        let mut cloth = Cloth::new(model, positions.clone(), velocities.clone(), pinned.clone())?;
        let law = SelfContactSettings {
            dat_gamma: gamma,
            stiffness: 150.0,
            friction: 0.45,
            query_radius: 0.023,
            ..Default::default()
        };
        for frame in 1..=5 {
            let out = cloth.step_with_self_contact(&net, step, &[], Default::default(), law)?;
            let height = cloth
                .positions()
                .iter()
                .zip(&velocities)
                .filter(|(_, v)| v[1] < 0.0)
                .map(|(p, _)| p[1])
                .fold(f32::INFINITY, f32::min);
            let s = out.self_contact;
            println!(
                "{},{frame},{:.4},{},{},{:.5e},{:.5e},{},{}",
                gamma.is_some(),
                height * 1000.0,
                s.active_vt,
                s.active_ee,
                s.normal_energy,
                s.friction_work,
                out.dat.truncated_vertex_updates,
                out.dat.snapshot_refreshes
            );
        }
    }
    Ok(())
}
