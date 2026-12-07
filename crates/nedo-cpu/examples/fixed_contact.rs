//! Slide a falling sheet across a fixed floor and a fixed sphere.
use nedo_cpu::{
    BodyContactSettings, Cloth, ClothMaterial, ClothModel, FixedObstacle, LearnedOptimizer,
    StepSettings,
};

fn main() -> Result<(), nedo_cpu::Error> {
    let rest: Vec<_> = (0..9)
        .map(|i| {
            [
                0.025 * ((i % 3) as f32 - 1.0) + 0.004,
                0.004,
                0.025 * ((i / 3) as f32 - 1.0) + 0.001,
            ]
        })
        .collect();
    let faces: Vec<_> = [0, 1, 3, 4]
        .into_iter()
        .flat_map(|i| [[i, i + 3, i + 4], [i, i + 4, i + 1]])
        .collect();
    let net = LearnedOptimizer::pretrained()?;
    let floor = FixedObstacle::Floor { height: 0.0 };
    let sphere = FixedObstacle::Sphere {
        center: [0.0, -0.12, 0.0],
        radius: 0.12,
    };
    println!(
        "body,friction,iterations,step,time_s,x_travel_mm,active_pairs,normal_energy_J,friction_work_J,residual_N"
    );
    for (name, shape, friction, iterations) in [
        ("floor", floor, 0.0, 30),
        ("floor", floor, 0.6, 30),
        ("floor", floor, 0.6, 90),
        ("sphere", sphere, 0.6, 30),
    ] {
        let model = ClothModel::new(&rest, &faces, ClothMaterial::default())?;
        let mut cloth = Cloth::new(
            model,
            rest.clone(),
            vec![[0.18, -0.2, 0.015]; 9],
            vec![false; 9],
        )?;
        let settings = StepSettings {
            iterations,
            ..Default::default()
        };
        let contact = BodyContactSettings {
            stiffness: 250.0,
            friction,
            ..Default::default()
        };
        for step in 1..=18 {
            let report = cloth.step_with_contacts(&net, settings, &[shape], contact)?;
            let travel = cloth
                .positions()
                .iter()
                .zip(&rest)
                .map(|(x, r)| x[0] - r[0])
                .sum::<f32>()
                / rest.len() as f32;
            println!(
                "{name},{friction},{iterations},{step},{:.6},{:.4},{},{:.5e},{:.5e},{:.5e}",
                step as f32 * settings.dt,
                1000.0 * travel,
                report.contact.active_pairs,
                report.contact.normal_energy,
                report.contact.friction_work,
                report.cloth.residual_rms
            );
        }
    }
    Ok(())
}
