use nedo_cpu::{
    ClothMaterial, ClothModel, ContactFreeCloth, EnergyTerms, LearnedOptimizer, StepSettings,
};
use serde::Deserialize;

type Points = Vec<[f32; 3]>;

#[derive(Deserialize)]
struct Terms {
    inertia: f32,
    gravity: f32,
    stretching: f32,
    bending: f32,
}
impl Terms {
    fn errors(&self, e: EnergyTerms) -> [f32; 4] {
        [
            (self.inertia - e.inertia).abs(),
            (self.gravity - e.gravity).abs(),
            (self.stretching - e.stretching).abs(),
            (self.bending - e.bending).abs(),
        ]
    }
}
#[derive(Deserialize)]
struct Probe {
    positions: Points,
    energy: Terms,
    gradient: Points,
}
#[derive(Deserialize)]
struct Frame {
    inertial: Points,
    positions: Points,
    velocities: Points,
    energy: Terms,
    residual_rms: f32,
}
#[derive(Deserialize)]
struct Rollout {
    iterations: usize,
    frames: Vec<Frame>,
}
#[derive(Deserialize)]
struct Material {
    density: f32,
    tri_ke: f32,
    tri_ka: f32,
    edge_ke: f32,
}
#[derive(Deserialize)]
struct Fixture {
    rest: Points,
    faces: Vec<[usize; 3]>,
    pinned: Vec<bool>,
    initial_velocities: Points,
    dt: f32,
    gravity: f32,
    damping_rate: f32,
    material: Material,
    probe: Probe,
    rollouts: Vec<Rollout>,
}
fn fixture() -> Fixture {
    serde_json::from_str(include_str!("fixtures/contact_free.json")).unwrap()
}
impl Fixture {
    fn model(&self) -> ClothModel {
        ClothModel::new(
            &self.rest,
            &self.faces,
            ClothMaterial {
                density: self.material.density,
                tri_ke: self.material.tri_ke,
                tri_ka: self.material.tri_ka,
                edge_ke: self.material.edge_ke,
            },
        )
        .unwrap()
    }
    fn settings(&self, iterations: usize) -> StepSettings {
        StepSettings {
            dt: self.dt,
            gravity: self.gravity,
            damping_rate: self.damping_rate,
            iterations,
        }
    }
    fn cloth(&self) -> ContactFreeCloth {
        ContactFreeCloth::new(
            self.model(),
            self.rest.clone(),
            self.initial_velocities.clone(),
            self.pinned.clone(),
        )
        .unwrap()
    }
}
fn max_distance(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(p, q)| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f32>().sqrt())
        .fold(0.0, f32::max)
}

#[test]
fn deformed_surface_matches_warp_energy_and_gradient() {
    let f = fixture();
    let mut g = vec![[0.0; 3]; f.rest.len()];
    let energy = f
        .model()
        .evaluate(&f.probe.positions, &f.rest, f.dt, f.gravity, &mut g)
        .unwrap();
    let errors = f.probe.energy.errors(energy);
    let grad_error = max_distance(&g, &f.probe.gradient);
    eprintln!("probe energy errors (J) {errors:?}, maximum vertex gradient error {grad_error:e} N");
    assert!(errors.iter().all(|e| *e < 1e-7));
    assert!(grad_error < 3e-6);
}

#[test]
fn fixed_edge_rollout_matches_cuda_reference() {
    let f = fixture();
    let net = LearnedOptimizer::pretrained().unwrap();
    assert_eq!(
        f.rollouts.iter().map(|r| r.iterations).collect::<Vec<_>>(),
        [5, 30]
    );
    for rollout in &f.rollouts {
        let mut cloth = f.cloth();
        let (mut pos, mut vel, mut residual, mut energy) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
        assert_eq!(rollout.frames.len(), 12);
        for (i, frame) in rollout.frames.iter().enumerate() {
            let report = cloth.step(&net, f.settings(rollout.iterations)).unwrap();
            pos = pos.max(max_distance(cloth.positions(), &frame.positions));
            vel = vel.max(max_distance(cloth.velocities(), &frame.velocities));
            residual = residual.max((report.residual_rms - frame.residual_rms).abs());
            for e in frame.energy.errors(report.energy) {
                energy = energy.max(e);
            }
            if i == 0 {
                assert!(
                    pos < 1e-6 && vel < 2e-4 && residual < 1e-5,
                    "first step differs for {} iterations",
                    rollout.iterations
                );
                eprintln!(
                    "{} iterations, first step: {pos:e} m, {vel:e} m/s, {residual:e} N",
                    rollout.iterations
                );
            }
            for (vertex, pin) in f.pinned.iter().enumerate() {
                if *pin {
                    assert_eq!(cloth.positions()[vertex], f.rest[vertex]);
                    assert_eq!(cloth.velocities()[vertex], [0.0; 3]);
                }
            }
        }
        eprintln!(
            "{} iterations, max differences over 12 steps: {pos:e} m, {vel:e} m/s, {residual:e} N, {energy:e} J",
            rollout.iterations
        );
        let (position_limit, velocity_limit, residual_limit, energy_limit) =
            if rollout.iterations == 30 {
                (1e-5, 6e-4, 2e-5, 1e-7)
            } else {
                // Five updates leave a measurable force residual on the CUDA
                // run too. Bound independent trajectories by that peak residual;
                // the same-state residual check below has a much tighter bound.
                let reference_peak = rollout
                    .frames
                    .iter()
                    .map(|f| f.residual_rms)
                    .fold(0.0_f32, f32::max);
                (2e-4, 0.04, reference_peak, 2e-6)
            };
        assert!(
            pos < position_limit
                && vel < velocity_limit
                && residual < residual_limit
                && energy < energy_limit
        );
    }
}

#[test]
fn energy_and_residual_at_each_cuda_state() {
    let f = fixture();
    let model = f.model();
    let mut gradient = vec![[0.0; 3]; f.rest.len()];
    let free = f.pinned.iter().filter(|pin| !**pin).count();
    let mut max_residual_error = 0.0_f32;
    let mut max_energy_error = 0.0_f32;
    for frame in f.rollouts.iter().flat_map(|rollout| &rollout.frames) {
        let terms = model
            .evaluate(
                &frame.positions,
                &frame.inertial,
                f.dt,
                f.gravity,
                &mut gradient,
            )
            .unwrap();
        let squared_force = gradient
            .iter()
            .zip(&f.pinned)
            .filter(|(_, pin)| !**pin)
            .flat_map(|(g, _)| g)
            .map(|x| x * x)
            .sum::<f32>();
        let residual = (squared_force / free as f32).sqrt();
        max_residual_error = max_residual_error.max((residual - frame.residual_rms).abs());
        for err in frame.energy.errors(terms) {
            max_energy_error = max_energy_error.max(err);
        }
    }
    eprintln!(
        "24 common states: maximum residual error {max_residual_error:e} N, energy error {max_energy_error:e} J"
    );
    assert!(max_residual_error < 1e-6 && max_energy_error < 5e-8);
}

#[test]
fn finite_differences_check_individual_energy_terms() {
    let rest = [
        [0.0, 0.0, 0.0],
        [0.9, 0.0, 0.0],
        [0.1, 0.0, 1.0],
        [1.1, 0.0, 0.9],
    ];
    let faces = [[0, 1, 2], [2, 1, 3]];
    let x = [
        [0.01, 0.05, 0.003],
        [1.2, 0.19, -0.03],
        [0.06, -0.06, 1.13],
        [1.19, -0.09, 0.93],
    ];
    // Isolate inertia, gravity, shear, area and bending. Keep the inertial
    // target at the probe point for the last four to zero its analytic gradient.
    for (term, (shear, area, bend, gravity)) in [
        (0., 0., 0., 0.),
        (0., 0., 0., 9.81),
        (10., 0., 0., 0.),
        (0., 20., 0., 0.),
        (0., 0., 0.7, 0.),
    ]
    .into_iter()
    .enumerate()
    {
        let material = ClothMaterial {
            density: 0.2,
            tri_ke: shear,
            tri_ka: area,
            edge_ke: bend,
        };
        let model = ClothModel::new(&rest, &faces, material).unwrap();
        let target = if term == 0 { &rest } else { &x };
        let mut g = [[0.; 3]; 4];
        model.evaluate(&x, target, 0.2, gravity, &mut g).unwrap();
        for i in 0..4 {
            for axis in 0..3 {
                let probe_energy = |sign: f32| {
                    let mut trial = x;
                    trial[i][axis] += sign * 5e-4;
                    let e = model
                        .evaluate(&trial, target, 0.2, gravity, &mut [[0.; 3]; 4])
                        .unwrap();
                    match term {
                        0 => e.inertia,
                        1 => e.gravity,
                        2 | 3 => e.stretching,
                        _ => e.bending,
                    }
                };
                let numerical = (probe_energy(1.) - probe_energy(-1.)) / 1e-3;
                assert!(
                    (numerical - g[i][axis]).abs() < 0.002 + 0.002 * g[i][axis].abs(),
                    "term {term}, vertex {i}, axis {axis}: {numerical} vs {}",
                    g[i][axis]
                );
            }
        }
    }
}

#[test]
fn failed_step_preserves_history_for_retry() {
    let f = fixture();
    let net = LearnedOptimizer::pretrained().unwrap();
    let (mut cloth, mut control) = (f.cloth(), f.cloth());
    for c in [&mut cloth, &mut control] {
        c.step(&net, f.settings(5)).unwrap();
    }
    assert!(
        cloth
            .step(
                &net,
                StepSettings {
                    dt: 1e-30,
                    ..f.settings(5)
                }
            )
            .is_err()
    );
    assert_eq!(cloth.positions(), control.positions());
    assert_eq!(cloth.velocities(), control.velocities());
    for c in [&mut cloth, &mut control] {
        c.step(&net, f.settings(5)).unwrap();
    }
    assert_eq!(cloth.positions(), control.positions());
    assert_eq!(cloth.velocities(), control.velocities());
}

#[test]
fn rejects_invalid_rest_mesh_and_handles_a_collapsed_current_hinge() {
    let rest = [
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 0., 1.],
        [1., 0., 1.],
        [0.5, 1., 0.],
    ];
    let material = ClothMaterial::default();
    for faces in [
        vec![[0, 0, 1]],
        vec![[0, 1, 5]],
        vec![[0, 1, 2], [2, 1, 0]],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    ] {
        assert!(ClothModel::new(&rest, &faces, material).is_err());
    }
    assert!(ClothModel::new(&rest, &[[0, 1, 2]], material).is_err()); // unused vertices
    let model = ClothModel::new(&rest[..4], &[[0, 1, 2], [2, 1, 3]], material).unwrap();
    let mut aligned = rest[..4].to_vec();
    aligned[2] = [0.5, 0., 0.];
    let mut gradient = [[0.; 3]; 4];
    let e = model
        .evaluate(&aligned, &aligned, 0.01, 0.0, &mut gradient)
        .unwrap();
    assert_eq!(e.bending, 0.0);
    assert!(e.stretching > 0.0);
    assert!(gradient.iter().flatten().all(|x| x.is_finite()));
}

#[test]
fn pinned_cloth_has_zero_free_residual() {
    let f = fixture();
    let mut cloth = ContactFreeCloth::new(
        f.model(),
        f.rest.clone(),
        vec![[0.5; 3]; f.rest.len()],
        vec![true; f.rest.len()],
    )
    .unwrap();
    let report = cloth
        .step(&LearnedOptimizer::pretrained().unwrap(), f.settings(5))
        .unwrap();
    assert_eq!(report.residual_rms, 0.0);
    assert_eq!(cloth.positions(), f.rest);
    assert!(cloth.velocities().iter().all(|v| *v == [0.; 3]));
}
