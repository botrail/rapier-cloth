use super::*;
use crate::{Cloth, ClothMaterial, ClothModel, LearnedOptimizer, StepSettings};
use serde::Deserialize;

type Points = Vec<[f32; 3]>;

#[derive(Deserialize)]
struct Fixture {
    rest: Points,
    faces: Vec<[usize; 3]>,
    velocities: Points,
    dt: f32,
    activation_radius: f32,
    stiffness: f32,
    friction_eps: f32,
    sphere_center: [f32; 3],
    sphere_radius: f32,
    probes: Vec<Probe>,
    cases: Vec<Case>,
}
#[derive(Deserialize)]
struct Probe {
    name: String,
    previous: Points,
    candidate: Points,
    gradient: Points,
    normal_energy: f32,
    friction_work: f32,
}
#[derive(Deserialize)]
struct Case {
    iterations: usize,
    name: String,
    friction: f32,
    frames: Vec<Frame>,
}
#[derive(Deserialize)]
struct CommonContact {
    gradient: Points,
    normal_energy: f32,
    friction_work: f32,
}
#[derive(Deserialize)]
struct Frame {
    analytic_contact: CommonContact,
    positions: Points,
    velocities: Points,
    normal_energy: f32,
    friction_work: f32,
    residual_rms: f32,
}

impl Fixture {
    fn read() -> Self {
        serde_json::from_str(include_str!("../../tests/fixtures/fixed_contact.json")).unwrap()
    }

    fn obstacle(&self, name: &str) -> FixedObstacle {
        match name {
            "sphere_friction" => FixedObstacle::Sphere {
                center: self.sphere_center,
                radius: self.sphere_radius,
            },
            "floor_free" | "floor_friction" => FixedObstacle::Floor { height: 0.0 },
            _ => panic!("unrecognized reference case: {name}"),
        }
    }

    fn law(&self, friction: f32) -> BodyContactSettings {
        BodyContactSettings {
            activation_radius: self.activation_radius,
            stiffness: self.stiffness,
            friction,
            friction_eps: self.friction_eps,
        }
    }

    fn cloth(&self) -> Cloth {
        let model = ClothModel::new(&self.rest, &self.faces, ClothMaterial::default()).unwrap();
        Cloth::new(
            model,
            self.rest.clone(),
            self.velocities.clone(),
            vec![false; self.rest.len()],
        )
        .unwrap()
    }
}

fn max_distance(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&p, &q)| Vec3::from_array(p).distance(Vec3::from_array(q)))
        .fold(0.0, f32::max)
}

#[test]
fn common_state_load_and_slip_match_cuda_kernels() {
    let f = Fixture::read();
    assert_eq!(f.probes.len(), 2);
    for probe in &f.probes {
        let contact = FixedContacts::prepare(
            &probe.previous,
            &[f.obstacle(&probe.name)],
            f.law(0.6),
            f.dt,
        )
        .unwrap();
        let mut g = vec![[0.0; 3]; probe.previous.len()];
        let report = contact.accumulate(&probe.candidate, &mut g).unwrap();
        let error = max_distance(&g, &probe.gradient);
        eprintln!(
            "{}: max vertex contact gradient error {error:e} N",
            probe.name
        );
        assert_eq!(report.active_pairs, 7);
        assert!(error < 5e-6);
        assert!((report.normal_energy - probe.normal_energy).abs() < 5e-9);
        assert!((report.friction_work - probe.friction_work).abs() < 2e-9);
    }
}

#[test]
fn contact_law_matches_at_all_cuda_trajectory_states() {
    let f = Fixture::read();
    let (mut force, mut energy, mut work) = (0.0_f32, 0.0_f32, 0.0_f32);
    let mut count = 0;
    for case in &f.cases {
        let mut previous = &f.rest;
        for frame in &case.frames {
            let contacts = FixedContacts::prepare(
                previous,
                &[f.obstacle(&case.name)],
                f.law(case.friction),
                f.dt,
            )
            .unwrap();
            let mut gradient = vec![[0.0; 3]; previous.len()];
            let actual = contacts
                .accumulate(&frame.positions, &mut gradient)
                .unwrap();
            let reference = &frame.analytic_contact;
            force = force.max(max_distance(&gradient, &reference.gradient));
            energy = energy.max((actual.normal_energy - reference.normal_energy).abs());
            work = work.max((actual.friction_work - reference.friction_work).abs());
            previous = &frame.positions;
            count += 1;
        }
    }
    assert_eq!(count, 72);
    eprintln!(
        "common states: {force:e} N contact gradient, {energy:e} J normal, {work:e} J friction"
    );
    assert!(force < 5e-6 && energy < 5e-9 && work < 2e-9);
}

#[test]
fn landing_and_sliding_match_cuda_trajectories() {
    let f = Fixture::read();
    let net = LearnedOptimizer::pretrained().unwrap();
    assert_eq!(f.cases.len(), 4);
    let area: f32 = f
        .faces
        .iter()
        .map(|&face| {
            let [a, b, c] = face.map(|i| Vec3::from_array(f.rest[i]));
            (b - a).cross(c - a).length() * 0.5
        })
        .sum();
    let mass = ClothMaterial::default().density * area;
    let weight = mass * StepSettings::default().gravity;
    let mean_vertex_weight = weight / f.rest.len() as f32;
    let [vx, vy, vz] = f.velocities[0];
    let normal_kinetic = 0.5 * mass * vy * vy;
    let tangent_kinetic = 0.5 * mass * (vx * vx + vz * vz);
    let band = f.activation_radius;
    let mut outside_limits = Vec::new();
    for case in &f.cases {
        let step = StepSettings {
            dt: f.dt,
            iterations: case.iterations,
            ..Default::default()
        };
        let mut cloth = f.cloth();
        let obstacle = f.obstacle(&case.name);
        let (mut position, mut velocity, mut residual, mut normal_energy, mut friction_work) =
            (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
        let mut min_gap = f32::INFINITY;
        let mut had_contact = false;
        let mut had_friction = false;
        assert_eq!(case.frames.len(), 18);
        for (i, frame) in case.frames.iter().enumerate() {
            let out = cloth
                .step_with_contacts(&net, step, &[obstacle], f.law(case.friction))
                .unwrap();
            assert_eq!(
                out.contact.active_pairs > 0,
                frame.normal_energy > 0.0,
                "{} step {}",
                case.name,
                i + 1
            );
            if i == 0 {
                assert_eq!(out.contact.active_pairs, 0);
            }
            had_contact |= out.contact.active_pairs > 0;
            had_friction |= out.contact.friction_work > 0.0;
            position = position.max(max_distance(cloth.positions(), &frame.positions));
            velocity = velocity.max(max_distance(cloth.velocities(), &frame.velocities));
            residual = residual.max((out.cloth.residual_rms - frame.residual_rms).abs());
            normal_energy =
                normal_energy.max((out.contact.normal_energy - frame.normal_energy).abs());
            friction_work =
                friction_work.max((out.contact.friction_work - frame.friction_work).abs());
            for &p in cloth.positions() {
                let gap = match obstacle {
                    FixedObstacle::Floor { height } => p[1] - height,
                    FixedObstacle::Sphere { radius, center } => {
                        Vec3::from_array(p).distance(Vec3::from_array(center)) - radius
                    }
                };
                min_gap = min_gap.min(gap);
            }
        }
        let travel = cloth
            .positions()
            .iter()
            .zip(&f.rest)
            .map(|(x, r)| x[0] - r[0])
            .sum::<f32>()
            / f.rest.len() as f32;
        eprintln!(
            "{} ({} iterations): max differences {position:e} m, {velocity:e} m/s, {residual:e} N, {normal_energy:e} J normal, {friction_work:e} J friction; minimum gap {min_gap:e} m, travel {travel:e} m",
            case.name, case.iterations
        );
        assert!(had_contact && had_friction == (case.friction > 0.0));
        assert!(min_gap > 0.0 && min_gap < f.activation_radius);
        // Independent trajectories can diverge at impact even when the force
        // laws agree at shared inputs. Scale their error limits to the sheet
        // weight, initial kinetic energy and 2 mm contact band of this scene.
        let (p_tol, v_tol, r_tol, e_tol, w_tol) = match (case.name.as_str(), case.iterations) {
            ("floor_free", 30) => (band / 2.0, vx / 4.0, weight, normal_kinetic / 4.0, 0.0),
            ("floor_friction", 30) => (
                band / 2.0,
                vx,
                3.0 * weight,
                normal_kinetic / 4.0,
                tangent_kinetic,
            ),
            ("floor_friction", 90) => (
                band / 40.0,
                band / (40.0 * step.dt),
                2.0 * mean_vertex_weight,
                normal_kinetic / 20.0,
                tangent_kinetic / 20.0,
            ),
            ("sphere_friction", 30) => (
                band / 8.0,
                band / (8.0 * step.dt),
                2.0 * mean_vertex_weight,
                normal_kinetic / 10.0,
                tangent_kinetic / 10.0,
            ),
            _ => panic!("unexpected CUDA fixture"),
        };
        if position > p_tol
            || velocity > v_tol
            || residual > r_tol
            || normal_energy > e_tol
            || friction_work > w_tol
        {
            outside_limits.push((&case.name, case.iterations));
        }

        if case.name == "floor_free" {
            let free_travel = vx * step.dt * case.frames.len() as f32;
            assert!((travel - free_travel).abs() < 0.05 * free_travel);
        }
        if case.name == "floor_friction" {
            assert!(travel < 0.003 && travel > 0.001);
        }
    }
    assert!(
        outside_limits.is_empty(),
        "out-of-tolerance rollouts: {outside_limits:?}"
    );
}

#[test]
fn frozen_planes_add_per_obstacle_and_regularize_zero_slip() {
    let previous = [[0.0, 0.0, 0.0]];
    let floor = FixedObstacle::Floor { height: 0.0 };
    let sphere = FixedObstacle::Sphere {
        center: [0.0, -1.0, 0.0],
        radius: 1.0,
    };
    let law = BodyContactSettings::default();
    for candidate in [previous, [[0.1, 0.0, 0.0]]] {
        let mut one = [[0.0; 3]];
        let floor_report = FixedContacts::prepare(&previous, &[floor], law, 0.01)
            .unwrap()
            .accumulate(&candidate, &mut one)
            .unwrap();
        let mut both = [[0.0; 3]];
        let combined = FixedContacts::prepare(&previous, &[floor, sphere], law, 0.01)
            .unwrap()
            .accumulate(&candidate, &mut both)
            .unwrap();
        assert_eq!(combined.active_pairs, 2);
        assert_eq!(combined.normal_energy, 2.0 * floor_report.normal_energy);
        assert_eq!(combined.friction_work, 2.0 * floor_report.friction_work);
        assert_eq!(both[0], one[0].map(|v| v * 2.0));
        assert_eq!(floor_report.friction_work == 0.0, candidate == previous);
    }
}

#[test]
fn invalid_contact_does_not_advance_state_or_history() {
    let f = Fixture::read();
    let net = LearnedOptimizer::pretrained().unwrap();
    let mut a = f.cloth();
    let mut b = f.cloth();
    let step = StepSettings::default();
    let floor = FixedObstacle::Floor { height: 0.0 };
    for cloth in [&mut a, &mut b] {
        cloth
            .step_with_contacts(&net, step, &[floor], f.law(0.6))
            .unwrap();
    }
    let bad = FixedObstacle::Sphere {
        center: [0.0; 3],
        radius: 0.0,
    };
    assert!(
        a.step_with_contacts(&net, step, &[bad], f.law(0.6))
            .is_err()
    );
    assert!(
        a.step_with_contacts(&net, step, &[floor], f.law(-0.1))
            .is_err()
    );
    // Overflow after the obstacle has been prepared exercises a failed solve.
    assert!(
        a.step_with_contacts(
            &net,
            step,
            &[FixedObstacle::Floor { height: 1e30 }],
            f.law(0.6)
        )
        .is_err()
    );
    for cloth in [&mut a, &mut b] {
        cloth
            .step_with_contacts(&net, step, &[floor], f.law(0.6))
            .unwrap();
    }
    assert_eq!(a.positions(), b.positions());
    assert_eq!(a.velocities(), b.velocities());
}

#[test]
fn pins_hold_against_contact_and_residual_excludes_pin_reactions() {
    let f = Fixture::read();
    let model = ClothModel::new(&f.rest, &f.faces, ClothMaterial::default()).unwrap();
    let mut cloth = Cloth::new(model, f.rest.clone(), f.velocities, vec![true; 9]).unwrap();
    let out = cloth
        .step_with_contacts(
            &LearnedOptimizer::pretrained().unwrap(),
            StepSettings::default(),
            &[FixedObstacle::Floor { height: 0.003 }],
            BodyContactSettings::default(),
        )
        .unwrap();
    assert_eq!(out.contact.active_pairs, 9);
    assert!(out.contact.normal_energy > 0.0);
    assert_eq!(out.contact.friction_work, 0.0);
    assert_eq!(out.cloth.residual_rms, 0.0);
    assert_eq!(cloth.positions(), f.rest);
}

#[test]
fn sphere_center_and_interior_use_an_outward_normal() {
    let sphere = FixedObstacle::Sphere {
        center: [1.0, 2.0, 3.0],
        radius: 1.0,
    };
    let center = Vec3::new(1.0, 2.0, 3.0);
    let plane = sphere.project(center).unwrap();
    assert_eq!(plane.normal, Vec3::Y);
    assert_eq!(plane.point, center + Vec3::Y);
    let inside = sphere.project(center - 0.5 * Vec3::X).unwrap();
    assert_eq!(inside.normal, -Vec3::X);
    assert_eq!(inside.point, center - Vec3::X);
}
