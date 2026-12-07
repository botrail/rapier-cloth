use super::*;
use crate::{
    BodyContactSettings, Cloth, ClothMaterial, FixedObstacle, LearnedOptimizer, StepSettings,
};
use serde::Deserialize;
type Points = Vec<[f32; 3]>;

#[derive(Deserialize)]
struct Fixture {
    rest: Points,
    faces: Vec<[usize; 3]>,
    initial: Points,
    velocities: Points,
    pinned: Vec<bool>,
    dt: f32,
    iterations: usize,
    query_radius: f32,
    vt: Vec<[usize; 2]>,
    ee: Vec<[usize; 2]>,
    candidate: Points,
    proposed: Points,
    probes: Vec<Probe>,
    translated: Points,
    refresh: bool,
    frames: Vec<Frame>,
}
#[derive(Deserialize)]
struct Probe {
    kind: String,
    gradient: Points,
    energy: f32,
    work: f32,
    projected: Points,
    refresh: bool,
}
#[derive(Deserialize)]
struct Frame {
    positions: Points,
    velocities: Points,
    energy: f32,
    work: f32,
}
impl Fixture {
    fn read() -> Self {
        serde_json::from_str(include_str!("../../tests/fixtures/self_contact.json")).unwrap()
    }
    fn law(&self) -> SelfContactSettings {
        SelfContactSettings {
            query_radius: self.query_radius,
            stiffness: 150.0,
            friction: 0.45,
            ..Default::default()
        }
    }
    fn model(&self) -> ClothModel {
        ClothModel::new(
            &self.rest,
            &self.faces,
            ClothMaterial {
                edge_ke: 1e-5,
                ..Default::default()
            },
        )
        .unwrap()
    }
    fn cloth(&self) -> Cloth {
        Cloth::new(
            self.model(),
            self.initial.clone(),
            self.velocities.clone(),
            self.pinned.clone(),
        )
        .unwrap()
    }
    fn step(&self) -> StepSettings {
        StepSettings {
            dt: self.dt,
            iterations: self.iterations,
            gravity: 0.0,
            ..Default::default()
        }
    }
}
fn max_difference(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&p, &q)| Vec3::from_array(p).distance(Vec3::from_array(q)))
        .fold(0.0, f32::max)
}

#[test]
fn folded_snapshot_matches_cuda_detection() {
    let f = Fixture::read();
    let model = f.model();
    let s = Snapshot::detect(&model, &f.initial, f.law()).unwrap();
    let mut expected = Vec::new();
    for [v, face] in f.vt {
        let [a, b, c] = f.faces[face];
        expected.push(Pair::Vt([v, a, b, c]));
    }
    for [i, j] in f.ee {
        let [a, b] = model.edges[i];
        let [c, d] = model.edges[j];
        expected.push(Pair::Ee([a, b, c, d]));
    }
    expected.sort_unstable();
    assert_eq!(s.pairs, expected);
}

#[test]
fn cuda_self_contact_forces_and_projection_by_feature() {
    let f = Fixture::read();
    let model = f.model();
    for probe in &f.probes {
        let mut s = Snapshot::detect(&model, &f.initial, f.law()).unwrap();
        s.pairs
            .retain(|p| matches!(p, Pair::Vt(_)) == (probe.kind == "vt"));
        let mut g = vec![[0.0; 3]; f.initial.len()];
        let out = s
            .accumulate(&f.candidate, &f.initial, f.dt, &mut g)
            .unwrap();
        let force = max_difference(&g, &probe.gradient);
        let energy = (out.normal_energy - probe.energy).abs();
        let work = (out.friction_work - probe.work).abs();
        let mut p = f.proposed.clone();
        let (clips, refresh) = s.project(&f.initial, &mut p, 0.85).unwrap();
        let projection = max_difference(&p, &probe.projected);
        eprintln!(
            "{}: gradient {force:e} N, energy {energy:e} J, work {work:e} J, projection {projection:e} m, {clips} clipped",
            probe.kind
        );
        assert!(
            out.active_vt + out.active_ee > 0 && out.normal_energy > 0.0 && out.friction_work > 0.0
        );
        let net: Vec3 = g.iter().copied().map(Vec3::from_array).sum();
        assert!(net.length() < 1e-6);
        assert!(force < 1e-5 && energy < 1e-8 && work < 1e-8);
        assert!(projection < 2e-6 && clips > 0 && refresh == probe.refresh);
    }
}

#[test]
fn cuda_motion_budget_and_snapshot_refresh() {
    let f = Fixture::read();
    let model = f.model();
    let s = Snapshot::detect(&model, &f.initial, f.law()).unwrap();
    let mut translated: Vec<_> = f
        .initial
        .iter()
        .map(|&p| (Vec3::from_array(p) + 0.04 * Vec3::Y).to_array())
        .collect();
    let (clips, refresh) = s.project(&f.initial, &mut translated, 0.85).unwrap();
    assert!(clips > 0 && f.refresh && refresh);
    assert!(max_difference(&translated, &f.translated) < 2e-6);
    let mut cloth = Cloth::new(
        model,
        f.initial.clone(),
        vec![[0.0, 12.0, 0.0]; f.initial.len()],
        vec![false; f.initial.len()],
    )
    .unwrap();
    let out = cloth
        .step_with_self_contact(
            &LearnedOptimizer::pretrained().unwrap(),
            f.step(),
            &[],
            Default::default(),
            f.law(),
        )
        .unwrap();
    assert!(out.dat.snapshot_refreshes > 0 && out.dat.truncated_vertex_updates > 0);
}

#[test]
fn folded_strip_trajectory_matches_cuda_and_stays_above_pinned_layer() {
    let f = Fixture::read();
    let net = LearnedOptimizer::pretrained().unwrap();
    let mut cloth = f.cloth();
    let (mut pos, mut vel, mut energy, mut work) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let mut clearance = f32::INFINITY;
    assert_eq!(f.frames.len(), 5);
    for (i, frame) in f.frames.iter().enumerate() {
        let out = cloth
            .step_with_self_contact(&net, f.step(), &[], Default::default(), f.law())
            .unwrap();
        if i == 0 {
            assert!(
                out.self_contact.active_vt > 0
                    && out.self_contact.active_ee > 0
                    && out.dat.truncated_vertex_updates > 0
            );
        }
        for (j, p) in cloth.positions().iter().enumerate() {
            if f.pinned[j] {
                assert_eq!(*p, f.initial[j]);
            }
            if f.velocities[j][1] < 0.0 {
                clearance = clearance.min(p[1]);
            }
        }
        pos = pos.max(max_difference(cloth.positions(), &frame.positions));
        vel = vel.max(max_difference(cloth.velocities(), &frame.velocities));
        energy = energy.max((out.self_contact.normal_energy - frame.energy).abs());
        work = work.max((out.self_contact.friction_work - frame.work).abs());
    }
    eprintln!(
        "fold rollout: position {pos:e} m, velocity {vel:e} m/s, energy {energy:e} J, work {work:e} J, minimum free-end height {clearance:e} m"
    );
    assert!(clearance > 0.0 && pos < 0.001 && vel < 0.25 && energy < 2e-5 && work < 1e-5);
}

#[test]
fn invalid_settings_preserve_physical_and_optimizer_state() {
    let f = Fixture::read();
    let net = LearnedOptimizer::pretrained().unwrap();
    let mut a = f.cloth();
    let mut b = f.cloth();
    let floor = [FixedObstacle::Floor { height: -0.001 }];
    let body = BodyContactSettings::default();
    let law = SelfContactSettings {
        dat_gamma: None,
        ..f.law()
    };
    for cloth in [&mut a, &mut b] {
        let r = cloth
            .step_with_self_contact(&net, f.step(), &floor, body, law)
            .unwrap();
        assert!(r.contact.active_pairs > 0 && r.dat.truncated_vertex_updates == 0);
    }
    assert!(
        a.step_with_self_contact(
            &net,
            f.step(),
            &floor,
            body,
            SelfContactSettings {
                dat_gamma: Some(1.0),
                ..law
            }
        )
        .is_err()
    );
    for cloth in [&mut a, &mut b] {
        cloth
            .step_with_self_contact(&net, f.step(), &floor, body, law)
            .unwrap();
    }
    assert_eq!(a.positions(), b.positions());
    assert_eq!(a.velocities(), b.velocities());
}

#[test]
fn disabling_dat_allows_the_same_free_vertex_to_cross_a_pinned_face() {
    let f = Fixture::read();
    let mut cloth = f.cloth();
    let law = SelfContactSettings {
        dat_gamma: None,
        ..f.law()
    };
    cloth
        .step_with_self_contact(
            &LearnedOptimizer::pretrained().unwrap(),
            f.step(),
            &[],
            Default::default(),
            law,
        )
        .unwrap();
    // Vertex 12 is over the interior of the pinned lower layer. Intersect its
    // start-to-end segment with y=0 and check containment in a pinned face.
    let i = 12;
    let before = Vec3::from_array(f.initial[i]);
    let after = Vec3::from_array(cloth.positions()[i]);
    assert!(before.y > 0.0 && after.y < 0.0);
    let hit = before.lerp(after, before.y / (before.y - after.y));
    assert!(f.faces.iter().any(|&face| {
        if !face.iter().all(|&j| f.pinned[j]) {
            return false;
        }
        let [a, b, c] = face.map(|j| Vec3::from_array(f.initial[j]));
        let side = |p: Vec3, q: Vec3| (q - p).cross(hit - p).y;
        [side(a, b), side(b, c), side(c, a)]
            .iter()
            .all(|&s| s > 0.0)
    }));
}

#[test]
fn dat_protects_a_short_edge_whose_interior_crosses_another_edge() {
    // One edge is shorter than the force law's sqrt(1e-5) m point threshold.
    // Its near tip lies within the query band while its regularized endpoint
    // lies outside. DAT needs the geometric pair before computing a separator.
    let x = [
        [0.0, 0.0002, 0.0],
        [0.002, 0.0002, 0.0],
        [0.0, 0.01, 0.0],
        [0.0018, 0.0, -0.01],
        [0.0018, 0.0, 0.01],
        [0.025, 0.0, 0.0],
    ];
    let model = ClothModel::new(&x, &[[0, 1, 2], [3, 4, 5]], Default::default()).unwrap();
    let law = SelfContactSettings {
        activation_radius: 0.0003,
        query_radius: 0.001,
        ..Default::default()
    };
    let mut s = Snapshot::detect(&model, &x, law).unwrap();
    let crossing = Pair::Ee([0, 1, 3, 4]);
    assert!(s.pairs.contains(&crossing));
    s.pairs.retain(|p| *p == crossing);
    let mut proposed = x;
    for p in &mut proposed[..2] {
        p[1] = -0.0002;
    }
    let (clips, _) = s.project(&x, &mut proposed, 0.85).unwrap();
    assert_eq!(clips, 2);
    assert!(proposed[..2].iter().all(|p| p[1] > 0.0));
}
