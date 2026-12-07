#![cfg(feature = "nedo")]
mod support;
use rapier_cloth::{rapier::prelude::*, *};
use support::TestWorld;

#[test]
fn rapier_contacts_grasp_release_and_checkpoint_use_the_selected_backend() {
    let mut w = TestWorld::new();
    w.rigid.gravity = Vec3::ZERO;
    let mesh = GridBuilder::new(3, 3)
        .size(0.08, 0.08)
        .origin(Vec3::new(0.0, 0.003, 0.0))
        .build()
        .unwrap();
    let cloth = Cloth::new_nedo(
        mesh,
        ClothMaterial::default(),
        NedoSettings {
            model: NedoModel::Compact,
            iterations: 15,
            ..Default::default()
        },
    )
    .unwrap();
    let start = cloth.positions()[0];
    let h = w.cloth.add_cloth(cloth);
    w.rigid
        .colliders
        .insert(ColliderBuilder::new(SharedShape::halfspace(Vec3::Y)));
    let gripper = w
        .rigid
        .bodies
        .insert(RigidBodyBuilder::kinematic_position_based().translation(start));
    let grasp = w
        .cloth
        .attach(
            AttachmentDesc {
                cloth: h,
                body: gripper,
                points: vec![AttachmentPoint {
                    particle: 0,
                    local_anchor: Vec3::ZERO,
                }],
                compliance: 0.0,
                excluded_colliders: vec![],
            },
            &w.rigid.bodies,
            &w.rigid.colliders,
        )
        .unwrap();
    let goal = start + Vec3::new(0.001, 0.001, 0.0);
    w.rigid.bodies[gripper].set_next_kinematic_position(Pose::translation(goal.x, goal.y, goal.z));
    let report = w.tick().unwrap().cloths.remove(0).1;
    assert!(report.nedo.unwrap().contact.active_pairs > 0);
    let cloth = w.cloth.cloth(h).unwrap();
    assert!(cloth.positions()[0].distance(goal) < 1e-6);
    assert!(cloth.velocities()[0].distance((goal - start) / w.h) < 1e-5);
    let checkpoint = w.cloth.checkpoint().unwrap();
    let mut accepted = None;
    for _ in 0..2 {
        w.cloth.release(grasp).unwrap();
        w.tick().unwrap();
        let cloth = w.cloth.cloth(h).unwrap();
        assert!(cloth.positions()[0].distance(goal) > 1e-6);
        let state = (cloth.positions().to_vec(), cloth.velocities().to_vec());
        if let Some(prior) = &accepted {
            assert_eq!(&state, prior);
        }
        accepted = Some(state);
        w.cloth.restore(&checkpoint).unwrap();
        w.step = w.cloth.next_step_index();
    }
}

#[test]
fn each_cloth_uses_its_selected_weights() {
    assert_eq!(NedoSettings::default().model, NedoModel::Full);
    let mesh = GridBuilder::new(3, 3).size(0.08, 0.08).build().unwrap();
    let mut solver = Solver::new();
    let mut positions = Vec::new();
    for model in [NedoModel::Compact, NedoModel::Full, NedoModel::Compact] {
        let settings = NedoSettings {
            model,
            iterations: 1,
            ..Default::default()
        };
        let mut cloth = Cloth::new_nedo(mesh.clone(), Default::default(), settings).unwrap();
        cloth.set_force(0, Vec3::X * 0.0002).unwrap();
        solver
            .step(&mut cloth, 1.0 / 300.0, -Vec3::Y, &Default::default())
            .unwrap();
        positions.push(cloth.positions().to_vec());
    }
    assert_ne!(positions[0], positions[1]);
    assert_eq!(positions[0], positions[2]);
}

#[test]
fn teleport_and_solver_switch_start_from_current_state() {
    let mut w = TestWorld::new();
    let h = w.grid(3, 0.08, Vec3::Y);
    let c = w.cloth.cloth_mut(h).unwrap();
    let settings = NedoSettings {
        iterations: 40,
        self_contact: None,
        ..Default::default()
    };
    c.set_nedo_solver(Some(settings)).unwrap();
    w.tick().unwrap();
    let c = w.cloth.cloth_mut(h).unwrap();
    let x = c.mesh().rest_positions().to_vec();
    c.set_positions(&x).unwrap();
    let mut fresh = Cloth::new_nedo(c.mesh().clone(), c.material(), settings).unwrap();
    let mut solver = Solver::new();
    let off_axis = Vec3::new(1.0, 0.0, -1.0);
    for cloth in [c, &mut fresh] {
        cloth.set_force(0, Vec3::X * 0.0002).unwrap();
        solver
            .step(cloth, w.h, off_axis, &Default::default())
            .unwrap();
    }
    let c = w.cloth.cloth_mut(h).unwrap();
    assert_eq!(c.positions(), fresh.positions());
    assert!(c.positions()[0].x > x[0].x && c.positions()[0].z < x[0].z);
    c.set_nedo_solver(None).unwrap();
    assert!(w.tick().unwrap().cloths[0].1.nedo.is_none());
}

#[test]
fn failing_external_query_rolls_back_history_and_particle_state() {
    struct FailAtEnd;
    impl ContactSource for FailAtEnd {
        fn contacts(
            &mut self,
            _: &[Vec3],
            _: &[Vec3],
            _: rapier_cloth::Real,
            stage: ContactStage,
            _: &mut Vec<rapier_cloth::Contact>,
        ) -> Result<(), ClothError> {
            if stage == ContactStage::Final {
                Err(ClothError::External("fixture query failure".into()))
            } else {
                Ok(())
            }
        }
    }
    let mesh = GridBuilder::new(3, 3).size(0.1, 0.1).build().unwrap();
    let mut c = Cloth::new_nedo(mesh, Default::default(), Default::default()).unwrap();
    let mut solver = Solver::new();
    let h = 1.0 / 300.0;
    solver
        .step(&mut c, h, -Vec3::Y, &Default::default())
        .unwrap();
    let mut reference = c.clone();
    let err = solver
        .step_with_contacts(
            &mut c,
            h,
            -Vec3::Y,
            &Default::default(),
            &[],
            &mut FailAtEnd,
        )
        .unwrap_err();
    assert_eq!(err, ClothError::External("fixture query failure".into()));
    assert_eq!(c.positions(), reference.positions());
    for cloth in [&mut c, &mut reference] {
        solver
            .step(cloth, h, -Vec3::Y, &Default::default())
            .unwrap();
    }
    assert_eq!(c.positions(), reference.positions());
    assert_eq!(c.velocities(), reference.velocities());
}

#[test]
fn translating_rapier_box_drags_cloth_through_friction() {
    let mut w = TestWorld::new();
    let body = w
        .rigid
        .bodies
        .insert(RigidBodyBuilder::kinematic_position_based());
    w.rigid.colliders.insert_with_parent(
        ColliderBuilder::cuboid(0.5, 0.01, 0.5).translation(-Vec3::Y * 0.01),
        body,
        &mut w.rigid.bodies,
    );
    let cloth = w.grid(2, 0.05, Vec3::Y * 0.0045);
    w.cloth
        .cloth_mut(cloth)
        .unwrap()
        .set_nedo_solver(Some(NedoSettings {
            self_contact: None,
            ..Default::default()
        }))
        .unwrap();
    w.rigid.bodies[body].set_next_kinematic_translation(Vec3::X * 0.0004);
    let out = w.tick().unwrap().cloths.remove(0).1.nedo.unwrap();
    assert!(out.contact.active_pairs > 0 && out.contact.friction_work > 0.0);
    assert!(
        w.cloth
            .cloth(cloth)
            .unwrap()
            .velocities()
            .iter()
            .map(|v| v.x)
            .sum::<rapier_cloth::Real>()
            > 0.0
    );
}

#[test]
fn hard_target_preserves_the_prescribed_host_pose_and_velocity() {
    let mesh = GridBuilder::new(2, 2)
        .origin(Vec3::new(128.0, 1.0, 0.0))
        .size(0.1, 0.1)
        .build()
        .unwrap();
    let mut cloth = Cloth::new_nedo(
        mesh,
        Default::default(),
        NedoSettings {
            self_contact: None,
            ..Default::default()
        },
    )
    .unwrap();
    let start = cloth.positions()[0];
    let goal = start + Vec3::X * 0.001234;
    let target = Target {
        particle: 0,
        position: goal,
        compliance: 0.0,
    };
    let h = 1.0 / 240.0;
    let report = Solver::new()
        .step_with_contacts(
            &mut cloth,
            h,
            Vec3::ZERO,
            &Default::default(),
            &[target],
            &mut NoContacts,
        )
        .unwrap();
    assert_eq!(cloth.positions()[0], goal);
    assert_eq!(cloth.velocities()[0], (goal - start) / h);
    assert_eq!(report.max_target_error, 0.0);
}
