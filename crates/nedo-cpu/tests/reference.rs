use nedo_cpu::{History, LearnedOptimizer, MeshGraph, Workspace};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixtures {
    edges: Vec<[usize; 2]>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    gradient: Vec<[f32; 3]>,
    pinned: Vec<bool>,
    last_gradient: Vec<[f32; 3]>,
    last_update: Vec<[f32; 3]>,
    log_scale: [f32; 3],
    expected_update: Vec<[f32; 3]>,
    expected_gradient: Vec<[f32; 3]>,
    expected_log_scale: [f32; 3],
}

#[test]
fn fp32_matches_pytorch() {
    let fx: Fixtures = serde_json::from_str(include_str!("fixtures/forward.json")).unwrap();
    let graph = MeshGraph::from_edges(fx.cases[0].gradient.len(), &fx.edges).unwrap();
    let model = LearnedOptimizer::pretrained().unwrap();
    let mut workspace = Workspace::new(&graph);
    for case in fx.cases {
        let history = History {
            last_gradient: case.last_gradient,
            last_update: case.last_update,
            log_scale: case.log_scale,
        };
        let got = model
            .predict(
                &graph,
                &case.gradient,
                &case.pinned,
                &history,
                &mut workspace,
            )
            .unwrap();
        assert_eq!(got.masked_gradient, case.expected_gradient, "{}", case.name);
        assert_eq!(got.update.len(), case.expected_update.len());
        let mut max_error = 0.0_f32;
        // Normalize by the reference step length on each axis. A direction
        // near zero can produce a tiny displacement even with a large step.
        let step = case.expected_log_scale.map(f32::exp);
        for (actual, reference) in got.update.iter().zip(&case.expected_update) {
            for axis in 0..3 {
                let error = (actual[axis] - reference[axis]).abs();
                max_error = max_error.max(error);
                assert!(
                    error <= 3e-5 * step[axis],
                    "{} displacement {:?} vs {:?}",
                    case.name,
                    actual,
                    reference
                );
            }
        }
        let mut scale_error = 0.0_f32;
        for (actual, reference) in got.log_scale.into_iter().zip(case.expected_log_scale) {
            scale_error = scale_error.max((actual - reference).abs());
        }
        assert!(
            scale_error <= 1e-5,
            "{} log_scale error {scale_error}",
            case.name
        );
        println!(
            "{}: max displacement error {max_error:.3e}, max log_scale error {scale_error:.3e}",
            case.name
        );
    }
}

#[test]
fn rejects_invalid_inputs_and_recovers_with_the_same_workspace() {
    assert!(MeshGraph::from_edges(0, &[]).is_err());
    assert!(MeshGraph::from_edges(2, &[[0, 2]]).is_err());
    assert!(MeshGraph::from_edges(2, &[[0, 1], [1, 0]]).is_err());
    assert!(LearnedOptimizer::from_safetensors(b"not a checkpoint").is_err());
    let graph = MeshGraph::from_edges(1, &[]).unwrap();
    let mut workspace = Workspace::new(&graph);
    let model = LearnedOptimizer::pretrained().unwrap();
    let mut history = History::initial(1);
    let gradient = [[1.0, 2.0, 3.0]];
    assert!(
        model
            .predict(&graph, &gradient, &[], &history, &mut workspace)
            .is_err()
    );
    history.log_scale[0] = f32::NAN;
    assert!(
        model
            .predict(&graph, &gradient, &[false], &history, &mut workspace)
            .is_err()
    );
    history = History::initial(1);
    assert!(
        model
            .predict(&graph, &gradient, &[false], &history, &mut workspace)
            .is_ok()
    );
}
