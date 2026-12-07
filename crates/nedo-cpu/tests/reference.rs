use nedo_cpu::{History, LearnedOptimizer, MeshGraph, NedoModel, Prediction, Workspace};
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

fn check_prediction(got: Prediction<'_>, name: &str, updates: &[[f32; 3]], scales: [f32; 3]) {
    assert_eq!(got.update.len(), updates.len());
    let mut max_error = 0.0_f32;
    // Normalize by the reference step length on each axis. A direction
    // near zero can produce a tiny displacement even with a large step.
    let step = scales.map(f32::exp);
    for (actual, reference) in got.update.iter().zip(updates) {
        for axis in 0..3 {
            let error = (actual[axis] - reference[axis]).abs();
            max_error = max_error.max(error);
            assert!(
                error <= 3e-5 * step[axis],
                "{name} displacement {actual:?} vs {reference:?}"
            );
        }
    }
    let mut scale_error = 0.0_f32;
    for (actual, reference) in got.log_scale.into_iter().zip(scales) {
        scale_error = scale_error.max((actual - reference).abs());
    }
    assert!(scale_error <= 1e-5, "{name} log_scale error {scale_error}");
    println!(
        "{name}: max displacement error {max_error:.3e}, max log_scale error {scale_error:.3e}"
    );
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
        check_prediction(
            got,
            &case.name,
            &case.expected_update,
            case.expected_log_scale,
        );
    }
}

#[test]
fn compact_matches_pytorch_and_shares_workspace_with_full() {
    #[derive(Deserialize)]
    struct CompactReference {
        name: String,
        expected_update: Vec<[f32; 3]>,
        expected_log_scale: [f32; 3],
    }
    let reference: CompactReference =
        serde_json::from_str(include_str!("fixtures/compact-forward.json")).unwrap();
    let fx: Fixtures = serde_json::from_str(include_str!("fixtures/forward.json")).unwrap();
    let case = fx
        .cases
        .into_iter()
        .find(|c| c.name == reference.name)
        .unwrap();
    let n = case.gradient.len();
    let graph = MeshGraph::from_edges(n, &fx.edges).unwrap();
    let history = History {
        last_gradient: case.last_gradient,
        last_update: case.last_update,
        log_scale: case.log_scale,
    };
    let mut workspace = Workspace::new(&graph);
    let compact = NedoModel::Compact.load().unwrap();
    let full = NedoModel::Full.load().unwrap();
    let mut sizes = Vec::new();
    for (network, updates, scales) in [
        (
            &compact,
            &reference.expected_update,
            reference.expected_log_scale,
        ),
        (&full, &case.expected_update, case.expected_log_scale),
        (
            &compact,
            &reference.expected_update,
            reference.expected_log_scale,
        ),
    ] {
        let got = network
            .predict(
                &graph,
                &case.gradient,
                &case.pinned,
                &history,
                &mut workspace,
            )
            .unwrap();
        assert_eq!(got.masked_gradient, case.expected_gradient);
        check_prediction(got, &case.name, updates, scales);
        sizes.push(workspace.buffer_bytes());
    }
    assert_eq!(sizes[1] - sizes[0], n * (384 - 192) * size_of::<f32>());
    assert_eq!(sizes[1], sizes[2]);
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
