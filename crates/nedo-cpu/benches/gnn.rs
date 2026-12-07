use nedo_cpu::{History, MeshGraph, NedoModel, Workspace};
use std::{hint::black_box, time::Instant};

fn grid(rows: usize, cols: usize) -> MeshGraph {
    let mut edges = Vec::new();
    for y in 0..rows {
        for x in 0..cols {
            let i = y * cols + x;
            if x + 1 < cols {
                edges.push([i, i + 1]);
            }
            if y + 1 < rows {
                edges.push([i, i + cols]);
            }
            if x + 1 < cols && y + 1 < rows {
                edges.push([i, i + cols + 1]);
            }
        }
    }
    MeshGraph::from_edges(rows * cols, &edges).unwrap()
}

fn main() {
    println!("CPU FP32 GNN, single thread, 10 warmups and 31 timed predictions");
    println!("model    vertices  median_ms");
    for variant in [NedoModel::Full, NedoModel::Compact] {
        let model = variant.load().unwrap();
        for (rows, cols) in [(16, 16), (32, 32), (50, 60)] {
            let graph = grid(rows, cols);
            let n = graph.vertices();
            let gradient: Vec<_> = (0..n)
                .map(|i| std::array::from_fn(|axis| ((3 * i + axis) as f32 * 0.17).sin()))
                .collect();
            let pinned: Vec<_> = (0..n).map(|i| i < cols).collect();
            let history = History::initial(n);
            let mut workspace = Workspace::new(&graph);
            let mut run = || {
                let prediction = model
                    .predict(&graph, &gradient, &pinned, &history, &mut workspace)
                    .unwrap();
                black_box(prediction);
            };
            for _ in 0..10 {
                run();
            }
            let mut samples = Vec::with_capacity(31);
            for _ in 0..31 {
                let start = Instant::now();
                run();
                samples.push(start.elapsed());
            }
            samples.sort_unstable();
            println!(
                "{variant:7?}  {n:8}  {:9.3}",
                samples[15].as_secs_f64() * 1000.0
            );
        }
    }
}
