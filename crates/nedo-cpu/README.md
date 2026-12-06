# nedo-cpu

Run one FP32 iteration of the Neural Deformable Optimizer on a triangle mesh
using a CPU. The network predicts a displacement per vertex and three global
log step scales. The caller supplies gradients and applies physical constraints.
Cloth integration, contact detection and Rapier coupling are future stages.

The pretrained weights ship with this crate. Rust inference requires no Python,
CUDA, external model download or system BLAS. From the workspace root:

```bash
cargo test --locked -p nedo-cpu
cargo bench --locked -p nedo-cpu --bench gnn
```

```rust
use nedo_cpu::{History, LearnedOptimizer, MeshGraph, Workspace};

fn main() -> Result<(), nedo_cpu::Error> {
    let graph = MeshGraph::from_edges(3, &[[0, 1], [1, 2], [2, 0]])?;
    let network = LearnedOptimizer::pretrained()?;
    let mut workspace = Workspace::new(&graph);
    let mut history = History::initial(3);
    let gradient = [[0.0; 3], [0.0, -0.1, 0.0], [0.0, -0.2, 0.0]];
    let pinned = [true, false, false];
    let proposal = network.predict(&graph, &gradient, &pinned, &history, &mut workspace)?;

    // An example with one fixed vertex and free motion at the others.
    history.last_update.copy_from_slice(proposal.update);
    history.last_update[0] = [0.0; 3];
    history.last_gradient.copy_from_slice(proposal.masked_gradient);
    history.log_scale = proposal.log_scale;
    Ok(())
}
```

Pass each undirected mesh edge once. The graph adds both directions and a self
loop at each vertex. Reuse the graph, weights and workspace across iterations.
The initial step scale is 0.0001 on each axis. When a solver limits an update,
store the displacement it actually accepted in `history.last_update`.

The benchmark times the full network call on synthetic triangular grids of
256, 1,024 and 3,000 vertices with a fixed top edge. Each result is the median
of 31 single-threaded predictions after 10 warmups. Mesh preparation, weight
loading and workspace creation happen before timing.

## Reference weights and fixtures

The Rust implementation adapts the published PyTorch network by Jingyu Zhou,
Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen. The converter reads
the official checkpoint, preserves its 113,574 FP32 parameters and exports
safetensors. The Rust tests use expected displacements, masked gradients and
per-axis log scales computed by the original CPU PyTorch forward pass.
[Upstream network](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/nn/network.py)
· [Checkpoint](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/checkpoints/2026-12-05.pt)
· [Apache License 2.0](LICENSE-APACHE)

| Artifact | SHA-256 |
| --- | --- |
| Upstream `2026-12-05.pt` | `2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f` |
| Converted `nedo-f32.safetensors` | `59ba492be4e029bc1649cf35dd5523b9b33536f7535bc5347cce84aab13d0ad9` |

To regenerate both artifacts from the workspace root, use a Python environment
with PyTorch 2.9.0, safetensors 0.6.2 and NumPy:

```bash
git clone https://github.com/zhojyu/nedo.git /tmp/nedo-upstream
git -C /tmp/nedo-upstream checkout ef77a7c9738d705e24c7d5644e4ef968ea6f485a
python crates/nedo-cpu/tools/export_reference.py /tmp/nedo-upstream
cargo test --locked -p nedo-cpu --test reference -- --nocapture
```
