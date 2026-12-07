use crate::Error;
use ndarray::Array2;
use std::collections::HashSet;

/// Incoming neighbors of each vertex, including the solver's self loops.
pub struct MeshGraph {
    offsets: Vec<usize>,
    neighbors: Vec<usize>,
}

impl MeshGraph {
    /// Supply each undirected mesh edge once, without self loops.
    /// The source edge order is preserved within each direction, as in NeDO.
    pub fn from_edges(vertices: usize, edges: &[[usize; 2]]) -> Result<Self, Error> {
        if vertices == 0 {
            return Err(Error("expected at least one vertex".into()));
        }
        let mut unique = HashSet::with_capacity(edges.len());
        for &[a, b] in edges {
            if a >= vertices || b >= vertices || a == b {
                return Err(Error("invalid mesh edge".into()));
            }
            if !unique.insert([a.min(b), a.max(b)]) {
                return Err(Error("duplicate undirected edge".into()));
            }
        }
        let mut rows = vec![Vec::new(); vertices];
        for &[src, dst] in edges {
            rows[dst].push(src);
        }
        for &[src, dst] in edges {
            rows[src].push(dst);
        }
        let mut offsets = Vec::with_capacity(vertices + 1);
        let mut neighbors = Vec::new();
        offsets.push(0);
        for (vertex, row) in rows.into_iter().enumerate() {
            neighbors.extend(row);
            neighbors.push(vertex);
            offsets.push(neighbors.len());
        }
        Ok(Self { offsets, neighbors })
    }

    /// Number of vertices, including vertices without mesh edges.
    pub fn vertices(&self) -> usize {
        self.offsets.len() - 1
    }

    pub(crate) fn neighbors(&self, i: usize) -> &[usize] {
        &self.neighbors[self.offsets[i]..self.offsets[i + 1]]
    }

    pub(crate) fn mean(&self, values: &Array2<f32>, out: &mut Array2<f32>) {
        for (i, mut dest) in out.rows_mut().into_iter().enumerate() {
            let sources = self.neighbors(i);
            dest.fill(0.0);
            for src in sources {
                dest += &values.row(*src);
            }
            dest /= sources.len() as f32;
        }
    }
}
