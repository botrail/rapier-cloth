//! Independent f64 geometry measurements on the accepted triangle mesh.
use glam::DVec3;

// Separating axes for triangles, including in-plane edge normals for coplanar faces.
fn intersects(a: [DVec3; 3], b: [DVec3; 3]) -> bool {
    let edges = |t: [DVec3; 3]| [t[1] - t[0], t[2] - t[1], t[0] - t[2]];
    let (ea, eb) = (edges(a), edges(b));
    let (na, nb) = (ea[0].cross(ea[1]), eb[0].cross(eb[1]));
    let separated = |axis: DVec3| {
        let interval = |points: [DVec3; 3]| {
            let p = points.map(|p| (p - a[0]).dot(axis));
            (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2]))
        };
        let ((lo, hi), (other_lo, other_hi)) = (interval(a), interval(b));
        hi < other_lo || other_hi < lo
    };
    ![na, nb]
        .into_iter()
        .chain(ea.map(|e| na.cross(e)))
        .chain(eb.map(|e| nb.cross(e)))
        .chain(ea.into_iter().flat_map(|e| eb.map(|f| e.cross(f))))
        .any(separated)
}

// Clip the upper triangle to the XZ footprint of a horizontal pinned triangle.
// Keeping Y during clipping gives the deepest point over the actual overlap.
fn penetration(upper: [DVec3; 3], base: [DVec3; 3]) -> f64 {
    let mut polygon = upper.to_vec();
    for i in 0..3 {
        let a = base[i];
        let edge = base[(i + 1) % 3] - a;
        let orientation = edge.cross(base[(i + 2) % 3] - a).y.signum();
        let side = |p: DVec3| orientation * edge.cross(p - a).y;
        let Some(mut prev) = polygon.last().copied() else {
            return 0.0;
        };
        let mut out = Vec::new();
        for &next in &polygon {
            let (s, t) = (side(prev), side(next));
            if (s < 0.0) != (t < 0.0) {
                out.push(prev.lerp(next, s / (s - t)));
            }
            if t >= 0.0 {
                out.push(next);
            }
            prev = next;
        }
        polygon = out;
    }
    polygon.iter().map(|p| base[0].y - p.y).fold(0.0, f64::max)
}

// Count a descending upper vertex once even when it crosses a shared base edge.
fn crosses_base(before: DVec3, after: DVec3, base: [DVec3; 3]) -> bool {
    if before.y <= base[0].y || after.y > base[0].y {
        return false;
    }
    let hit = before.lerp(after, (before.y - base[0].y) / (before.y - after.y));
    (0..3).all(|i| {
        let edge = base[(i + 1) % 3] - base[i];
        edge.cross(hit - base[i]).y * edge.cross(base[(i + 2) % 3] - base[i]).y >= 0.0
    })
}

pub fn geometry(
    previous: &[[f32; 3]],
    x: &[[f32; 3]],
    faces: &[[usize; 3]],
    pinned: &[bool],
    upper: &[bool],
) -> (usize, usize, f64) {
    let triangles: Vec<_> = faces
        .iter()
        .map(|f| f.map(|i| glam::Vec3::from_array(x[i]).as_dvec3()))
        .collect();
    let mut count = 0;
    let mut depth = 0.0_f64;
    for (i, a) in faces.iter().enumerate() {
        for (j, b) in faces.iter().enumerate().skip(i + 1) {
            if !a.iter().any(|v| b.contains(v)) && intersects(triangles[i], triangles[j]) {
                count += 1;
            }
        }
        if a.iter().all(|&v| upper[v]) {
            for (j, b) in faces.iter().enumerate() {
                if b.iter().all(|&v| pinned[v]) {
                    depth = depth.max(penetration(triangles[i], triangles[j]));
                }
            }
        }
    }
    let crossed = (0..x.len())
        .filter(|&i| {
            upper[i]
                && faces.iter().enumerate().any(|(j, f)| {
                    f.iter().all(|&v| pinned[v])
                        && crosses_base(
                            glam::Vec3::from_array(previous[i]).as_dvec3(),
                            glam::Vec3::from_array(x[i]).as_dvec3(),
                            triangles[j],
                        )
                })
        })
        .count();
    (count, crossed, depth)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distinguishes_crossing_disjoint_and_coplanar_faces() {
        let a = [DVec3::ZERO, DVec3::Z, DVec3::X];
        let crossing = [
            DVec3::new(0.2, -1.0, 0.2),
            DVec3::new(0.2, 1.0, 0.2),
            DVec3::new(0.8, 0.0, 0.1),
        ];
        assert!(intersects(a, crossing));
        let start = DVec3::new(0.2, 0.003, 0.2);
        assert!(crosses_base(start, start - DVec3::Y * 0.006, a));
        assert!(!crosses_base(start, start - DVec3::Y * 0.001, a));
        assert!(!crosses_base(
            start + DVec3::X,
            start + DVec3::X - DVec3::Y * 0.006,
            a
        ));
        assert!(!intersects(a, a.map(|p| p + DVec3::Y)));
        assert!(!intersects(a, a.map(|p| p + DVec3::X * 2.0)));
        assert!(intersects(a, a.map(|p| p + DVec3::X * 0.2)));
        assert!((penetration(a.map(|p| p - DVec3::Y * 0.004), a) - 0.004).abs() < 1e-12);
        assert_eq!(
            penetration(a.map(|p| p - DVec3::Y + DVec3::X * 2.0), a),
            0.0
        );
    }
}
