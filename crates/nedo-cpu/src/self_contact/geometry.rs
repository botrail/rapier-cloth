//! Closest features and interpolation weights for triangular cloth.
use glam::Vec3;

pub(super) fn triangle(p: Vec3, [a, b, c]: [Vec3; 3]) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let normal = ab.cross(ac);
    let area2 = normal.length_squared();
    if area2 > 0.0 {
        let v = (p - a).cross(ac).dot(normal) / area2;
        let w = ab.cross(p - a).dot(normal) / area2;
        let u = 1.0 - v - w;
        if u.min(v).min(w) >= 0.0 {
            return (a + v * ab + w * ac, [u, v, w]);
        }
    }
    let corners = [a, b, c];
    let mut closest = a;
    let mut weights = [1.0, 0.0, 0.0];
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let edge = corners[j] - corners[i];
        let len2 = edge.length_squared();
        if len2 > 0.0 {
            let t = ((p - corners[i]).dot(edge) / len2).clamp(0.0, 1.0);
            let q = corners[i] + t * edge;
            if p.distance_squared(q) < p.distance_squared(closest) {
                closest = q;
                weights = [0.0; 3];
                weights[i] = 1.0 - t;
                weights[j] = t;
            }
        }
    }
    (closest, weights)
}

fn diff_product(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let cd = c * d;
    a.mul_add(b, -cd) + (-c).mul_add(d, cd)
}

pub(super) fn segments([a, b, c, d]: [Vec3; 4], eps: f32) -> (Vec3, [f32; 4]) {
    let (u, v, r) = (b - a, d - c, a - c);
    let (uu, vv, uv, ur, vr) = (u.dot(u), v.dot(v), u.dot(v), u.dot(r), v.dot(r));
    let (s, t) = if uu <= eps && vv <= eps {
        (0.0, 0.0)
    } else if uu <= eps {
        (0.0, (vr / vv).clamp(0.0, 1.0))
    } else if vv <= eps {
        ((-ur / uu).clamp(0.0, 1.0), 0.0)
    } else {
        let denom = diff_product(uu, vv, uv, uv);
        let s = if denom > 0.0 {
            (diff_product(uv, vr, ur, vv) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let t = (uv * s + vr) / vv;
        if t < 0.0 {
            ((-ur / uu).clamp(0.0, 1.0), 0.0)
        } else if t > 1.0 {
            (((uv - ur) / uu).clamp(0.0, 1.0), 1.0)
        } else {
            (s, t)
        }
    };
    ((a + s * u) - (c + t * v), [1.0 - s, s, t - 1.0, -t])
}

#[derive(Clone, Copy)]
pub(super) struct Bounds {
    pub lo: Vec3,
    pub hi: Vec3,
}

impl Bounds {
    pub fn of(points: &[Vec3]) -> Self {
        let mut lo = points[0];
        let mut hi = lo;
        for &p in &points[1..] {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        Self { lo, hi }
    }
    pub fn overlaps(self, other: Self, padding: f32) -> bool {
        (self.lo - other.hi).max(other.lo - self.hi).max_element() <= padding
    }
}
