use crate::body::Body;
use glam::DVec3;

/// Merges any bodies that have come within `merge_distance` of each other into
/// single bodies, conserving total mass and momentum — a perfectly inelastic
/// collision. Kinetic energy is *not* conserved (it never is in a real merge:
/// the lost energy goes to heat/deformation), but mass, momentum, and the
/// center of mass are.
///
/// Overlapping pairs merge transitively: if A is within range of B and B of C,
/// all three coalesce into one body, even if A and C are further apart than
/// `merge_distance` (handled with union-find). The result sits at the mass-
/// weighted center of mass and moves with the center-of-mass velocity.
///
/// `bodies` is compacted in place; returns the number of bodies removed
/// (0 when nothing merged, so callers can cheaply detect "did anything eat
/// anything this step"). Masses are assumed positive, as everywhere else in
/// the crate.
///
/// This is roadmap item #7 — the hook for a black hole or planet actually
/// "eating" something. Detection is an O(n^2) pair scan, which is fine for the
/// moderate N this core targets and the typically-rare merge event; a spatial
/// hash or an octree neighbor query would be the optimization if merges ever
/// became the bottleneck.
pub fn merge_within(bodies: &mut Vec<Body>, merge_distance: f64) -> usize {
    let n = bodies.len();
    if n < 2 {
        return 0;
    }

    let mut uf = UnionFind::new(n);
    let d2 = merge_distance * merge_distance;
    for (i, bi) in bodies.iter().enumerate() {
        for (offset, bj) in bodies[i + 1..].iter().enumerate() {
            if bi.pos.distance_squared(bj.pos) <= d2 {
                uf.union(i, i + 1 + offset);
            }
        }
    }

    // Accumulate mass, momentum (m*v) and first moment (m*pos) into each
    // group's representative (its union-find root).
    let mut mass = vec![0.0f64; n];
    let mut m_pos = vec![DVec3::ZERO; n];
    let mut m_vel = vec![DVec3::ZERO; n];
    for (i, b) in bodies.iter().enumerate() {
        let r = uf.find(i);
        mass[r] += b.mass;
        m_pos[r] += b.pos * b.mass;
        m_vel[r] += b.vel * b.mass;
    }

    // Emit one body per group, in ascending root index for determinism.
    let mut merged = Vec::with_capacity(n);
    for i in 0..n {
        if uf.find(i) == i {
            let m = mass[i];
            merged.push(Body::new(m_pos[i] / m, m_vel[i] / m, m));
        }
    }

    let removed = n - merged.len();
    *bodies = merged;
    removed
}

/// Minimal union-find with path compression and union by rank, scoped to this
/// module — just enough to group transitively-overlapping bodies.
struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        // Path compression: point everything on the path straight at the root.
        let mut cur = x;
        while self.parent[cur] != root {
            let next = self.parent[cur];
            self.parent[cur] = root;
            cur = next;
        }
        root
    }

    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return;
        }
        match self.rank[ra].cmp(&self.rank[rb]) {
            std::cmp::Ordering::Less => self.parent[ra] = rb,
            std::cmp::Ordering::Greater => self.parent[rb] = ra,
            std::cmp::Ordering::Equal => {
                self.parent[rb] = ra;
                self.rank[ra] += 1;
            }
        }
    }
}
