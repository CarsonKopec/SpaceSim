use crate::body::Body;
use glam::{DMat3, DVec3};

const NONE: u32 = u32::MAX;

// Safety valve against infinite recursion when two bodies sit at (near-)
// identical positions — the octant test can never separate them, so without
// this the tree would try to subdivide forever. Past this depth we just let
// the leaf represent the merged mass of both bodies as one pseudo-body. See
// the comment on `insert` for what this trades away.
const MAX_DEPTH: u32 = 60;

struct Node {
    center: DVec3,
    half_width: f64,
    mass: f64,
    com: DVec3,
    /// Traceless quadrupole moment tensor about this node's center of mass:
    /// `Q_ij = sum_k m_k (3 s_ki s_kj - delta_ij |s_k|^2)`, where `s_k` is
    /// each contained body's offset from `com`. Left at zero for leaves
    /// (a single body sits exactly at the node's com, so its quadrupole
    /// about that point vanishes); filled in for internal nodes by
    /// `finalize_quadrupoles` after the tree is built. Adding this term to
    /// the far-field approximation buys accuracy at a given `theta` — the
    /// standard alternative to just shrinking `theta` everywhere.
    quad: DMat3,
    /// Set once this node holds exactly one body and has not been split.
    body: Option<usize>,
    /// Indices into `Octree::nodes`, one per octant. `NONE` = not yet created.
    children: [u32; 8],
    /// Explicit flag for "has this node been split into children". This
    /// can't be inferred from `children` alone: a split might only ever
    /// populate e.g. octants 3 and 5, leaving `children[0]` at `NONE`
    /// forever, so checking a single slot gives false negatives.
    subdivided: bool,
}

impl Node {
    fn new_empty(center: DVec3, half_width: f64) -> Self {
        Self {
            center,
            half_width,
            mass: 0.0,
            com: DVec3::ZERO,
            quad: DMat3::ZERO,
            body: None,
            children: [NONE; 8],
            subdivided: false,
        }
    }

    fn is_subdivided(&self) -> bool {
        self.subdivided
    }
}

/// A Barnes-Hut octree built fresh from a body list each timestep.
///
/// Rebuilding from scratch every step (rather than patching the previous
/// tree) is simpler and is what most Barnes-Hut implementations actually do
/// in practice — bodies moving a little doesn't change the tree cheaply
/// enough for incremental updates to pay off until you're at very large N.
pub struct Octree {
    nodes: Vec<Node>,
    /// Body indices in Morton (Z-order) order — the order they were inserted
    /// in, and the cache-friendly order to issue force queries in. Retained
    /// so `accelerations` can traverse spatially-near bodies consecutively.
    order: Vec<usize>,
    theta: f64,
    softening: f64,
    g: f64,
}

impl Octree {
    /// `theta` trades accuracy for speed: 0.0 forces the traversal all the
    /// way to individual bodies every time (equivalent to direct summation,
    /// just with tree overhead — useful mainly for correctness testing).
    /// Values around 0.5 are the common default; higher values are faster
    /// and blurrier.
    ///
    /// `softening` prevents the 1/r^2 force from blowing up when two bodies
    /// get very close — it's added in quadrature to the squared distance.
    /// `g` is the gravitational constant in whatever unit system you're
    /// simulating in (many N-body codes just use G = 1 and pick mass/length/
    /// time units to match, rather than SI).
    pub fn build(bodies: &[Body], theta: f64, softening: f64, g: f64) -> Self {
        let mut tree = Self::build_monopole(bodies, theta, softening, g);
        tree.finalize_quadrupoles(bodies);
        tree
    }

    /// Builds the tree *without* the quadrupole pass. The GPU traversal is
    /// monopole-only, so computing the per-node quadrupole tensors (a sweep
    /// over every internal node) would be pure waste for it — skipping it is a
    /// free speedup on the GPU path at large N.
    pub(crate) fn build_monopole(bodies: &[Body], theta: f64, softening: f64, g: f64) -> Self {
        let (center, half_width) = bounding_cube(bodies);
        // Insert in Z-order (Morton) rather than array order (roadmap #4).
        // Spatially-near bodies then get inserted consecutively, so the parent
        // nodes they share are hot in cache during the build, and the arena
        // ends up laid out roughly along the space-filling curve — which is
        // also the standard precondition for the GPU-friendly traversal.
        // Ordering does not change the resulting tree (the partition is fixed
        // by position), only the memory-access pattern.
        let order = morton_order(bodies, center, half_width);
        let nodes = build_arena(bodies, &order, center, half_width);
        Octree {
            nodes,
            order,
            theta,
            softening,
            g,
        }
    }

    /// Acceleration on every body, the cache-friendly way: queries are issued
    /// in Morton order so consecutive (and, under `parallel`, chunked-per-
    /// thread) queries traverse spatially-overlapping parts of the tree,
    /// keeping those nodes hot in cache. Results are scattered back into the
    /// caller's original body order. Measured ~1.5x faster than querying in
    /// array order at N=200k, with the gap widening as N grows.
    pub fn accelerations(&self, bodies: &[Body]) -> Vec<DVec3> {
        // Gather positions in Morton order so the query loop reads its inputs
        // sequentially too (not just its tree traversals).
        let ordered_pos: Vec<DVec3> = self.order.iter().map(|&i| bodies[i].pos).collect();

        let query = |k: usize| self.acceleration_at(ordered_pos[k], Some(self.order[k]));

        #[cfg(feature = "parallel")]
        let acc_in_order: Vec<DVec3> = {
            use rayon::prelude::*;
            (0..ordered_pos.len()).into_par_iter().map(query).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let acc_in_order: Vec<DVec3> = (0..ordered_pos.len()).map(query).collect();

        let mut result = vec![DVec3::ZERO; bodies.len()];
        for (k, &i) in self.order.iter().enumerate() {
            result[i] = acc_in_order[k];
        }
        result
    }

    /// Bottom-up pass computing each internal node's quadrupole tensor once
    /// all masses and centers of mass are final.
    ///
    /// Relies on an invariant of arena construction: `get_or_create_child`
    /// always pushes a child *after* its parent, so every child's index is
    /// strictly greater than its parent's. Sweeping indices from high to low
    /// therefore visits every child before its parent, so a node's children
    /// are already finalized when we reach it. Each child contributes its own
    /// quadrupole plus a parallel-axis term for the offset of its com from
    /// the parent's com.
    fn finalize_quadrupoles(&mut self, bodies: &[Body]) {
        for idx in (0..self.nodes.len()).rev() {
            if !self.nodes[idx].subdivided {
                // Leaf: quadrupole about the single body's own position is
                // zero. (A degenerate MAX_DEPTH merged-leaf is treated as a
                // point mass here too — consistent with `insert`'s note.)
                let _ = bodies;
                continue;
            }
            let parent_com = self.nodes[idx].com;
            let mut q = DMat3::ZERO;
            for c in 0..8 {
                let child = self.nodes[idx].children[c];
                if child == NONE {
                    continue;
                }
                let child = child as usize;
                let cm = self.nodes[child].mass;
                if cm == 0.0 {
                    continue;
                }
                let b = self.nodes[child].com - parent_com;
                // M_c * (3 b⊗b - |b|^2 I), added to the child's own tensor.
                let axis = outer(b, b) * 3.0 - DMat3::from_diagonal(DVec3::splat(b.length_squared()));
                q += self.nodes[child].quad + axis * cm;
            }
            self.nodes[idx].quad = q;
        }
    }

    /// Gravitational acceleration at `pos` due to everything in the tree.
    /// Pass `exclude_body` (that body's own index) when computing the force
    /// *on* one of the bodies already in the tree, so it doesn't attract
    /// itself.
    pub fn acceleration_at(&self, pos: DVec3, exclude_body: Option<usize>) -> DVec3 {
        self.acc_recursive(0, pos, exclude_body)
    }

    fn acc_recursive(&self, node_idx: usize, pos: DVec3, exclude_body: Option<usize>) -> DVec3 {
        let node = &self.nodes[node_idx];
        if node.mass == 0.0 {
            return DVec3::ZERO;
        }

        if let Some(body_idx) = node.body {
            if Some(body_idx) == exclude_body {
                return DVec3::ZERO;
            }
            return self.newton_accel(pos, node.com, node.mass);
        }

        // Multipole acceptance criterion: treat this whole node as a single
        // point mass at its center of mass if it's "far enough away" —
        // node width divided by distance is small. This is the core Barnes-
        // Hut approximation; everything else in this file exists to make
        // this one check possible.
        let d = (node.com - pos).length();
        let s = node.half_width * 2.0;
        if d > 0.0 && (s / d) < self.theta {
            return self.multipole_accel(pos, node.com, node.mass, &node.quad);
        }

        let mut acc = DVec3::ZERO;
        for &child in node.children.iter() {
            if child != NONE {
                acc += self.acc_recursive(child as usize, pos, exclude_body);
            }
        }
        acc
    }

    fn newton_accel(&self, from: DVec3, source_pos: DVec3, source_mass: f64) -> DVec3 {
        let r = source_pos - from;
        let dist_sq = r.length_squared() + self.softening * self.softening;
        let dist = dist_sq.sqrt();
        r * (self.g * source_mass / (dist_sq * dist))
    }

    /// Acceleration at `from` due to a node approximated as a point mass plus
    /// its quadrupole moment `quad` about `source_pos` (the node's com):
    ///
    /// ```text
    /// a = -G M dr/d^3  +  G [ Q dr / d^5  -  (5/2) (dr^T Q dr) dr / d^7 ]
    /// ```
    ///
    /// with `dr = from - source_pos`. The monopole term is identical to
    /// `newton_accel` (just written with `dr` instead of `-dr`). Softening is
    /// folded into `d` consistently across both terms; in practice a node is
    /// only accepted here when it is far compared to `softening`, so the
    /// quadrupole correction is where the distance is well-resolved anyway.
    fn multipole_accel(
        &self,
        from: DVec3,
        source_pos: DVec3,
        source_mass: f64,
        quad: &DMat3,
    ) -> DVec3 {
        let dr = from - source_pos;
        let dist_sq = dr.length_squared() + self.softening * self.softening;
        let dist = dist_sq.sqrt();
        let d3 = dist_sq * dist;
        let d5 = d3 * dist_sq;
        let d7 = d5 * dist_sq;

        // Monopole: -G M dr / d^3  (== newton_accel's  G M (source-from)/d^3).
        let mut acc = dr * (-self.g * source_mass / d3);

        // Quadrupole correction.
        let q_dr = *quad * dr;
        let dr_q_dr = dr.dot(q_dr);
        acc += q_dr * (self.g / d5) - dr * (2.5 * self.g * dr_q_dr / d7);
        acc
    }

    /// Number of nodes in the arena — mostly useful for benchmarking/tuning.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

}

/// Outer product `a b^T` as a 3x3 matrix (element `(i,j) = a_i b_j`).
fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// Number of levels the 21-bit-per-axis Morton code resolves. The octant at
/// level `d` (0 = coarsest) lives in code bits `3*(MORTON_LEVELS-1-d) ..+3`.
const MORTON_LEVELS: u32 = 21;

/// The 63-bit Morton (Z-order) code of a point in the bounding cube, quantized
/// to [`MORTON_LEVELS`] bits per axis. Factored out so the GPU tree build can
/// partition cells by the *same* code bits the sort used — deriving octants
/// from a fresh float comparison instead (as `octant_index` does) disagrees
/// with the quantization exactly on cell-center planes, which mis-sorts a body
/// sitting on one (e.g. a massive core at the domain center) into a cell that
/// doesn't contain it.
fn morton_code(p: DVec3, center: DVec3, half_width: f64) -> u64 {
    let min = center - DVec3::splat(half_width);
    let scale = 1.0 / (2.0 * half_width);
    let max_q = ((1u64 << MORTON_LEVELS) - 1) as f64;
    let q = |v: f64| -> u64 {
        // `bounding_cube` pads the cube slightly so every body maps into [0,1);
        // clamp defensively anyway against fp edge cases.
        ((v * scale).clamp(0.0, 1.0) * max_q) as u64
    };
    let x = q(p.x - min.x);
    let y = q(p.y - min.y);
    let z = q(p.z - min.z);
    split3(x) | (split3(y) << 1) | (split3(z) << 2)
}

/// The octant (0..8) a Morton `code` selects at tree `depth` — the three
/// interleaved axis bits for that level, matching `octant_index`'s bit layout
/// (x→1, y→2, z→4).
fn morton_octant(code: u64, depth: u32) -> usize {
    let level = MORTON_LEVELS - 1 - depth;
    ((code >> (3 * level)) & 7) as usize
}

/// Returns body indices sorted by their Morton (Z-order) code within the
/// bounding cube. Positions are quantized to 21 bits per axis (so the three
/// interleaved axes fit in a 63-bit `u64`), which is far finer than any tree
/// depth we reach, so the ordering is effectively exact for our purposes.
fn morton_order(bodies: &[Body], center: DVec3, half_width: f64) -> Vec<usize> {
    if bodies.len() < 2 {
        return (0..bodies.len()).collect();
    }
    morton_sorted(bodies, center, half_width)
        .into_iter()
        .map(|(_, i)| i as usize)
        .collect()
}

/// Sorted `(morton_code, body_index)` pairs — the shared core of
/// [`morton_order`]. Exposed so the GPU tree build can keep the codes (which it
/// needs to partition cells) instead of recomputing them: recomputing meant a
/// second pass of `morton_code(bodies[i].pos)` in *sorted* order — a random
/// gather over `bodies` that was cache-bound and, at 1M, the single biggest
/// chunk of the build (~55 ms). The codes fall out of the sort for free.
fn morton_sorted(bodies: &[Body], center: DVec3, half_width: f64) -> Vec<(u64, u32)> {
    // Compute each body's Morton code ONCE (in body order — sequential, cache
    // friendly), then sort (code, index) pairs. (`sort_by_key` would recompute
    // the code on every comparison — O(n log n) code evaluations.)
    let mut keyed: Vec<(u64, u32)> = bodies
        .iter()
        .enumerate()
        .map(|(i, b)| (morton_code(b.pos, center, half_width), i as u32))
        .collect();
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        keyed.par_sort_unstable();
    }
    #[cfg(not(feature = "parallel"))]
    keyed.sort_unstable();
    keyed
}

/// Spreads a 21-bit integer so its bits occupy every third position, ready to
/// be OR-ed together with two other axes into a 3D Morton code. Standard
/// "magic bits" constants for a 21-bit-per-axis interleave into 64 bits.
fn split3(x: u64) -> u64 {
    let mut x = x & 0x1f_ffff;
    x = (x | x << 32) & 0x1f00000000ffff;
    x = (x | x << 16) & 0x1f0000ff0000ff;
    x = (x | x << 8) & 0x100f00f00f00f00f;
    x = (x | x << 4) & 0x10c30c30c30c30c3;
    x = (x | x << 2) & 0x1249249249249249;
    x
}

/// Inserts one body into an arena (see `Octree::build` for the algorithm).
/// Free function so subtrees can be built into standalone arenas in parallel.
fn insert_into(nodes: &mut Vec<Node>, node_idx: usize, body_idx: usize, bodies: &[Body], depth: u32) {
    let b = bodies[body_idx];

    // Accumulate mass and center-of-mass on every node along the path.
    {
        let node = &mut nodes[node_idx];
        let new_mass = node.mass + b.mass;
        node.com = (node.com * node.mass + b.pos * b.mass) / new_mass;
        node.mass = new_mass;
    }

    if nodes[node_idx].is_subdivided() {
        let center = nodes[node_idx].center;
        let oct = octant_index(center, b.pos);
        let child = get_or_create_child_in(nodes, node_idx, oct);
        insert_into(nodes, child, body_idx, bodies, depth + 1);
        return;
    }

    if let Some(existing) = nodes[node_idx].body {
        if depth >= MAX_DEPTH {
            // Coincident bodies past MAX_DEPTH: leave merged in this leaf (see
            // the note in the original method — same limitation).
            return;
        }
        nodes[node_idx].body = None;
        nodes[node_idx].subdivided = true;
        let center = nodes[node_idx].center;

        let existing_pos = bodies[existing].pos;
        let oct_existing = octant_index(center, existing_pos);
        let child_existing = get_or_create_child_in(nodes, node_idx, oct_existing);
        insert_into(nodes, child_existing, existing, bodies, depth + 1);

        let oct_new = octant_index(center, b.pos);
        let child_new = get_or_create_child_in(nodes, node_idx, oct_new);
        insert_into(nodes, child_new, body_idx, bodies, depth + 1);
        return;
    }

    nodes[node_idx].body = Some(body_idx);
}

fn get_or_create_child_in(nodes: &mut Vec<Node>, node_idx: usize, octant: usize) -> usize {
    let existing = nodes[node_idx].children[octant];
    if existing != NONE {
        return existing as usize;
    }
    let center = nodes[node_idx].center;
    let half_width = nodes[node_idx].half_width;
    let new_center = child_center(center, half_width, octant);
    let child = Node::new_empty(new_center, half_width * 0.5);
    let idx = nodes.len();
    nodes.push(child);
    nodes[node_idx].children[octant] = idx as u32;
    idx
}

/// Builds the node arena for `bodies` (indices given in Morton `order`).
/// Parallelizes construction when the `parallel` feature is on and N is large.
fn build_arena(bodies: &[Body], order: &[usize], center: DVec3, half_width: f64) -> Vec<Node> {
    #[cfg(feature = "parallel")]
    {
        if order.len() >= PARALLEL_BUILD_MIN {
            return build_arena_parallel(bodies, order, center, half_width);
        }
    }
    build_arena_sequential(bodies, order, center, half_width)
}

fn build_arena_sequential(
    bodies: &[Body],
    order: &[usize],
    center: DVec3,
    half_width: f64,
) -> Vec<Node> {
    // ~1.5 nodes/body for a well-spread cloud; over-reserve to avoid reallocs.
    let mut nodes = Vec::with_capacity(order.len() * 2 + 1);
    nodes.push(Node::new_empty(center, half_width));
    for &i in order {
        insert_into(&mut nodes, 0, i, bodies, 0);
    }
    nodes
}

/// Depth at which the tree is split for parallel construction: 8^SPLIT_DEPTH
/// top cells, each an independent subtree.
#[cfg(feature = "parallel")]
const SPLIT_DEPTH: usize = 3;
/// Below this body count the parallel build's overhead isn't worth it.
#[cfg(feature = "parallel")]
const PARALLEL_BUILD_MIN: usize = 50_000;

/// Parallel tree build. Morton order equals octant-path order, so bodies
/// sharing a depth-`SPLIT_DEPTH` cell are contiguous; each cell's subtree is
/// built independently (rayon), then the small shared top is assembled and the
/// subtrees are stitched in. The `children > parent` arena invariant is
/// preserved (top nodes get the lowest indices), so the quadrupole sweep still
/// works.
#[cfg(feature = "parallel")]
fn build_arena_parallel(
    bodies: &[Body],
    order: &[usize],
    center: DVec3,
    half_width: f64,
) -> Vec<Node> {
    use rayon::prelude::*;

    struct Cell {
        path: [usize; SPLIT_DEPTH],
        center: DVec3,
        hw: f64,
        start: usize,
        end: usize,
    }

    // 1. Partition the sorted bodies into contiguous cell ranges.
    let mut cells: Vec<Cell> = Vec::new();
    let mut k = 0usize;
    while k < order.len() {
        let (path, cc, chw) = cell_of(bodies[order[k]].pos, center, half_width);
        let start = k;
        k += 1;
        while k < order.len() {
            let (p2, _, _) = cell_of(bodies[order[k]].pos, center, half_width);
            if p2 != path {
                break;
            }
            k += 1;
        }
        cells.push(Cell { path, center: cc, hw: chw, start, end: k });
    }

    // 2. Build each cell's subtree in parallel.
    let subtrees: Vec<Vec<Node>> = cells
        .par_iter()
        .map(|c| {
            let mut nodes = Vec::with_capacity((c.end - c.start) * 2 + 1);
            nodes.push(Node::new_empty(c.center, c.hw));
            for &i in &order[c.start..c.end] {
                insert_into(&mut nodes, 0, i, bodies, SPLIT_DEPTH as u32);
            }
            nodes
        })
        .collect();

    // 3. Build the shared top (levels 0..SPLIT_DEPTH-1) first, so top nodes take
    //    the lowest indices. Record each cell's parent node + final octant.
    let mut nodes = vec![Node::new_empty(center, half_width)];
    let mut parents: Vec<(usize, usize)> = Vec::with_capacity(cells.len());
    for c in &cells {
        let mut cur = 0usize;
        for &oct in c.path.iter().take(SPLIT_DEPTH - 1) {
            nodes[cur].subdivided = true;
            cur = get_or_create_child_in(&mut nodes, cur, oct);
        }
        nodes[cur].subdivided = true;
        parents.push((cur, c.path[SPLIT_DEPTH - 1]));
    }
    let top_count = nodes.len();

    // 4. Append each subtree (offsetting its child indices) and link it in.
    for (subtree, &(parent, last_oct)) in subtrees.into_iter().zip(parents.iter()) {
        let base = nodes.len() as u32;
        for mut node in subtree {
            for ch in node.children.iter_mut() {
                if *ch != NONE {
                    *ch += base;
                }
            }
            nodes.push(node);
        }
        nodes[parent].children[last_oct] = base;
    }

    // 5. The subtree nodes carry correct mass/com (from insert); the top nodes
    //    don't. Fill them bottom-up (children already correct or higher-indexed).
    for idx in (0..top_count).rev() {
        if !nodes[idx].subdivided {
            continue;
        }
        let mut mass = 0.0;
        let mut com = DVec3::ZERO;
        for c in 0..8 {
            let ch = nodes[idx].children[c];
            if ch != NONE {
                let cm = nodes[ch as usize].mass;
                mass += cm;
                com += nodes[ch as usize].com * cm;
            }
        }
        if mass > 0.0 {
            com /= mass;
        }
        nodes[idx].mass = mass;
        nodes[idx].com = com;
    }

    nodes
}

/// Descends `SPLIT_DEPTH` levels from the root to find a position's top cell:
/// the octant path plus that cell's center and half-width.
#[cfg(feature = "parallel")]
fn cell_of(pos: DVec3, root_center: DVec3, root_hw: f64) -> ([usize; SPLIT_DEPTH], DVec3, f64) {
    let mut c = root_center;
    let mut hw = root_hw;
    let mut path = [0usize; SPLIT_DEPTH];
    for slot in path.iter_mut() {
        let oct = octant_index(c, pos);
        *slot = oct;
        c = child_center(c, hw, oct);
        hw *= 0.5;
    }
    (path, c, hw)
}

fn octant_index(center: DVec3, p: DVec3) -> usize {
    let mut idx = 0;
    if p.x >= center.x {
        idx |= 1;
    }
    if p.y >= center.y {
        idx |= 2;
    }
    if p.z >= center.z {
        idx |= 4;
    }
    idx
}

fn child_center(center: DVec3, half_width: f64, octant: usize) -> DVec3 {
    let quarter = half_width * 0.5;
    let dx = if octant & 1 != 0 { quarter } else { -quarter };
    let dy = if octant & 2 != 0 { quarter } else { -quarter };
    let dz = if octant & 4 != 0 { quarter } else { -quarter };
    center + DVec3::new(dx, dy, dz)
}

fn bounding_cube(bodies: &[Body]) -> (DVec3, f64) {
    if bodies.is_empty() {
        return (DVec3::ZERO, 1.0);
    }
    let mut min = bodies[0].pos;
    let mut max = bodies[0].pos;
    for b in bodies.iter() {
        min = min.min(b.pos);
        max = max.max(b.pos);
    }
    let center = (min + max) * 0.5;
    let extent = (max - min).max_element().max(1e-9);
    // Pad slightly so bodies sitting exactly on a boundary plane don't cause
    // ambiguous octant classification.
    let half_width = extent * 0.5 * 1.001 + 1e-9;
    (center, half_width)
}

/// Builds the GPU Barnes-Hut node array **directly**, top-down from the
/// Morton-sorted bodies, bucketing any range of `<= bucket_size` bodies into a
/// single leaf. Because Morton order equals octant-path order, each cell's
/// bodies are a contiguous range that partitions into 8 contiguous octant
/// sub-ranges by a single scan. This builds the (~`bucket_size`× smaller)
/// bucketed tree in one pass — far faster than building a full single-body-leaf
/// octree and collapsing it, which is the point at 1M. Nodes come out in DFS
/// order (children after parent). Returns `(nodes, morton_order)`.
#[cfg(feature = "gpu")]
pub(crate) fn build_gpu_tree(
    bodies: &[Body],
    bucket_size: usize,
) -> (Vec<crate::gpu::GpuNode>, Vec<usize>) {
    let (center, half_width) = bounding_cube(bodies);
    // Sort once; keep both the order and the codes. Recomputing the codes here
    // (in sorted order) was a cache-bound random gather over `bodies` — at 1M
    // the single biggest chunk of the build (~55 ms). Now they come free.
    let keyed = morton_sorted(bodies, center, half_width);
    let order: Vec<usize> = keyed.iter().map(|&(_, i)| i as usize).collect();
    let codes: Vec<u64> = keyed.iter().map(|&(c, _)| c).collect();
    let mut out = Vec::new();
    if !order.is_empty() {
        build_gpu_node(
            bodies,
            &order,
            &codes,
            0,
            order.len(),
            center,
            half_width,
            0,
            bucket_size,
            &mut out,
        );
    }
    (out, order)
}

/// Emits node for bodies `order[lo..hi]` (a cell at `center`/`half_width`) and
/// its subtree; returns `(emitted_index, com, mass)`.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn build_gpu_node(
    bodies: &[Body],
    order: &[usize],
    codes: &[u64],
    lo: usize,
    hi: usize,
    center: DVec3,
    half_width: f64,
    depth: u32,
    bucket_size: usize,
    out: &mut Vec<crate::gpu::GpuNode>,
) -> (u32, DVec3, f64) {
    let my = out.len() as u32;
    out.push(crate::gpu::GpuNode {
        com: [0.0; 3],
        mass: 0.0,
        half_width: half_width as f32,
        is_leaf: 1,
        body_start: lo as u32,
        body_count: (hi - lo) as u32,
        children: [NONE; 8],
    });

    // Bucket leaf: small enough, or the Morton code can no longer discriminate
    // (bodies within one finest quantization cell — effectively coincident).
    if hi - lo <= bucket_size || depth >= MORTON_LEVELS {
        let mut mass = 0.0;
        let mut com = DVec3::ZERO;
        for &i in &order[lo..hi] {
            let b = bodies[i];
            com += b.pos * b.mass;
            mass += b.mass;
        }
        if mass > 0.0 {
            com /= mass;
        }
        out[my as usize].com = [com.x as f32, com.y as f32, com.z as f32];
        out[my as usize].mass = mass as f32;
        return (my, com, mass);
    }

    // Partition [lo,hi) into 8 contiguous octant sub-ranges using the Morton
    // code bits for this depth. Because the range already shares all higher
    // bits and the codes are sorted, this octant is non-decreasing across it —
    // and, being the same bits the sort used, it never disagrees with the
    // geometry (unlike a fresh `octant_index` float compare, which mis-sorts a
    // body sitting exactly on a cell-center plane).
    let mut bounds = [lo; 9];
    let mut k = lo;
    for (oct, slot) in bounds.iter_mut().enumerate().take(8) {
        *slot = k;
        while k < hi && morton_octant(codes[k], depth) == oct {
            k += 1;
        }
    }
    bounds[8] = hi;

    let mut children = [NONE; 8];
    let mut mass = 0.0;
    let mut com = DVec3::ZERO;
    for oct in 0..8 {
        let (clo, chi) = (bounds[oct], bounds[oct + 1]);
        if chi > clo {
            let cc = child_center(center, half_width, oct);
            let (cidx, ccom, cmass) = build_gpu_node(
                bodies,
                order,
                codes,
                clo,
                chi,
                cc,
                half_width * 0.5,
                depth + 1,
                bucket_size,
                out,
            );
            children[oct] = cidx;
            com += ccom * cmass;
            mass += cmass;
        }
    }
    if mass > 0.0 {
        com /= mass;
    }
    let node = &mut out[my as usize];
    node.com = [com.x as f32, com.y as f32, com.z as f32];
    node.mass = mass as f32;
    node.is_leaf = 0;
    node.body_start = 0;
    node.body_count = 0;
    node.children = children;
    (my, com, mass)
}

#[cfg(all(test, feature = "parallel"))]
mod parallel_build_tests {
    use super::*;

    /// The parallel build must produce the same forces as the sequential build.
    /// (Node *counts* can differ — the parallel path forces sparse bodies down
    /// to SPLIT_DEPTH, adding single-child chains — but those chains carry the
    /// same center of mass, so accelerations are identical.)
    #[test]
    fn parallel_build_matches_sequential() {
        let n = 60_000; // above PARALLEL_BUILD_MIN, so build_arena would go parallel
        let mut seed = 0x1234_5678u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f64 / (1u64 << 31) as f64) - 1.0
        };
        let bodies: Vec<Body> = (0..n)
            .map(|_| {
                Body::new(
                    DVec3::new(rnd() * 500.0, rnd() * 500.0, rnd() * 500.0),
                    DVec3::ZERO,
                    rnd() + 1.5,
                )
            })
            .collect();

        let (center, hw) = bounding_cube(&bodies);
        let order = morton_order(&bodies, center, hw);
        let seq = build_arena_sequential(&bodies, &order, center, hw);
        let par = build_arena_parallel(&bodies, &order, center, hw);

        let make = |nodes| {
            let mut t = Octree {
                nodes,
                order: order.clone(),
                theta: 0.5,
                softening: 1e-2,
                g: 1.0,
            };
            t.finalize_quadrupoles(&bodies);
            t
        };
        let tree_seq = make(seq);
        let tree_par = make(par);

        // Total mass at the root must match tightly.
        assert!((tree_seq.nodes[0].mass - tree_par.nodes[0].mass).abs() < 1e-6);

        let mut max_rel = 0.0f64;
        for &i in order.iter().step_by(311) {
            let a = tree_seq.acceleration_at(bodies[i].pos, Some(i));
            let b = tree_par.acceleration_at(bodies[i].pos, Some(i));
            max_rel = max_rel.max((a - b).length() / b.length().max(1e-9));
        }
        assert!(
            max_rel < 1e-6,
            "parallel build accelerations differ from sequential: {max_rel}"
        );
    }
}
