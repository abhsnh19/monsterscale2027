//! HNSW with access tracing. Step-for-step port of `hnsw_cliff/hnsw.py`:
//! same level draw (SplitMix64), same heuristic, same heap tie-breaks
//! (candidates pop smallest (dist, id); the result set evicts largest dist,
//! smallest id first), same trace order. Distances are computed in f64:
//! squared L2 (hnswlib's L2Space) or cosine, 1 - a.b / (|a| |b|) (pgvector's
//! vector_cosine_ops), with each node's norm computed once.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use crate::formats::Graph;
use crate::rng::SplitMix64;

pub const KIND_LINKS: u8 = 0;
pub const KIND_VECTOR: u8 = 1;
pub const KIND_UPPER: u8 = 2;
/// Heap row of a result fetched after the search (pgvector's `SELECT id`).
pub const KIND_HEAP: u8 = 3;

pub const METRIC_L2: u8 = 0;
pub const METRIC_COSINE: u8 = 1;

pub fn metric_name(m: u8) -> &'static str {
    if m == METRIC_COSINE {
        "cosine"
    } else {
        "l2"
    }
}

pub fn parse_metric(s: &str) -> Result<u8, String> {
    match s {
        "l2" => Ok(METRIC_L2),
        "cosine" => Ok(METRIC_COSINE),
        _ => Err(format!("metric must be cosine or l2, not {s}")),
    }
}

pub type Trace = Vec<(u8, u32)>;

#[derive(Clone, Copy, PartialEq, Debug)]
struct D(f64);
impl Eq for D {}
impl PartialOrd for D {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for D {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// Squared L2 over f32 inputs, accumulated in f64.
#[inline]
#[allow(clippy::needless_range_loop)] // four independent accumulators, indexed on purpose
pub fn l2(a: &[f32], b: &[f32]) -> f64 {
    let mut s = [0f64; 4];
    let chunks = a.len() / 4;
    for c in 0..chunks {
        for k in 0..4 {
            let i = 4 * c + k;
            let d = a[i] as f64 - b[i] as f64;
            s[k] += d * d;
        }
    }
    let mut t = (s[0] + s[1]) + (s[2] + s[3]);
    for i in 4 * chunks..a.len() {
        let d = a[i] as f64 - b[i] as f64;
        t += d * d;
    }
    t
}

/// Dot product over f32 inputs, accumulated in f64.
#[inline]
#[allow(clippy::needless_range_loop)]
pub fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut s = [0f64; 4];
    let chunks = a.len() / 4;
    for c in 0..chunks {
        for k in 0..4 {
            let i = 4 * c + k;
            s[k] += a[i] as f64 * b[i] as f64;
        }
    }
    let mut t = (s[0] + s[1]) + (s[2] + s[3]);
    for i in 4 * chunks..a.len() {
        t += a[i] as f64 * b[i] as f64;
    }
    t
}

#[inline]
pub fn norm(a: &[f32]) -> f64 {
    dot(a, a).sqrt()
}

/// 1 - a.b / (|a| |b|); a zero vector is at distance 1 from everything.
#[inline]
pub fn cosine(a: &[f32], an: f64, b: &[f32], bn: f64) -> f64 {
    let den = an * bn;
    if den > 0.0 {
        1.0 - dot(a, b) / den
    } else {
        1.0
    }
}

pub struct Hnsw {
    pub dim: usize,
    pub m: usize,
    pub m0: usize,
    pub efc: usize,
    mult: f64,
    rng: SplitMix64,
    pub vecs: Vec<f32>,
    pub n: usize,
    pub levels: Vec<i32>,
    pub links: Vec<Vec<Vec<u32>>>,
    pub entry: i64,
    pub max_level: i32,
    pub metric: u8,
    norms: Vec<f64>,
    visited: Vec<u32>,
    epoch: u32,
}

impl Hnsw {
    pub fn new(dim: usize, m: usize, ef_construction: usize, seed: u64) -> Self {
        Self::with_metric(dim, m, ef_construction, seed, METRIC_L2)
    }

    pub fn with_metric(dim: usize, m: usize, ef_construction: usize, seed: u64, metric: u8) -> Self {
        assert!(m >= 2, "M must be at least 2");
        assert!(metric <= METRIC_COSINE, "unknown metric {metric}");
        Self {
            dim,
            m,
            m0: 2 * m,
            efc: ef_construction.max(m),
            mult: 1.0 / (m as f64).ln(),
            rng: SplitMix64::new(seed),
            vecs: Vec::new(),
            n: 0,
            levels: Vec::new(),
            links: Vec::new(),
            entry: -1,
            max_level: -1,
            metric,
            norms: Vec::new(),
            visited: Vec::new(),
            epoch: 0,
        }
    }

    #[inline]
    pub fn row(&self, i: u32) -> &[f32] {
        let i = i as usize;
        &self.vecs[i * self.dim..(i + 1) * self.dim]
    }

    /// Query norm for cosine; unused for l2.
    #[inline]
    fn qnorm(&self, q: &[f32]) -> f64 {
        if self.metric == METRIC_COSINE {
            norm(q)
        } else {
            0.0
        }
    }

    /// Distance from `q` (norm `qn`) to node `i`.
    #[inline]
    fn dist(&self, q: &[f32], qn: f64, i: u32) -> f64 {
        if self.metric == METRIC_COSINE {
            cosine(q, qn, self.row(i), self.norms[i as usize])
        } else {
            l2(q, self.row(i))
        }
    }

    fn new_epoch(&mut self) -> u32 {
        if self.visited.len() < self.n {
            self.visited.resize(self.n, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.visited.iter_mut().for_each(|v| *v = 0);
            self.epoch = 1;
        }
        self.epoch
    }

    // -------------------------------------------------------------- search
    fn greedy(&self, q: &[f32], mut ep: u32, top: i32, bottom: i32, mut trace: Option<&mut Trace>) -> (u32, f64) {
        let qn = self.qnorm(q);
        let mut d_ep = self.dist(q, qn, ep);
        if let Some(t) = trace.as_deref_mut() {
            t.push((KIND_VECTOR, ep));
        }
        let mut layer = top;
        while layer >= bottom {
            loop {
                if let Some(t) = trace.as_deref_mut() {
                    t.push((KIND_UPPER, ep));
                }
                let nb = &self.links[ep as usize][layer as usize];
                if nb.is_empty() {
                    break;
                }
                if let Some(t) = trace.as_deref_mut() {
                    t.extend(nb.iter().map(|&n| (KIND_VECTOR, n)));
                }
                let (mut bi, mut bd) = (0usize, f64::INFINITY);
                for (i, &n) in nb.iter().enumerate() {
                    let d = self.dist(q, qn, n);
                    if d < bd {
                        bd = d;
                        bi = i;
                    }
                }
                if bd < d_ep {
                    d_ep = bd;
                    ep = nb[bi];
                } else {
                    break;
                }
            }
            layer -= 1;
        }
        (ep, d_ep)
    }

    /// Beam search on one layer. Returns (dist, id) sorted ascending.
    pub fn search_layer(&mut self, q: &[f32], eps: &[u32], ef: usize, layer: usize, mut trace: Option<&mut Trace>) -> Vec<(f64, u32)> {
        let qn = self.qnorm(q);
        let ep = self.new_epoch();
        for &e in eps {
            self.visited[e as usize] = ep;
        }
        let mut cand: BinaryHeap<Reverse<(D, u32)>> = BinaryHeap::new();
        let mut best: BinaryHeap<(D, Reverse<u32>)> = BinaryHeap::new();
        for &e in eps {
            let d = self.dist(q, qn, e);
            if let Some(t) = trace.as_deref_mut() {
                t.push((KIND_VECTOR, e));
            }
            cand.push(Reverse((D(d), e)));
            best.push((D(d), Reverse(e)));
        }
        while best.len() > ef {
            best.pop();
        }
        let kind = if layer == 0 { KIND_LINKS } else { KIND_UPPER };
        let mut nb: Vec<u32> = Vec::new();
        let mut dn: Vec<f64> = Vec::new();
        while let Some(Reverse((D(dc), c))) = cand.pop() {
            if dc > best.peek().unwrap().0 .0 {
                break;
            }
            if let Some(t) = trace.as_deref_mut() {
                t.push((kind, c));
            }
            nb.clear();
            for &x in &self.links[c as usize][layer] {
                if self.visited[x as usize] != ep {
                    nb.push(x);
                }
            }
            if nb.is_empty() {
                continue;
            }
            for &x in &nb {
                self.visited[x as usize] = ep;
            }
            dn.clear();
            dn.extend(nb.iter().map(|&x| self.dist(q, qn, x)));
            if let Some(t) = trace.as_deref_mut() {
                t.extend(nb.iter().map(|&x| (KIND_VECTOR, x)));
            }
            let mut worst = best.peek().unwrap().0 .0;
            for (&d, &x) in dn.iter().zip(nb.iter()) {
                if best.len() < ef || d < worst {
                    cand.push(Reverse((D(d), x)));
                    best.push((D(d), Reverse(x)));
                    if best.len() > ef {
                        best.pop();
                    }
                    worst = best.peek().unwrap().0 .0;
                }
            }
        }
        let mut res: Vec<(f64, u32)> = best.into_iter().map(|(D(d), Reverse(x))| (d, x)).collect();
        res.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        res
    }

    pub fn search(&mut self, q: &[f32], k: usize, ef: usize, mut trace: Option<&mut Trace>) -> Vec<u32> {
        if self.n == 0 {
            return Vec::new();
        }
        let (ep, _) = self.greedy(q, self.entry as u32, self.max_level, 1, trace.as_deref_mut());
        let found = self.search_layer(q, &[ep], ef.max(k), 0, trace.as_deref_mut());
        let result: Vec<u32> = found.iter().take(k).map(|&(_, x)| x).collect();
        if let Some(t) = trace {
            t.extend(result.iter().map(|&x| (KIND_HEAP, x)));
        }
        result
    }

    // -------------------------------------------------------------- build
    /// getNeighborsByHeuristic2; `cands` sorted ascending by distance to the base.
    fn select(&self, cands: &[(f64, u32)], m: usize) -> Vec<u32> {
        if cands.len() <= m {
            return cands.iter().map(|&(_, x)| x).collect();
        }
        let mut kept: Vec<u32> = Vec::with_capacity(m);
        for &(d, e) in cands {
            if kept.len() >= m {
                break;
            }
            let (re, rn) = (self.row(e), self.norms.get(e as usize).copied().unwrap_or(0.0));
            if kept.iter().any(|&r| self.dist(re, rn, r) < d) {
                continue;
            }
            kept.push(e);
        }
        kept
    }

    pub fn add(&mut self, x: &[f32]) -> u32 {
        assert_eq!(x.len(), self.dim);
        let i = self.n as u32;
        self.vecs.extend_from_slice(x);
        self.norms.push(norm(x));
        self.n += 1;
        let level = (-self.rng.uniform().ln() * self.mult) as i32;
        self.levels.push(level);
        self.links.push(vec![Vec::new(); level as usize + 1]);
        if self.entry < 0 {
            self.entry = i as i64;
            self.max_level = level;
            return i;
        }
        let xq = x.to_vec();
        let mut ep = self.entry as u32;
        if level < self.max_level {
            ep = self.greedy(&xq, ep, self.max_level, level + 1, None).0;
        }
        let mut eps = vec![ep];
        let mut layer = level.min(self.max_level);
        while layer >= 0 {
            let l = layer as usize;
            let found = self.search_layer(&xq, &eps, self.efc, l, None);
            let chosen = self.select(&found, self.m);
            self.links[i as usize][l] = chosen.clone();
            let cap = if l == 0 { self.m0 } else { self.m };
            for &nn in &chosen {
                if self.links[nn as usize][l].len() < cap {
                    self.links[nn as usize][l].push(i);
                    continue;
                }
                let mut pool = self.links[nn as usize][l].clone();
                pool.push(i);
                let (base, bn) = (self.row(nn), self.norms[nn as usize]);
                let dp: Vec<f64> = pool.iter().map(|&p| self.dist(base, bn, p)).collect();
                let mut idx: Vec<usize> = (0..pool.len()).collect();
                idx.sort_by(|&a, &b| dp[a].total_cmp(&dp[b])); // stable, like np.argsort(kind="stable")
                let sorted: Vec<(f64, u32)> = idx.iter().map(|&j| (dp[j], pool[j])).collect();
                self.links[nn as usize][l] = self.select(&sorted, cap);
            }
            eps = found.iter().map(|&(_, x)| x).collect();
            layer -= 1;
        }
        if level > self.max_level {
            self.entry = i as i64;
            self.max_level = level;
        }
        i
    }

    // -------------------------------------------------------------- io
    pub fn to_graph(&self) -> Graph {
        let mut layers = Vec::new();
        if self.max_level >= 0 {
            for layer in 0..=self.max_level {
                let mut off = vec![0u64];
                let mut ids = Vec::new();
                for node in 0..self.n {
                    if self.levels[node] >= layer {
                        ids.extend_from_slice(&self.links[node][layer as usize]);
                    }
                    off.push(ids.len() as u64);
                }
                layers.push((off, ids));
            }
        }
        Graph {
            m: self.m as u32,
            efc: self.efc as u32,
            d: self.dim as u32,
            n: self.n as u64,
            entry: self.entry,
            max_level: self.max_level,
            levels: self.levels.clone(),
            layers,
            metric: self.metric,
        }
    }

    pub fn from_graph(g: &Graph, vecs: Vec<f32>) -> Self {
        assert_eq!(vecs.len(), g.n as usize * g.d as usize, "vectors do not match the graph");
        let mut h = Hnsw::with_metric(g.d as usize, g.m as usize, g.efc as usize, 0, g.metric);
        h.norms = vecs.chunks_exact(g.d as usize).map(norm).collect();
        h.vecs = vecs;
        h.n = g.n as usize;
        h.levels = g.levels.clone();
        h.links = h.levels.iter().map(|&lv| vec![Vec::new(); lv as usize + 1]).collect();
        for (layer, (off, ids)) in g.layers.iter().enumerate() {
            for node in 0..h.n {
                if h.levels[node] >= layer as i32 {
                    h.links[node][layer] = ids[off[node] as usize..off[node + 1] as usize].to_vec();
                }
            }
        }
        h.entry = g.entry;
        h.max_level = g.max_level;
        h
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::data::brute_force_topk;

    /// Clustered test data from SplitMix64 + Box-Muller.
    pub fn clustered(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut r = SplitMix64::new(seed);
        let mut normal = || {
            let (u1, u2) = (r.uniform(), r.uniform());
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };
        let centers: Vec<f64> = (0..8 * d).map(|_| 3.0 * normal()).collect();
        let mut out = Vec::with_capacity(n * d);
        for i in 0..n {
            let c = i % 8;
            for j in 0..d {
                out.push((centers[c * d + j] + normal()) as f32);
            }
        }
        out
    }

    pub fn build(n: usize, d: usize) -> (Hnsw, Vec<f32>) {
        let x = clustered(n, d, 1);
        let mut h = Hnsw::new(d, 8, 48, 1);
        for i in 0..n {
            h.add(&x[i * d..(i + 1) * d]);
        }
        (h, x)
    }

    #[test]
    fn recall_and_degree_caps() {
        let (n, d) = (1500, 16);
        let (mut h, x) = build(n, d);
        let qs = clustered(60, d, 99);
        let truth = brute_force_topk(&x, n, d, &qs, 10, 0);
        // 16-d Gaussian blobs have no low-dimensional structure, so recall at a
        // small beam is modest; a correct search converges as the beam widens.
        let mut recall = |ef: usize| {
            let mut hit = 0;
            for (qi, t) in truth.iter().enumerate() {
                let got = h.search(&qs[qi * d..(qi + 1) * d], 10, ef, None);
                hit += got.iter().filter(|g| t.contains(g)).count();
            }
            hit as f64 / 600.0
        };
        let (r64, r400) = (recall(64), recall(400));
        assert!(r64 >= 0.8, "recall@ef64 {r64}");
        assert!(r400 >= 0.99 && r400 >= r64, "recall@ef400 {r400} (ef64 {r64})");
        for node in 0..h.n {
            assert!(h.links[node][0].len() <= 2 * h.m);
            for layer in 1..=h.levels[node] as usize {
                assert!(h.links[node][layer].len() <= h.m);
            }
        }
    }

    #[test]
    fn cosine_search_ends_with_heap_fetches() {
        let (n, d) = (800, 16);
        let x = clustered(n, d, 3);
        let mut h = Hnsw::with_metric(d, 8, 48, 1, METRIC_COSINE);
        for i in 0..n {
            h.add(&x[i * d..(i + 1) * d]);
        }
        let qs = clustered(40, d, 77);
        let truth = brute_force_topk(&x, n, d, &qs, 10, METRIC_COSINE);
        let mut hit = 0;
        for (qi, t) in truth.iter().enumerate() {
            let mut tr = Vec::new();
            let got = h.search(&qs[qi * d..(qi + 1) * d], 10, 200, Some(&mut tr));
            hit += got.iter().filter(|g| t.contains(g)).count();
            let tail: Vec<u32> = tr[tr.len() - 10..].iter().map(|&(k, x)| {
                assert_eq!(k, KIND_HEAP);
                x
            }).collect();
            assert_eq!(tail, got);
        }
        assert!(hit as f64 / 400.0 >= 0.97, "cosine recall {hit}/400");
        let g = h.to_graph();
        assert_eq!(g.metric, METRIC_COSINE);
        assert_eq!(Hnsw::from_graph(&g, x).metric, METRIC_COSINE);
    }

    #[test]
    fn deterministic_and_graph_roundtrip() {
        let (a, x) = build(400, 8);
        let (b, _) = build(400, 8);
        assert_eq!(a.links, b.links);
        let g = a.to_graph();
        let mut c = Hnsw::from_graph(&g, x);
        assert_eq!(c.links, a.links);
        let q = vec![0.5f32; 8];
        let mut t = Vec::new();
        c.search(&q, 10, 32, Some(&mut t));
        assert!(t.iter().any(|&(k, _)| k == KIND_LINKS));
    }
}

#[cfg(test)]
mod edge_tests {
    use super::tests::build;
    use super::*;

    #[test]
    fn metric_names_round_trip() {
        for s in ["l2", "cosine"] {
            assert_eq!(metric_name(parse_metric(s).unwrap()), s);
        }
        assert_eq!(parse_metric("ip").unwrap_err(), "metric must be cosine or l2, not ip");
    }

    #[test]
    fn empty_index_searches_to_nothing_and_has_no_layers() {
        let mut h = Hnsw::with_metric(4, 4, 8, 1, METRIC_L2);
        assert!(h.search(&[0.0; 4], 10, 10, None).is_empty());
        let g = h.to_graph();
        assert!(g.layers.is_empty());
        let p = std::env::temp_dir().join(format!("hnsw-cliff-empty-{}.hnswg", std::process::id()));
        crate::formats::write_graph(&p, &g).unwrap();
        assert_eq!(crate::formats::read_graph(&p).unwrap(), g);
    }

    #[test]
    fn epoch_wrap_clears_visited_marks() {
        let (mut h, x) = build(200, 8);
        let want = h.search(&x[..8], 5, 20, None);
        h.epoch = u32::MAX;
        assert_eq!(h.search(&x[..8], 5, 20, None), want);
        assert!(h.epoch < 100);
    }

    #[test]
    fn search_layer_keeps_only_ef_entry_points() {
        let (mut h, x) = build(200, 8);
        let r = h.search_layer(&x[..8], &[0, 1, 2, 3], 1, 0, None);
        assert_eq!(r.len(), 1);
    }
}
