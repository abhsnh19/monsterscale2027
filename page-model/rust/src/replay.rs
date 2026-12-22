//! LRU faults at every cache size from one stack-distance pass. Mirrors
//! `hnsw_cliff/replay.py`; see its docstring for the stream layout.

use std::collections::HashMap;
use std::ops::Range;

use crate::json::J;

pub const COLD: u64 = u64::MAX;

#[allow(clippy::manual_isolate_lowest_one)] // keeps the crate building on older stable toolchains
fn fenwick_add(tree: &mut [i64], mut i: usize, v: i64) {
    while i < tree.len() {
        tree[i] += v;
        i += i & i.wrapping_neg();
    }
}

#[allow(clippy::manual_isolate_lowest_one)]
fn fenwick_prefix(tree: &[i64], mut i: usize) -> i64 {
    let mut s = 0;
    while i > 0 {
        s += tree[i];
        i -= i & i.wrapping_neg();
    }
    s
}

/// LRU stack distance per reference: 1 = most recently used page, COLD = first touch.
pub fn stack_distances(pages: &[u64]) -> Vec<u64> {
    let n = pages.len();
    let mut tree = vec![0i64; n + 1];
    let maxp = pages.iter().copied().max().unwrap_or(0);
    let dense = maxp < (1 << 28);
    let mut last_v: Vec<usize> = if dense { vec![usize::MAX; maxp as usize + 1] } else { Vec::new() };
    let mut last_h: HashMap<u64, usize> = HashMap::new();
    let mut out = vec![COLD; n];
    for (t, &p) in pages.iter().enumerate() {
        let prev = if dense {
            let v = last_v[p as usize];
            (v != usize::MAX).then_some(v)
        } else {
            last_h.get(&p).copied()
        };
        if let Some(prev) = prev {
            let s = fenwick_prefix(&tree, t) - fenwick_prefix(&tree, prev + 1);
            out[t] = (s + 1) as u64;
            fenwick_add(&mut tree, prev + 1, -1);
        }
        fenwick_add(&mut tree, t + 1, 1);
        if dense {
            last_v[p as usize] = t;
        } else {
            last_h.insert(p, t);
        }
    }
    out
}

/// Reference LRU simulation (tests only): true where the reference misses.
pub fn lru_faults(pages: &[u64], capacity: usize) -> Vec<bool> {
    use std::collections::VecDeque;
    let mut q: VecDeque<u64> = VecDeque::new();
    pages
        .iter()
        .map(|&p| {
            if let Some(pos) = q.iter().position(|&x| x == p) {
                q.remove(pos);
                q.push_back(p);
                false
            } else {
                q.push_back(p);
                if q.len() > capacity {
                    q.pop_front();
                }
                true
            }
        })
        .collect()
}

/// numpy.percentile with the default linear interpolation.
pub fn percentile(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = (s.len() - 1) as f64 * q / 100.0;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    s[lo] + (s[hi] - s[lo]) * (idx - lo as f64)
}

pub struct FaultModel {
    pub stream: Vec<u64>,
    pub qid: Vec<i64>,
    pub sd: Vec<u64>,
    pub unpinned: Vec<bool>,
    pub n_warm: usize,
    pub n_measured: usize,
    pub total_pages: u64,
    pub n_pinned: u64,
    pub accesses: Vec<u64>,
}

impl FaultModel {
    pub fn new(query_pages: &[Vec<u64>], n_warm: usize, total_pages: u64, pinned: Range<u64>) -> Self {
        let len: usize = total_pages as usize + query_pages.iter().map(|p| p.len()).sum::<usize>();
        let mut stream = Vec::with_capacity(len);
        let mut qid = Vec::with_capacity(len);
        stream.extend(0..total_pages);
        qid.resize(total_pages as usize, -1i64);
        for (i, p) in query_pages.iter().enumerate() {
            stream.extend_from_slice(p);
            qid.extend(std::iter::repeat_n(i as i64, p.len()));
        }
        let unpinned: Vec<bool> = stream.iter().map(|p| !pinned.contains(p)).collect();
        let filtered: Vec<u64> = stream.iter().zip(&unpinned).filter(|(_, &u)| u).map(|(&p, _)| p).collect();
        let sdf = stack_distances(&filtered);
        let mut sd = vec![0u64; stream.len()];
        let mut j = 0;
        for (i, &u) in unpinned.iter().enumerate() {
            if u {
                sd[i] = sdf[j];
                j += 1;
            }
        }
        let n_measured = query_pages.len() - n_warm;
        let mut accesses = vec![0u64; n_measured];
        for &q in &qid {
            if q >= n_warm as i64 {
                accesses[q as usize - n_warm] += 1;
            }
        }
        Self {
            stream,
            qid,
            sd,
            unpinned,
            n_warm,
            n_measured,
            total_pages,
            n_pinned: pinned.end - pinned.start,
            accesses,
        }
    }

    fn capacity(&self, ratio: f64) -> Option<u64> {
        let cap = (ratio * self.total_pages as f64) as i64 - self.n_pinned as i64;
        (cap >= 1).then_some(cap as u64)
    }

    fn is_miss(&self, i: usize, cap: u64) -> bool {
        self.qid[i] >= self.n_warm as i64 && self.unpinned[i] && self.sd[i] > cap
    }

    pub fn faults_per_query(&self, ratio: f64) -> Option<Vec<u64>> {
        let cap = self.capacity(ratio)?;
        let mut f = vec![0u64; self.n_measured];
        for i in 0..self.stream.len() {
            if self.is_miss(i, cap) {
                f[self.qid[i] as usize - self.n_warm] += 1;
            }
        }
        Some(f)
    }

    pub fn curve(&self, ratios: &[f64]) -> J {
        let acc_sum: u64 = self.accesses.iter().sum();
        let acc_mean = acc_sum as f64 / self.n_measured.max(1) as f64;
        J::Arr(
            ratios
                .iter()
                .map(|&r| {
                    let mut row = J::obj();
                    row.set("cache_ratio", r.into())
                        .set("index_over_cache", (1.0 / r).into())
                        .set("cache_pages", ((r * self.total_pages as f64) as i64).into());
                    match self.faults_per_query(r) {
                        None => {
                            row.set("feasible", false.into());
                        }
                        Some(f) => {
                            let fx: Vec<f64> = f.iter().map(|&x| x as f64).collect();
                            let sum: u64 = f.iter().sum();
                            row.set("feasible", true.into())
                                .set("faults_mean", (sum as f64 / f.len().max(1) as f64).into())
                                .set("faults_p50", percentile(&fx, 50.0).into())
                                .set("faults_p99", percentile(&fx, 99.0).into())
                                .set("faults_max", f.iter().copied().max().unwrap_or(0).into())
                                .set("accesses_mean", acc_mean.into())
                                .set("hit_rate", (1.0 - sum as f64 / acc_sum.max(1) as f64).into());
                        }
                    }
                    row
                })
                .collect(),
        )
    }

    /// Faulting pages per measured query, in access order.
    pub fn misses(&self, ratio: f64, n_queries: usize) -> Option<Vec<Vec<u64>>> {
        let cap = self.capacity(ratio)?;
        let n = n_queries.min(self.n_measured);
        let mut out = vec![Vec::new(); n];
        for i in 0..self.stream.len() {
            if self.is_miss(i, cap) {
                let q = self.qid[i] as usize - self.n_warm;
                if q < n {
                    out[q].push(self.stream[i]);
                }
            }
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    #[test]
    fn agrees_with_reference_lru() {
        let mut r = SplitMix64::new(4);
        // skewed stream over 200 pages
        let pages: Vec<u64> = (0..3000).map(|_| ((r.uniform().powi(3)) * 200.0) as u64).collect();
        let sd = stack_distances(&pages);
        for cap in [1usize, 5, 20, 80, 199, 250] {
            let miss: Vec<bool> = sd.iter().map(|&d| d > cap as u64).collect();
            assert_eq!(miss, lru_faults(&pages, cap), "capacity {cap}");
        }
    }

    #[test]
    fn resident_index_never_faults_and_curve_is_monotone() {
        let mut r = SplitMix64::new(9);
        let q: Vec<Vec<u64>> = (0..40).map(|_| (0..50).map(|_| r.next_u64() % 300).collect()).collect();
        let m = FaultModel::new(&q, 20, 300, 0..0);
        let f1 = m.faults_per_query(1.0).unwrap();
        assert!(f1.iter().all(|&x| x == 0));
        let mut prev = 0.0;
        for r in [0.8, 0.5, 0.25, 0.1] {
            let f = m.faults_per_query(r).unwrap();
            let mean = f.iter().sum::<u64>() as f64 / f.len() as f64;
            assert!(mean >= prev);
            prev = mean;
        }
    }

    #[test]
    fn pinned_pages_never_fault() {
        let q: Vec<Vec<u64>> = vec![(0..100).collect(), (0..100).rev().collect(), (50..100).collect()];
        let m = FaultModel::new(&q, 1, 100, 90..100);
        assert!(m.faults_per_query(0.05).is_none());
        for p in m.misses(0.3, 10).unwrap().concat() {
            assert!(p < 90);
        }
    }

    #[test]
    fn percentile_matches_numpy_linear() {
        let v = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentile(&v, 50.0), 2.5);
        assert!((percentile(&v, 99.0) - 3.97).abs() < 1e-12);
    }
}

#[cfg(test)]
mod edge_tests {
    use super::*;

    #[test]
    fn sparse_page_ids_use_the_hash_map() {
        let big = 1u64 << 40;
        let sd = stack_distances(&[big, 3, big, 3, 3]);
        assert_eq!(sd, vec![COLD, COLD, 2, 2, 1]);
    }

    #[test]
    fn percentile_of_nothing_is_nan() {
        assert!(percentile(&[], 50.0).is_nan());
    }
}

#[cfg(test)]
mod misses_tests {
    use super::FaultModel;

    #[test]
    fn misses_keeps_only_the_first_n_measured_queries() {
        // no warm-up and a one-page cache (0.2 of 5 pages): every access of both queries misses
        let q = vec![vec![1u64, 2], vec![3u64, 4]];
        let m = FaultModel::new(&q, 0, 5, 0..0);
        let all = m.misses(0.2, 2).unwrap();
        assert_eq!(all, vec![vec![1, 2], vec![3, 4]]);
        // asking for one query drops the second query's faults
        assert_eq!(m.misses(0.2, 1).unwrap(), vec![vec![1, 2]]);
    }
}
