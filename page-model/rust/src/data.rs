//! Exact top-k by brute force, for recall. Synthetic data is generated on the
//! Python side (`python -m hnsw_cliff data`) and read here as .fvecs.

use crate::hnsw::{cosine, l2, norm, METRIC_COSINE};

pub fn brute_force_topk(base: &[f32], n: usize, d: usize, queries: &[f32], k: usize, metric: u8) -> Vec<Vec<u32>> {
    let nq = queries.len() / d;
    let norms: Vec<f64> = if metric == METRIC_COSINE { base.chunks_exact(d).map(norm).collect() } else { Vec::new() };
    (0..nq)
        .map(|qi| {
            let q = &queries[qi * d..(qi + 1) * d];
            let qn = norm(q);
            let dist = |i: usize| {
                let b = &base[i * d..(i + 1) * d];
                if metric == METRIC_COSINE {
                    cosine(q, qn, b, norms[i])
                } else {
                    l2(q, b)
                }
            };
            let mut all: Vec<(f64, u32)> = (0..n).map(|i| (dist(i), i as u32)).collect();
            let k = k.min(n);
            all.select_nth_unstable_by(k.saturating_sub(1), |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut top: Vec<(f64, u32)> = all[..k].to_vec();
            top.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            top.into_iter().map(|(_, i)| i).collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_exact_neighbours() {
        let base: Vec<f32> = vec![0.0, 0.0, 1.0, 0.0, 5.0, 5.0, 0.1, 0.1];
        let q = vec![0.0f32, 0.0];
        assert_eq!(brute_force_topk(&base, 4, 2, &q, 2, 0), vec![vec![0, 3]]);
        let q = vec![1.0f32, 0.05];
        assert_eq!(brute_force_topk(&base, 4, 2, &q, 2, METRIC_COSINE), vec![vec![1, 2]]);
    }
}
