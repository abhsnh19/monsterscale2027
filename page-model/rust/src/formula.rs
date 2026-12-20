//! Bytes per vector in an hnswlib index. Mirrors `hnsw_cliff/formula.py`; the
//! constants and their hnswalg.h line numbers are documented there.

use crate::json::J;

pub const TABLEINT: u64 = 4;
pub const LINKLISTSIZE: u64 = 4;
pub const LABEL: u64 = 8;
pub const POINTER: u64 = 8;
pub const INT: u64 = 4;
pub const VISITED_SLOT: u64 = 2;
pub const HASH_ENTRY_ESTIMATE: u64 = 32; // estimate, not read from source
pub const MUTEX: [(&str, u64); 2] = [("linux-glibc", 40), ("macos-libc++", 64)];

pub fn vector_bytes(d: u64, encoding: &str) -> u64 {
    match encoding {
        "float32" => 4 * d,
        "int8" => d,
        "binary" => d.div_ceil(8),
        other => panic!("unknown encoding {other}"),
    }
}

pub fn level0_links_bytes(m: u64) -> u64 {
    2 * m * TABLEINT + LINKLISTSIZE
}

pub fn level0_record_bytes(d: u64, m: u64, encoding: &str) -> u64 {
    level0_links_bytes(m) + vector_bytes(d, encoding) + LABEL
}

pub fn faiss_bytes(d: u64, m: u64, encoding: &str) -> u64 {
    vector_bytes(d, encoding) + 2 * m * 4
}

pub fn upper_layer_bytes(m: u64) -> f64 {
    (m * TABLEINT + LINKLISTSIZE) as f64 / (m - 1) as f64
}

pub fn bookkeeping_bytes(mutex: u64, threads: u64) -> f64 {
    (mutex + POINTER + INT + HASH_ENTRY_ESTIMATE + VISITED_SLOT * threads) as f64
}

pub fn full_bytes(d: u64, m: u64, mutex: u64, threads: u64) -> f64 {
    level0_record_bytes(d, m, "float32") as f64 + upper_layer_bytes(m) + bookkeeping_bytes(mutex, threads)
}

pub fn capacity(ram: f64, per_vector: f64) -> i64 {
    (ram / per_vector).floor() as i64
}

pub fn quantization_rows(d: u64, m: u64) -> J {
    let variants = [
        ("float32", d, "float32"),
        ("int8 scalar", d, "int8"),
        ("Matryoshka 256d float32", 256, "float32"),
        ("binary", d, "binary"),
    ];
    let base_h = level0_record_bytes(d, m, "float32") as f64;
    let base_f = faiss_bytes(d, m, "float32") as f64;
    let graph = (2 * m * TABLEINT) as f64;
    J::Arr(
        variants
            .iter()
            .map(|(name, dim, enc)| {
                let h = level0_record_bytes(*dim, m, enc) as f64;
                let f = faiss_bytes(*dim, m, enc) as f64;
                let mut o = J::obj();
                o.set("variant", (*name).into())
                    .set("hnswlib_bytes", (h as i64).into())
                    .set("hnswlib_graph_share", (graph / h).into())
                    .set("hnswlib_ratio", (base_h / h).into())
                    .set("faiss_bytes", (f as i64).into())
                    .set("faiss_graph_share", (graph / f).into())
                    .set("faiss_ratio", (base_f / f).into());
                o
            })
            .collect(),
    )
}

pub fn summary(d: u64, m: u64, ram_gib: f64, threads: u64) -> J {
    let ram = ram_gib * (1u64 << 30) as f64;
    let rec = level0_record_bytes(d, m, "float32");
    let mut o = J::obj();
    o.set("d", d.into())
        .set("M", m.into())
        .set("ram_gib", ram_gib.into())
        .set("level0_record_bytes", rec.into())
        .set("vector_share", (vector_bytes(d, "float32") as f64 / rec as f64).into())
        .set("graph_share", ((2 * m * TABLEINT) as f64 / rec as f64).into())
        .set("upper_layer_bytes", upper_layer_bytes(m).into())
        .set("capacity_level0_only", capacity(ram, rec as f64).into())
        .set("quantization", quantization_rows(d, m));
    for (plat, mutex) in MUTEX {
        let full = full_bytes(d, m, mutex, threads);
        o.set(&format!("full_bytes_{plat}"), full.into());
        o.set(&format!("capacity_full_{plat}"), capacity(ram, full).into());
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deck_numbers() {
        assert_eq!(level0_record_bytes(768, 16, "float32"), 3212);
        assert_eq!(faiss_bytes(768, 16, "float32"), 3200);
        let ram = 128.0 * (1u64 << 30) as f64;
        assert_eq!(capacity(ram, 3212.0), 42_789_213);
        assert!((upper_layer_bytes(16) - 68.0 / 15.0).abs() < 1e-12);
        assert_eq!(level0_record_bytes(768, 16, "binary"), 236);
        assert_eq!(faiss_bytes(768, 16, "binary"), 224);
    }
}

#[cfg(test)]
mod edge_tests {
    use super::*;

    #[test]
    #[should_panic(expected = "unknown encoding float16")]
    fn unknown_encoding_panics() {
        vector_bytes(8, "float16");
    }
}
