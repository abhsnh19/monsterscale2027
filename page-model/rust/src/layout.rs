//! Byte and page positions of link lists and vectors. Mirrors `hnsw_cliff/layout.py`,
//! whose docstring describes the three layouts.

use std::sync::Arc;

use crate::formula::{level0_links_bytes, LABEL};
use crate::hnsw::{KIND_HEAP, KIND_LINKS, KIND_VECTOR};

pub const PAGE: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Colocated,
    Split,
    Pgvector,
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub kind: Kind,
    pub n: u64,
    pub d: u64,
    pub m: u64,
    pub page: u64,
    /// Tuple placement, for Kind::Pgvector only.
    pub pg: Option<Arc<PgPlace>>,
}

impl Layout {
    pub fn colocated(n: u64, d: u64, m: u64) -> Self {
        Self { kind: Kind::Colocated, n, d, m, page: PAGE, pg: None }
    }

    pub fn split(n: u64, d: u64, m: u64) -> Self {
        Self { kind: Kind::Split, n, d, m, page: PAGE, pg: None }
    }

    pub fn pgvector(d: u64, m: u64, levels: &[i32]) -> Self {
        let pg = PgPlace::new(d, m, levels);
        Self { kind: Kind::Pgvector, n: levels.len() as u64, d, m, page: PG_PAGE, pg: Some(Arc::new(pg)) }
    }

    pub fn name(&self) -> &'static str {
        match self.kind {
            Kind::Colocated => "colocated",
            Kind::Split => "split",
            Kind::Pgvector => "pgvector",
        }
    }

    pub fn links_bytes(&self) -> u64 {
        level0_links_bytes(self.m)
    }

    pub fn vec_bytes(&self) -> u64 {
        4 * self.d
    }

    pub fn record_bytes(&self) -> u64 {
        self.links_bytes() + self.vec_bytes() + LABEL
    }

    pub fn graph_base(&self) -> u64 {
        (self.n * self.vec_bytes()).div_ceil(self.page) * self.page
    }

    pub fn link_offset(&self, node: u64) -> u64 {
        match self.kind {
            Kind::Colocated => node * self.record_bytes(),
            Kind::Split => self.graph_base() + node * self.links_bytes(),
            Kind::Pgvector => panic!("pgvector places tuples per node; use Layout::pg"),
        }
    }

    pub fn vector_offset(&self, node: u64) -> u64 {
        match self.kind {
            Kind::Colocated => node * self.record_bytes() + self.links_bytes(),
            Kind::Split => node * self.vec_bytes(),
            Kind::Pgvector => panic!("pgvector places tuples per node; use Layout::pg"),
        }
    }

    pub fn total_bytes(&self) -> u64 {
        match self.kind {
            Kind::Colocated => self.n * self.record_bytes(),
            Kind::Split => self.graph_base() + self.n * self.links_bytes(),
            Kind::Pgvector => self.pg.as_ref().unwrap().total_pages() * PG_PAGE,
        }
    }

    pub fn total_pages(&self) -> u64 {
        self.total_bytes().div_ceil(self.page)
    }

    /// Pages holding only link lists (empty for colocated).
    pub fn graph_pages(&self) -> std::ops::Range<u64> {
        match self.kind {
            Kind::Colocated | Kind::Pgvector => 0..0,
            Kind::Split => self.graph_base() / self.page..self.total_pages(),
        }
    }

    /// Page ids touched by a trace, in access order. For colocated and split,
    /// upper-layer reads are resident and skipped, and heap fetches do not
    /// exist. For pgvector: the metapage, then one page per tuple read.
    pub fn pages_for_trace(&self, trace: &[(u8, u32)], out: &mut Vec<u64>) {
        out.clear();
        if let Some(pg) = &self.pg {
            out.push(pg.index_base());
            for &(kind, node) in trace {
                let i = node as usize;
                out.push(match kind {
                    KIND_VECTOR => pg.index_base() + pg.elem[i].block,
                    KIND_HEAP => pg.heap_base() + pg.heap[i].block,
                    _ => pg.index_base() + pg.nbr[i].block,
                });
            }
            return;
        }
        for &(kind, node) in trace {
            if kind != KIND_LINKS && kind != KIND_VECTOR {
                continue;
            }
            let (off, len) = if kind == KIND_LINKS {
                (self.link_offset(node as u64), self.links_bytes())
            } else {
                (self.vector_offset(node as u64), self.vec_bytes())
            };
            let first = off / self.page;
            let last = (off + len - 1) / self.page;
            out.extend(first..=last);
        }
    }
}

// ---------------------------------------------------------------- pgvector
// Same constants and rules as hnsw_cliff/layout.py; see the sources named there.
pub const PG_PAGE: u64 = 8192;
pub const PG_PAGE_HEADER: u64 = 24;
pub const PG_ITEMID: u64 = 4;
pub const PG_HNSW_SPECIAL: u64 = 8;
pub const PG_HEAP_HEADER: u64 = 24;
pub const PG_MAX_HEAP_TUPLES: u64 = 291;
pub const TOAST_TUPLE_THRESHOLD: u64 = 2032;
pub const TOAST_MAX_CHUNK_SIZE: u64 = 1996;
pub const TOAST_POINTER: u64 = 18;
pub const HNSW_ELEMENT_HEADER: u64 = 72;
pub const HNSW_NEIGHBOR_HEADER: u64 = 4;
pub const ITEMPOINTER: u64 = 6;

pub fn maxalign(x: u64) -> u64 {
    (x + 7) & !7
}

pub fn pg_vector_varlena(d: u64) -> u64 {
    8 + 4 * d
}

pub fn pg_element_tuple_bytes(d: u64) -> u64 {
    maxalign(HNSW_ELEMENT_HEADER + pg_vector_varlena(d))
}

pub fn pg_neighbor_tuple_bytes(level: u64, m: u64) -> u64 {
    maxalign(HNSW_NEIGHBOR_HEADER + (level + 2) * m * ITEMPOINTER)
}

/// Heap tuple bytes (aligned) and TOAST chunk lengths for one row of vec (id int, emb vector(d)).
pub fn pg_heap_row(d: u64) -> (u64, Vec<u64>) {
    let raw = PG_HEAP_HEADER + 4 + pg_vector_varlena(d);
    if raw <= TOAST_TUPLE_THRESHOLD {
        return (maxalign(raw), Vec::new());
    }
    let (mut left, mut chunks) = (pg_vector_varlena(d), Vec::new());
    while left > 0 {
        let c = left.min(TOAST_MAX_CHUNK_SIZE);
        chunks.push(c);
        left -= c;
    }
    (maxalign(PG_HEAP_HEADER + 4 + TOAST_POINTER), chunks)
}

pub fn pg_toast_tuple_bytes(chunk: u64) -> u64 {
    let hdr = if chunk + 1 > 127 { 4 } else { 1 };
    maxalign(PG_HEAP_HEADER + 4 + 4 + hdr + chunk)
}

/// Where one tuple sits: block within its relation, byte offset in the page, 1-based item number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Place {
    pub block: u64,
    pub offset: u64,
    pub item: u64,
}

struct PageFill {
    special: u64,
    block: u64,
    items: u64,
    lower: u64,
    upper: u64,
}

impl PageFill {
    fn new(special: u64, first_block: u64) -> Self {
        Self { special, block: first_block, items: 0, lower: PG_PAGE_HEADER, upper: PG_PAGE - special }
    }
    fn free(&self) -> u64 {
        (self.upper - self.lower).saturating_sub(PG_ITEMID)
    }
    fn new_page(&mut self) {
        self.block += 1;
        self.items = 0;
        self.lower = PG_PAGE_HEADER;
        self.upper = PG_PAGE - self.special;
    }
    fn add(&mut self, size: u64) -> Place {
        self.lower += PG_ITEMID;
        self.upper -= size;
        self.items += 1;
        Place { block: self.block, offset: self.upper, item: self.items }
    }
}

fn pack_heap(sizes: impl Iterator<Item = u64>) -> (Vec<Place>, u64) {
    let mut pf = PageFill::new(0, 0);
    let mut out = Vec::new();
    for s in sizes {
        if pf.free() < s || pf.items >= PG_MAX_HEAP_TUPLES {
            pf.new_page();
        }
        out.push(pf.add(s));
    }
    let pages = if out.is_empty() { 0 } else { pf.block + 1 };
    (out, pages)
}

/// Page model of a pgvector HNSW index plus its table; see PgvectorLayout in layout.py.
/// Global page ids run TOAST, heap, index; index block 0 is the metapage and
/// nodes are written newest first.
#[derive(Debug)]
pub struct PgPlace {
    pub levels: Vec<i32>,
    pub elem: Vec<Place>,
    pub nbr: Vec<Place>,
    pub heap: Vec<Place>,
    pub toast: Vec<Place>,
    pub toast_chunks: Vec<u64>,
    pub heap_tuple_bytes: u64,
    pub index_pages: u64,
    pub heap_pages: u64,
    pub toast_pages: u64,
}

impl PgPlace {
    pub fn new(d: u64, m: u64, levels: &[i32]) -> Self {
        let n = levels.len();
        let e_size = pg_element_tuple_bytes(d);
        let max_size = PG_PAGE - PG_PAGE_HEADER - PG_HNSW_SPECIAL - PG_ITEMID;
        let mut elem = vec![Place::default(); n];
        let mut nbr = vec![Place::default(); n];
        let mut pf = PageFill::new(PG_HNSW_SPECIAL, 1);
        for node in (0..n).rev() {
            let n_size = pg_neighbor_tuple_bytes(levels[node] as u64, m);
            let combined = e_size + n_size + PG_ITEMID;
            if (pf.free() < e_size || (combined <= max_size && pf.free() < combined)) && pf.items > 0 {
                pf.new_page();
            }
            elem[node] = pf.add(e_size);
            if pf.free() < n_size {
                pf.new_page();
            }
            nbr[node] = pf.add(n_size);
        }
        let index_pages = if n > 0 { pf.block + 1 } else { 1 };
        let (heap_tuple_bytes, toast_chunks) = pg_heap_row(d);
        let (heap, heap_pages) = pack_heap(std::iter::repeat_n(heap_tuple_bytes, n));
        let tsizes: Vec<u64> = toast_chunks.iter().map(|&c| pg_toast_tuple_bytes(c)).collect();
        let (toast, toast_pages) = pack_heap((0..n).flat_map(|_| tsizes.iter().copied()));
        Self { levels: levels.to_vec(), elem, nbr, heap, toast, toast_chunks, heap_tuple_bytes, index_pages, heap_pages, toast_pages }
    }

    pub fn heap_base(&self) -> u64 {
        self.toast_pages
    }

    pub fn index_base(&self) -> u64 {
        self.toast_pages + self.heap_pages
    }

    pub fn total_pages(&self) -> u64 {
        self.toast_pages + self.heap_pages + self.index_pages
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hnsw::KIND_UPPER;

    #[test]
    fn colocated_matches_hnswlib_record() {
        let l = Layout::colocated(10, 768, 16);
        assert_eq!(l.record_bytes(), 3212);
        assert_eq!(l.link_offset(1), 3212);
        assert_eq!(l.vector_offset(1), 3212 + 132);
        let mut p = Vec::new();
        l.pages_for_trace(&[(KIND_LINKS, 1), (KIND_VECTOR, 1)], &mut p);
        assert_eq!(p, vec![0, 0, 1]);
    }

    #[test]
    fn split_graph_is_page_aligned() {
        let l = Layout::split(10, 768, 16);
        assert_eq!(l.graph_base(), 32768);
        assert_eq!(l.graph_pages(), 8..9);
        let mut p = Vec::new();
        l.pages_for_trace(&[(KIND_LINKS, 9), (KIND_VECTOR, 0), (KIND_UPPER, 3)], &mut p);
        assert_eq!(p, vec![8, 0]);
    }

    #[test]
    fn pgvector_sizes_match_postgres_at_d256() {
        assert_eq!(pg_element_tuple_bytes(256), 1104);
        assert_eq!(pg_neighbor_tuple_bytes(0, 16), 200);
        let (heap, chunks) = pg_heap_row(256);
        assert_eq!((heap, chunks.len()), (1064, 0));
        let l = Layout::pgvector(256, 16, &[0; 60]);
        let pg = l.pg.as_ref().unwrap();
        // six element + neighbour pairs per 8 KiB index page, seven rows per heap page
        assert_eq!(pg.index_pages, 1 + 10);
        assert_eq!(pg.heap_pages, 9);
        assert_eq!(pg.elem[59].block, 1);
        assert_eq!(pg.nbr[59].block, 1);
        let mut p = Vec::new();
        l.pages_for_trace(&[(KIND_VECTOR, 59), (KIND_UPPER, 0), (KIND_HEAP, 0)], &mut p);
        let ib = pg.index_base();
        assert_eq!(p, vec![ib, ib + 1, ib + pg.nbr[0].block, pg.heap_base()]);
    }

    #[test]
    fn pgvector_toasts_wide_vectors() {
        let (heap, chunks) = pg_heap_row(1536);
        assert_eq!(heap, 48);
        assert_eq!(chunks, vec![1996, 1996, 1996, 164]);
    }
}

#[cfg(test)]
mod edge_tests {
    use super::*;

    #[test]
    fn pgvector_name_bytes_and_toast() {
        // d = 999: a 4004-byte vector, TOASTed as 1996 + 1996 + 12 bytes
        let l = Layout::pgvector(999, 4, &[0, 1, 0]);
        assert_eq!(l.name(), "pgvector");
        let pg = l.pg.as_ref().unwrap();
        assert_eq!(pg.toast_chunks, vec![1996, 1996, 12]);
        assert_eq!(l.total_bytes(), pg.total_pages() * PG_PAGE);
        assert_eq!(l.graph_pages(), 0..0);
        assert_eq!(pg_toast_tuple_bytes(12), maxalign(24 + 4 + 4 + 1 + 12));
        assert_eq!(pg_toast_tuple_bytes(1996), maxalign(24 + 4 + 4 + 4 + 1996));
    }

    #[test]
    fn neighbor_tuple_spills_to_the_next_index_page() {
        // An element tuple of ~7.7 KB leaves too little room for its neighbor tuple.
        let pg = PgPlace::new(1900, 40, &[0, 0]);
        assert_eq!(pg.nbr[1].block, pg.elem[1].block + 1);
    }

    #[test]
    #[should_panic(expected = "use Layout::pg")]
    fn pgvector_link_offset_panics() {
        Layout::pgvector(8, 4, &[0]).link_offset(0);
    }

    #[test]
    #[should_panic(expected = "use Layout::pg")]
    fn pgvector_vector_offset_panics() {
        Layout::pgvector(8, 4, &[0]).vector_offset(0);
    }
}
