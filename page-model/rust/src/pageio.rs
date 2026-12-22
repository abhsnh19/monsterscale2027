//! Write the index file in a layout and time page reads that skip the OS cache.
//! Mirrors `hnsw_cliff/pageio.py`.
//!
//! macOS   F_NOCACHE via fcntl, on both the write and the read descriptor
//! Linux   O_DIRECT with a page-aligned buffer; falls back to a cached read
//!         (and says so in `mode`) where the filesystem refuses O_DIRECT
//! Windows FILE_FLAG_NO_BUFFERING with a page-aligned buffer
//! other   plain reads, reported as "cached (no bypass)"

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use crate::hnsw::Hnsw;
use crate::json::J;
use crate::layout::{pg_vector_varlena, Kind, Layout, PgPlace, PG_PAGE, PG_PAGE_HEADER};
use crate::replay::{percentile, FaultModel};
use crate::rng::SplitMix64;

const HNSW_MAGIC: u32 = 0xA953_A953;
const INVALID_TID: [u8; 6] = [0xFF, 0xFF, 0xFF, 0xFF, 0, 0];

fn tid(out: &mut Vec<u8>, block: u64, item: u64) {
    out.extend_from_slice(&((block >> 16) as u16).to_le_bytes());
    out.extend_from_slice(&((block & 0xFFFF) as u16).to_le_bytes());
    out.extend_from_slice(&(item as u16).to_le_bytes());
}

fn pg_vector(out: &mut Vec<u8>, x: &[f32]) {
    out.extend_from_slice(&((pg_vector_varlena(x.len() as u64) as u32) << 2).to_le_bytes());
    out.extend_from_slice(&(x.len() as i16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    for v in x {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// The pgvector layout as a file, byte for byte what `pgvector_bytes` in pageio.py writes.
fn pgvector_bytes(h: &Hnsw, pg: &PgPlace) -> Vec<u8> {
    let mut buf = vec![0u8; (pg.total_pages() * PG_PAGE) as usize];
    let put = |buf: &mut Vec<u8>, page: u64, off: u64, data: &[u8]| {
        let at = (page * PG_PAGE + off) as usize;
        buf[at..at + data.len()].copy_from_slice(data);
    };
    let ib = pg.index_base();
    let mut meta = Vec::new();
    meta.extend_from_slice(&HNSW_MAGIC.to_le_bytes());
    meta.extend_from_slice(&1u32.to_le_bytes());
    meta.extend_from_slice(&(h.dim as u32).to_le_bytes());
    meta.extend_from_slice(&(h.m as u16).to_le_bytes());
    meta.extend_from_slice(&(h.efc as u16).to_le_bytes());
    let (eb, ei) = if h.entry >= 0 {
        let p = pg.elem[h.entry as usize];
        (p.block as u32, p.item as u16)
    } else {
        (u32::MAX, 0)
    };
    meta.extend_from_slice(&eb.to_le_bytes());
    meta.extend_from_slice(&ei.to_le_bytes());
    meta.extend_from_slice(&(h.max_level as i16).to_le_bytes());
    meta.extend_from_slice(&((pg.index_pages - 1) as u32).to_le_bytes());
    put(&mut buf, ib, PG_PAGE_HEADER, &meta);
    let mut t = Vec::new();
    for node in 0..h.n {
        let x = h.row(node as u32);
        let level = pg.levels[node];
        let (e, nb, hp) = (pg.elem[node], pg.nbr[node], pg.heap[node]);
        t.clear();
        t.extend_from_slice(&[1, level as u8, 0, 0]);
        tid(&mut t, hp.block, hp.item);
        for _ in 0..9 {
            t.extend_from_slice(&INVALID_TID);
        }
        tid(&mut t, nb.block, nb.item);
        t.extend_from_slice(&[0, 0]);
        pg_vector(&mut t, x);
        put(&mut buf, ib + e.block, e.offset, &t);
        t.clear();
        let slots: usize = (0..=level).map(|lc| if lc == 0 { 2 * h.m } else { h.m }).sum();
        t.extend_from_slice(&[2, 0]);
        t.extend_from_slice(&(slots as u16).to_le_bytes());
        for lc in (0..=level as usize).rev() {
            let lm = if lc == 0 { 2 * h.m } else { h.m };
            let links = &h.links[node][lc];
            for i in 0..lm {
                match links.get(i) {
                    Some(&nn) => {
                        let p = pg.elem[nn as usize];
                        tid(&mut t, p.block, p.item);
                    }
                    None => t.extend_from_slice(&INVALID_TID),
                }
            }
        }
        put(&mut buf, ib + nb.block, nb.offset, &t);
        t.clear();
        t.extend_from_slice(&(node as i32).to_le_bytes());
        if pg.toast_chunks.is_empty() {
            pg_vector(&mut t, x);
        }
        put(&mut buf, pg.heap_base() + hp.block, hp.offset + 24, &t);
    }
    if !pg.toast_chunks.is_empty() {
        let mut k = 0;
        let mut payload = Vec::new();
        for node in 0..h.n {
            payload.clear();
            pg_vector(&mut payload, h.row(node as u32));
            let mut pos = 0usize;
            for (seq, &c) in pg.toast_chunks.iter().enumerate() {
                let p = pg.toast[k];
                let c = c as usize;
                t.clear();
                t.extend_from_slice(&(node as u32).to_le_bytes());
                t.extend_from_slice(&(seq as i32).to_le_bytes());
                if c + 1 > 127 {
                    t.extend_from_slice(&(((c + 4) as u32) << 2).to_le_bytes());
                } else {
                    t.push((((c + 1) << 1) | 1) as u8);
                }
                t.extend_from_slice(&payload[pos..pos + c]);
                put(&mut buf, p.block, p.offset + 24, &t);
                pos += c;
                k += 1;
            }
        }
    }
    buf
}

pub fn index_bytes(h: &Hnsw, lay: &Layout) -> Vec<u8> {
    assert_eq!((h.n as u64, h.dim as u64, h.m as u64), (lay.n, lay.d, lay.m), "layout does not match graph");
    if let Some(pg) = &lay.pg {
        return pgvector_bytes(h, pg);
    }
    let mut buf = vec![0u8; (lay.total_pages() * lay.page) as usize];
    let vb = lay.vec_bytes() as usize;
    for i in 0..h.n {
        let lo = lay.link_offset(i as u64) as usize;
        let ln = &h.links[i][0];
        buf[lo..lo + 4].copy_from_slice(&(ln.len() as u32).to_le_bytes());
        for (j, &x) in ln.iter().enumerate() {
            buf[lo + 4 + 4 * j..lo + 8 + 4 * j].copy_from_slice(&x.to_le_bytes());
        }
        let vo = lay.vector_offset(i as u64) as usize;
        for (j, &v) in h.row(i as u32).iter().enumerate() {
            buf[vo + 4 * j..vo + 4 * j + 4].copy_from_slice(&v.to_le_bytes());
        }
        if lay.kind == Kind::Colocated {
            let lab = vo + vb;
            buf[lab..lab + 8].copy_from_slice(&(i as u64).to_le_bytes());
        }
    }
    buf
}

#[cfg(target_os = "macos")]
fn set_nocache(f: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    use std::os::raw::c_int;
    extern "C" {
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    }
    const F_NOCACHE: c_int = 48;
    let r = unsafe { fcntl(f.as_raw_fd(), F_NOCACHE, 1 as c_int) };
    fcntl_result(r)
}

/// fcntl returns -1 and sets errno on failure.
#[cfg(target_os = "macos")]
fn fcntl_result(r: std::os::raw::c_int) -> io::Result<()> {
    if r == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

pub fn write_index(h: &Hnsw, lay: &Layout, path: &Path) -> io::Result<u64> {
    let buf = index_bytes(h, lay);
    let mut f = File::create(path)?;
    #[cfg(target_os = "macos")]
    set_nocache(&f)?;
    f.write_all(&buf)?;
    f.sync_all()?;
    Ok(buf.len() as u64)
}

#[cfg(target_os = "macos")]
fn open_uncached(p: &Path) -> io::Result<(File, &'static str)> {
    let f = File::open(p)?;
    set_nocache(&f)?;
    Ok((f, "F_NOCACHE"))
}

#[cfg(target_os = "linux")]
fn open_uncached(p: &Path) -> io::Result<(File, &'static str)> {
    // O_DIRECT differs by architecture; these are the asm-generic and x86 values.
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_DIRECT: i32 = 0o200000;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
    const O_DIRECT: i32 = 0o40000;
    open_direct_or_cached(p, O_DIRECT)
}

/// Opens with `flags` (O_DIRECT); a filesystem that refuses them gets a plain open.
#[cfg(target_os = "linux")]
fn open_direct_or_cached(p: &Path, flags: i32) -> io::Result<(File, &'static str)> {
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;
    match OpenOptions::new().read(true).custom_flags(flags).open(p) {
        Ok(f) => Ok((f, "O_DIRECT")),
        Err(_) => Ok((File::open(p)?, "cached (O_DIRECT refused)")),
    }
}

#[cfg(windows)]
fn open_uncached(p: &Path) -> io::Result<(File, &'static str)> {
    use std::fs::OpenOptions;
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    let f = OpenOptions::new().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(p)?;
    Ok((f, "FILE_FLAG_NO_BUFFERING"))
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn open_uncached(p: &Path) -> io::Result<(File, &'static str)> {
    Ok((File::open(p)?, "cached (no bypass)"))
}

#[cfg(unix)]
fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    f.read_exact_at(buf, off)
}

#[cfg(windows)]
fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        let n = f.seek_read(&mut buf[done..], off + done as u64)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
        }
        done += n;
    }
    Ok(())
}

pub struct UncachedReader {
    file: File,
    page: usize,
    raw: Vec<u8>,
    start: usize,
    pub mode: &'static str,
}

impl UncachedReader {
    pub fn open(path: &Path, page: usize) -> io::Result<Self> {
        let (file, mode) = open_uncached(path)?;
        let raw = vec![0u8; 2 * page];
        let start = raw.as_ptr().align_offset(page);
        Ok(Self { file, page, raw, start, mode })
    }

    pub fn read_page(&mut self, pid: u64) -> io::Result<&[u8]> {
        let (s, p) = (self.start, self.page);
        read_at(&self.file, &mut self.raw[s..s + p], pid * p as u64)?;
        Ok(&self.raw[s..s + p])
    }

    /// Wall-clock microseconds to read these pages one after another.
    pub fn time_pages(&mut self, pids: &[u64]) -> io::Result<f64> {
        let t = Instant::now();
        for &p in pids {
            self.read_page(p)?;
        }
        Ok(t.elapsed().as_secs_f64() * 1e6)
    }
}

pub fn calibrate(rd: &mut UncachedReader, total_pages: u64, n_reads: usize, seed: u64) -> io::Result<J> {
    let mut r = SplitMix64::new(seed);
    let pids: Vec<u64> = (0..n_reads).map(|_| r.next_u64() % total_pages).collect();
    let mut rand = Vec::with_capacity(n_reads);
    for &p in &pids {
        rand.push(rd.time_pages(&[p])?);
    }
    let mut same = Vec::new();
    for _ in 0..n_reads.min(500) {
        same.push(rd.time_pages(&[pids[0]])?);
    }
    let mut o = J::obj();
    o.set("mode", rd.mode.into())
        .set("random_us_p50", percentile(&rand, 50.0).into())
        .set("random_us_p99", percentile(&rand, 99.0).into())
        .set("same_page_us_p50", percentile(&same, 50.0).into())
        .set("n_reads", n_reads.into());
    Ok(o)
}

pub fn io_curve(rd: &mut UncachedReader, model: &FaultModel, ratios: &[f64], n_queries: usize) -> io::Result<J> {
    let mut rows = Vec::new();
    for &r in ratios {
        let mut row = J::obj();
        row.set("cache_ratio", r.into());
        match model.misses(r, n_queries) {
            None => {
                row.set("feasible", false.into());
            }
            Some(per_query) => {
                let mut us = Vec::with_capacity(per_query.len());
                for p in &per_query {
                    us.push(rd.time_pages(p)?);
                }
                let faults: f64 = per_query.iter().map(|p| p.len() as f64).sum::<f64>() / per_query.len().max(1) as f64;
                row.set("index_over_cache", (1.0 / r).into())
                    .set("feasible", true.into())
                    .set("queries", us.len().into())
                    .set("faults_mean", faults.into())
                    .set("io_us_mean", (us.iter().sum::<f64>() / us.len().max(1) as f64).into())
                    .set("io_us_p50", percentile(&us, 50.0).into())
                    .set("io_us_p99", percentile(&us, 99.0).into());
            }
        }
        rows.push(row);
    }
    Ok(J::Arr(rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hnsw::tests::build;

    #[test]
    fn index_file_decodes_and_reads_back() {
        let (h, _) = build(300, 16);
        let dir = std::env::temp_dir().join(format!("hnsw-cliff-io-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for lay in [Layout::colocated(300, 16, 8), Layout::split(300, 16, 8)] {
            let raw = index_bytes(&h, &lay);
            let node = 123u64;
            let vo = lay.vector_offset(node) as usize;
            let v0 = f32::from_le_bytes(raw[vo..vo + 4].try_into().unwrap());
            assert_eq!(v0, h.row(node as u32)[0]);
            let lo = lay.link_offset(node) as usize;
            let cnt = u32::from_le_bytes(raw[lo..lo + 4].try_into().unwrap()) as usize;
            assert_eq!(cnt, h.links[node as usize][0].len());
            let path = dir.join(format!("{}.bin", lay.name()));
            assert_eq!(write_index(&h, &lay, &path).unwrap(), lay.total_pages() * lay.page);
            let mut rd = UncachedReader::open(&path, lay.page as usize).unwrap();
            let pg = vo as u64 / lay.page;
            let got = rd.read_page(pg).unwrap().to_vec();
            assert_eq!(got, raw[(pg * lay.page) as usize..((pg + 1) * lay.page) as usize]);
        }
    }
}

#[cfg(test)]
mod edge_tests {
    use super::*;
    use crate::hnsw::tests::build;
    use crate::hnsw::METRIC_L2;

    #[test]
    fn pgvector_index_of_an_empty_graph_has_no_entry() {
        let h = Hnsw::with_metric(4, 4, 8, 1, METRIC_L2);
        let lay = Layout::pgvector(4, 4, &[]);
        let b = index_bytes(&h, &lay);
        assert_eq!(b.len() as u64, PG_PAGE);
    }

    #[test]
    fn pgvector_index_writes_toast_chunks() {
        // d = 999: each row's 4004-byte vector goes to TOAST as 1996 + 1996 + 12
        let (h, _) = build(6, 999);
        let lay = Layout::pgvector(999, h.m as u64, &h.levels);
        let pg = lay.pg.as_ref().unwrap();
        assert_eq!(pg.toast_chunks, vec![1996, 1996, 12]);
        let b = index_bytes(&h, &lay);
        // the last chunk of node 0: 4-byte id, 4-byte seq, 1-byte short header, 12 bytes
        let p = pg.toast[2];
        let at = (p.block * PG_PAGE + p.offset + 24) as usize;
        assert_eq!(&b[at..at + 8], &[0, 0, 0, 0, 2, 0, 0, 0]);
        assert_eq!(b[at + 8], ((13 << 1) | 1) as u8);
        // the first chunk uses the 4-byte varlena header
        let p = pg.toast[0];
        let at = (p.block * PG_PAGE + p.offset + 24 + 8) as usize;
        assert_eq!(u32::from_le_bytes(b[at..at + 4].try_into().unwrap()), 2000 << 2);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod fcntl_tests {
    #[test]
    fn a_failed_fcntl_is_an_error() {
        assert!(super::fcntl_result(-1).is_err());
        assert!(super::fcntl_result(0).is_ok());
    }
}

#[cfg(all(test, target_os = "linux"))]
mod linux_tests {
    #[test]
    fn a_refused_open_falls_back_to_a_cached_read() {
        // O_DIRECTORY on a regular file fails with ENOTDIR, as O_DIRECT fails on
        // filesystems that refuse it; tmpfs accepts O_DIRECT since Linux 6.6.
        #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
        const O_DIRECTORY: i32 = 0o40000;
        #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
        const O_DIRECTORY: i32 = 0o200000;
        let p = std::env::temp_dir().join(format!("hnsw-cliff-refused-{}", std::process::id()));
        std::fs::write(&p, [0u8; 4096]).unwrap();
        let (_, refused) = super::open_direct_or_cached(&p, O_DIRECTORY).unwrap();
        let (_, plain) = super::open_direct_or_cached(&p, 0).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!((refused, plain), ("cached (O_DIRECT refused)", "O_DIRECT"));
    }
}
