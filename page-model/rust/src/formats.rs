//! File formats shared with `hnsw_cliff/formats.py`. Little-endian throughout.
//! See that module's docstring for the byte layouts.

use std::fs;
use std::io::{self, Write};
use std::path::Path;

pub const GRAPH_MAGIC: &[u8; 8] = b"HNSWCLF1";
pub const PAGES_MAGIC: &[u8; 8] = b"HNSWPGS1";
pub const GRAPH_VERSION: u32 = 1;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos + n > self.b.len() {
            return Err(bad(format!("truncated at byte {}", self.pos)));
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

// ------------------------------------------------------------------ fvecs
/// Returns (row-major vectors, n, d).
pub fn read_fvecs(path: &Path) -> io::Result<(Vec<f32>, usize, usize)> {
    let b = fs::read(path)?;
    // Under 4 bytes holds no whole word; np.fromfile in formats.py reads it as empty too.
    if b.len() < 4 {
        return Ok((Vec::new(), 0, 0));
    }
    let d = i32::from_le_bytes(b[0..4].try_into().unwrap());
    if d <= 0 {
        return Err(bad(format!("{}: dimension {d}", path.display())));
    }
    let d = d as usize;
    let rec = 4 * (d + 1);
    if b.len() % rec != 0 {
        return Err(bad(format!("{}: size {} is not a multiple of {rec}", path.display(), b.len())));
    }
    let n = b.len() / rec;
    let mut out = Vec::with_capacity(n * d);
    for i in 0..n {
        let r = &b[i * rec..(i + 1) * rec];
        if i32::from_le_bytes(r[0..4].try_into().unwrap()) as usize != d {
            return Err(bad(format!("{}: mixed dimensions at row {i}", path.display())));
        }
        for j in 0..d {
            out.push(f32::from_le_bytes(r[4 + 4 * j..8 + 4 * j].try_into().unwrap()));
        }
    }
    Ok((out, n, d))
}

pub fn write_fvecs(path: &Path, x: &[f32], d: usize) -> io::Result<()> {
    let n = x.len() / d;
    let mut b = Vec::with_capacity(n * 4 * (d + 1));
    for i in 0..n {
        b.extend_from_slice(&(d as i32).to_le_bytes());
        for v in &x[i * d..(i + 1) * d] {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    fs::write(path, b)
}

// ------------------------------------------------------------------ graph
#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    pub m: u32,
    pub efc: u32,
    pub d: u32,
    pub n: u64,
    pub entry: i64,
    pub max_level: i32,
    pub levels: Vec<i32>,
    /// Per layer: (offsets[n+1], ids). Node i's list is ids[offsets[i]..offsets[i+1]].
    pub layers: Vec<(Vec<u64>, Vec<u32>)>,
    /// 0 = l2, 1 = cosine (crate::hnsw::METRIC_*).
    pub metric: u8,
}

pub fn write_graph(path: &Path, g: &Graph) -> io::Result<()> {
    let mut b = Vec::new();
    b.extend_from_slice(GRAPH_MAGIC);
    for v in [GRAPH_VERSION, g.m, g.efc, g.d] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&g.n.to_le_bytes());
    b.extend_from_slice(&g.entry.to_le_bytes());
    b.extend_from_slice(&g.max_level.to_le_bytes());
    b.extend_from_slice(&(g.metric as u32).to_le_bytes());
    for l in &g.levels {
        b.extend_from_slice(&l.to_le_bytes());
    }
    for (off, ids) in &g.layers {
        for o in off {
            b.extend_from_slice(&o.to_le_bytes());
        }
        for i in ids {
            b.extend_from_slice(&i.to_le_bytes());
        }
    }
    fs::write(path, b)
}

pub fn read_graph(path: &Path) -> io::Result<Graph> {
    let b = fs::read(path)?;
    let mut c = Cursor { b: &b, pos: 0 };
    if c.take(8)? != GRAPH_MAGIC {
        return Err(bad(format!("{}: not an .hnswg file", path.display())));
    }
    let ver = c.u32()?;
    if ver != GRAPH_VERSION {
        return Err(bad(format!("{}: version {ver}", path.display())));
    }
    let (m, efc, d) = (c.u32()?, c.u32()?, c.u32()?);
    let n = c.u64()?;
    let entry = c.i64()?;
    let max_level = c.i32()?;
    let metric = c.u32()?;
    if metric > 1 {
        return Err(bad(format!("{}: unknown metric {metric}", path.display())));
    }
    let levels = (0..n).map(|_| c.i32()).collect::<io::Result<Vec<_>>>()?;
    let mut layers = Vec::new();
    if max_level >= 0 {
        for _ in 0..=max_level {
            let off = (0..=n).map(|_| c.u64()).collect::<io::Result<Vec<_>>>()?;
            let total = *off.last().unwrap();
            let ids = (0..total).map(|_| c.u32()).collect::<io::Result<Vec<_>>>()?;
            layers.push((off, ids));
        }
    }
    if c.pos != b.len() {
        return Err(bad(format!("{}: {} trailing bytes", path.display(), b.len() - c.pos)));
    }
    Ok(Graph { m, efc, d, n, entry, max_level, levels, layers, metric: metric as u8 })
}

// ------------------------------------------------------------------ npy (read)
/// A 2-D little-endian float32 C-order .npy array (format versions 1 to 3),
/// as the pgvector harness writes corpus.npy and probes_*.npy.
/// Returns (flat data, rows, columns).
pub fn read_npy_f32(path: &Path) -> io::Result<(Vec<f32>, usize, usize)> {
    let b = fs::read(path)?;
    let what = |m: &str| bad(format!("{}: {m}", path.display()));
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(what("not a .npy file"));
    }
    let (hlen, start) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        2 | 3 if b.len() >= 12 => (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12),
        v => return Err(what(&format!("npy format version {v}"))),
    };
    if b.len() < start + hlen {
        return Err(what("truncated header"));
    }
    let header: String = b[start..start + hlen].iter().map(|&c| c as char).filter(|c| !c.is_whitespace()).collect();
    if !header.contains("'descr':'<f4'") {
        return Err(what(&format!("need dtype <f4, header is {header}")));
    }
    if !header.contains("'fortran_order':False") {
        return Err(what("need C order"));
    }
    let shape = header
        .split("'shape':(")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .ok_or_else(|| what("no shape"))?;
    let dims: Vec<usize> = shape
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| what(&format!("bad shape {shape}"))))
        .collect::<io::Result<_>>()?;
    if dims.len() != 2 {
        return Err(what(&format!("need a 2-D array, shape is ({shape})")));
    }
    let (n, d) = (dims[0], dims[1]);
    let body = &b[start + hlen..];
    if body.len() != n * d * 4 {
        return Err(what(&format!("{} data bytes for shape ({n}, {d})", body.len())));
    }
    let data = body.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok((data, n, d))
}

// ------------------------------------------------------------------ pages
pub fn write_pages(path: &Path, streams: &[Vec<u64>]) -> io::Result<()> {
    let mut f = io::BufWriter::new(fs::File::create(path)?);
    f.write_all(PAGES_MAGIC)?;
    f.write_all(&(streams.len() as u64).to_le_bytes())?;
    for s in streams {
        f.write_all(&(s.len() as u64).to_le_bytes())?;
        for p in s {
            f.write_all(&p.to_le_bytes())?;
        }
    }
    f.flush()
}

pub fn read_pages(path: &Path) -> io::Result<Vec<Vec<u64>>> {
    let b = fs::read(path)?;
    let mut c = Cursor { b: &b, pos: 0 };
    if c.take(8)? != PAGES_MAGIC {
        return Err(bad(format!("{}: not a .pages file", path.display())));
    }
    let nq = c.u64()?;
    let mut out = Vec::with_capacity(nq as usize);
    for _ in 0..nq {
        let m = c.u64()?;
        out.push((0..m).map(|_| c.u64()).collect::<io::Result<Vec<_>>>()?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("hnsw-cliff-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn fvecs_roundtrip() {
        let p = tmp("x.fvecs");
        let x: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        write_fvecs(&p, &x, 4).unwrap();
        let (y, n, d) = read_fvecs(&p).unwrap();
        assert_eq!((n, d), (3, 4));
        assert_eq!(x, y);
    }

    #[test]
    fn graph_roundtrip() {
        let p = tmp("g.hnswg");
        let g = Graph {
            m: 4, efc: 16, d: 8, n: 3, entry: 1, max_level: 1,
            levels: vec![0, 1, 0],
            layers: vec![(vec![0, 2, 4, 5], vec![1, 2, 0, 2, 1]), (vec![0, 0, 0, 0], vec![])],
            metric: 1,
        };
        write_graph(&p, &g).unwrap();
        assert_eq!(read_graph(&p).unwrap(), g);
    }

    #[test]
    fn npy_reads_v1_header() {
        let p = tmp("x.npy");
        let mut h = String::from("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }");
        while (10 + h.len() + 1) % 64 != 0 {
            h.push(' ');
        }
        h.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend_from_slice(&(h.len() as u16).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        for i in 0..6 {
            b.extend_from_slice(&(i as f32 * 1.5).to_le_bytes());
        }
        fs::write(&p, b).unwrap();
        let (x, n, d) = read_npy_f32(&p).unwrap();
        assert_eq!((n, d), (2, 3));
        assert_eq!(x, vec![0.0, 1.5, 3.0, 4.5, 6.0, 7.5]);
    }

    #[test]
    fn pages_roundtrip() {
        let p = tmp("p.pages");
        let s = vec![vec![1, 2, 3], vec![], vec![9]];
        write_pages(&p, &s).unwrap();
        assert_eq!(read_pages(&p).unwrap(), s);
    }
}

#[cfg(test)]
mod edge_tests {
    use super::*;

    fn tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("hnsw-cliff-fmt-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        fs::write(&p, bytes).unwrap();
        p
    }

    fn err<T: std::fmt::Debug>(r: io::Result<T>) -> String {
        r.unwrap_err().to_string()
    }

    #[test]
    fn fvecs_rejects_mixed_dimensions() {
        let mut b = Vec::new();
        for d in [1i32, 2] {
            b.extend_from_slice(&d.to_le_bytes());
            b.extend_from_slice(&0f32.to_le_bytes());
        }
        assert!(err(read_fvecs(&tmp("mixed.fvecs", &b))).contains("mixed dimensions at row 1"));
        assert_eq!(read_fvecs(&tmp("empty.fvecs", &[])).unwrap(), (Vec::new(), 0, 0));
    }

    fn graph_bytes() -> Vec<u8> {
        let g = Graph { m: 2, efc: 4, d: 1, n: 1, entry: 0, max_level: 0, levels: vec![0], layers: vec![(vec![0, 0], vec![])], metric: 0 };
        let p = tmp("ok.hnswg", &[]);
        write_graph(&p, &g).unwrap();
        fs::read(&p).unwrap()
    }

    #[test]
    fn graph_rejects_bad_headers_and_lengths() {
        let good = graph_bytes();
        let mut v = good.clone();
        v[8] = 2;
        assert!(err(read_graph(&tmp("v.hnswg", &v))).contains("version 2"));
        let mut v = good.clone();
        v[44] = 5; // metric field
        assert!(err(read_graph(&tmp("m.hnswg", &v))).contains("unknown metric 5"));
        let mut v = good.clone();
        v.push(0);
        assert!(err(read_graph(&tmp("t.hnswg", &v))).contains("1 trailing bytes"));
        assert!(err(read_graph(&tmp("s.hnswg", &good[..good.len() - 1]))).contains("truncated at byte"));
        assert!(err(read_graph(&tmp("x.hnswg", b"HNSW"))).contains("truncated at byte 0"));
    }

    fn npy_bytes(version: u8, header: &str, body: &[u8]) -> Vec<u8> {
        let mut b = b"\x93NUMPY".to_vec();
        b.extend_from_slice(&[version, 0]);
        if version == 1 {
            b.extend_from_slice(&(header.len() as u16).to_le_bytes());
        } else {
            b.extend_from_slice(&(header.len() as u32).to_le_bytes());
        }
        b.extend_from_slice(header.as_bytes());
        b.extend_from_slice(body);
        b
    }

    #[test]
    fn npy_versions_and_rejections() {
        let h = "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2), }\n";
        let body: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        for v in [2, 3] {
            assert_eq!(read_npy_f32(&tmp("v.npy", &npy_bytes(v, h, &body))).unwrap(), (vec![1.0, 2.0], 1, 2));
        }
        let e = |name: &str, b: Vec<u8>| err(read_npy_f32(&tmp(name, &b)));
        assert!(e("short.npy", b"\x93NUMPY".to_vec()).contains("not a .npy file"));
        assert!(e("v4.npy", npy_bytes(4, h, &body)).contains("npy format version 4"));
        assert!(e("v2short.npy", b"\x93NUMPY\x02\x00\x00\x00".to_vec()).contains("npy format version 2"));
        assert!(e("trunc.npy", npy_bytes(1, h, &[])[..20].to_vec()).contains("truncated header"));
        assert!(e("f8.npy", npy_bytes(1, &h.replace("<f4", "<f8"), &body)).contains("need dtype <f4"));
        assert!(e("fo.npy", npy_bytes(1, &h.replace("False", "True"), &body)).contains("need C order"));
        assert!(e("noshape.npy", npy_bytes(1, "{'descr': '<f4', 'fortran_order': False}", &body)).contains("no shape"));
        assert!(e("badshape.npy", npy_bytes(1, &h.replace("(1, 2)", "(1, x)"), &body)).contains("bad shape 1,x"));
        assert!(e("1d.npy", npy_bytes(1, &h.replace("(1, 2)", "(2,)"), &body)).contains("need a 2-D array, shape is (2,)"));
        assert!(e("body.npy", npy_bytes(1, h, &body[..4])).contains("4 data bytes for shape (1, 2)"));
    }
}
