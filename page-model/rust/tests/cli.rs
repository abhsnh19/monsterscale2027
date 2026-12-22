//! Runs the hnsw-cliff binary as a child process on tiny data sets written to
//! the temp folder, one folder per test.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// An OS error's text: the Unix wording is checked on Unix; Windows words the
/// same failures differently ("The system cannot find the path specified.").
trait OsErrorSays {
    fn os_error_says(&self, unix: &str) -> bool;
}

impl OsErrorSays for String {
    fn os_error_says(&self, unix: &str) -> bool {
        !self.is_empty() && (cfg!(windows) || self.contains(unix))
    }
}


const BIN: &str = env!("CARGO_BIN_EXE_hnsw-cliff");

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("hnsw-cliff-cli-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str]) -> Output {
    Command::new(BIN).args(args).output().unwrap()
}

fn ok(args: &[&str]) -> String {
    let o = run(args);
    assert!(o.status.success(), "{args:?} failed: {}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap()
}

/// Runs a command that must fail with exit code 1; returns stderr.
fn fails(args: &[&str]) -> String {
    let o = run(args);
    assert_eq!(o.status.code(), Some(1), "{args:?}: {}", String::from_utf8_lossy(&o.stdout));
    String::from_utf8(o.stderr).unwrap()
}

/// Deterministic values in [-1, 1).
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn fvecs(path: &Path, x: &[f32], d: usize) {
    let mut b = Vec::new();
    for row in x.chunks(d) {
        b.extend_from_slice(&(d as i32).to_le_bytes());
        for v in row {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    fs::write(path, b).unwrap();
}

fn npy(path: &Path, x: &[f32], d: usize) {
    let mut h = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {d}), }}", x.len() / d);
    while (10 + h.len() + 1) % 64 != 0 {
        h.push(' ');
    }
    h.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend_from_slice(&(h.len() as u16).to_le_bytes());
    b.extend_from_slice(h.as_bytes());
    for v in x {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, b).unwrap();
}

/// base.fvecs (n x d) and queries.fvecs (nq x d) in a new folder.
fn fvecs_data(name: &str, n: usize, d: usize, nq: usize) -> PathBuf {
    let p = dir(name).join("data");
    fs::create_dir_all(&p).unwrap();
    fvecs(&p.join("base.fvecs"), &values(n * d, 1), d);
    fvecs(&p.join("queries.fvecs"), &values(nq * d, 2), d);
    p
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn usage_help_and_unknown_command() {
    let o = run(&[]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("usage: hnsw-cliff"));
    for h in ["-h", "--help", "help"] {
        assert!(ok(&[h]).contains("write-index"));
    }
    assert!(fails(&["nope"]).contains("unknown command nope"));
}

#[test]
fn formula_prints_and_writes_json() {
    let t = ok(&["formula"]);
    assert!(t.contains("d=768 M=16 RAM=128 GiB"));
    assert!(t.contains("level-0 record (4d + 8M + 12)"));
    let j = dir("formula").join("f.json");
    let t = ok(&["formula", "--d", "128", "--M=8", "--ram-gib", "1", "--threads", "4", "--json", s(&j)]);
    assert!(t.contains("d=128 M=8 RAM=1 GiB"));
    let body = fs::read_to_string(&j).unwrap();
    assert!(body.contains("\"level0_record_bytes\": 588"), "{body}");
    assert!(body.contains("\"quantization\""));
    // json to a folder that does not exist
    assert!(fails(&["formula", "--json", "/nonexistent-dir/x.json"]).contains("/nonexistent-dir/x.json"));
}

#[test]
fn flag_errors() {
    assert!(fails(&["formula", "positional"]).contains("unexpected argument \"positional\""));
    assert!(fails(&["formula", "--d"]).contains("--d needs a value"));
    assert!(fails(&["formula", "--bogus", "1"]).contains("unknown flag --bogus"));
    assert!(fails(&["formula", "--d", "x"]).contains("--d: cannot parse \"x\""));
}

#[test]
fn run_fvecs_all_layouts_with_io() {
    let data = fvecs_data("run", 300, 8, 8);
    fs::write(data.join("meta.json"), "{\"n\": 300, \"skew\": 0.5, \"d\": 8}").unwrap();
    let root = data.parent().unwrap().to_path_buf();
    let (out, cache) = (root.join("out"), root.join("cache"));
    let (saved, pages) = (root.join("saved.hnswg"), root.join("q.pages"));
    let base = [
        "run", "--data", s(&data), "--out", s(&out), "--cache", s(&cache), "--M", "4", "--efc", "16", "--ef", "10",
        "--ratios", "1.0,0.5,0.01", "--io-ratios", "1.0, 0.01,", "--io-queries", "3", "--tag", "t",
    ];
    let mut a = base.to_vec();
    a.extend(["--save-graph", s(&saved), "--dump-pages", s(&pages)]);
    let t = ok(&a);
    assert!(t.contains("building HNSW n=300 d=8 M=4 efC=16"), "{t}");
    assert!(t.contains("draw the figure with"));
    assert!(t.contains("(graph > cache)"));
    let j = fs::read_to_string(out.join("run-t.json")).unwrap();
    for k in ["\"implementation\": \"rust\"", "\"skew\": 0.5", "\"calibration\"", "\"split-graph-pinned\"", "\"toast_chunks_per_row\": 0"] {
        assert!(j.contains(k), "{k} missing");
    }
    let csv = fs::read_to_string(out.join("run-t.csv")).unwrap();
    assert!(csv.starts_with("layout,cache_ratio,"));
    assert!(csv.contains("\ncolocated,1.0,1.0,"), "{csv}");
    assert!(saved.exists() && pages.exists());

    // second run loads the cached graph and skips the plot hint
    let mut a = base.to_vec();
    a.push("--no-plot");
    let t = ok(&a);
    assert!(t.contains("loading graph"));
    assert!(!t.contains("draw the figure"));

    // an explicit --graph: good, wrong metric, wrong M, missing
    let mut a = base.to_vec();
    a.extend(["--graph", s(&saved), "--io-queries", "0"]);
    assert!(ok(&a).contains("loading graph"));
    a.extend(["--metric", "l2"]);
    assert!(fails(&a).contains("graph was built with metric cosine, run asks for l2"));
    let mut a = base.to_vec();
    a.extend(["--graph", s(&saved), "--M", "5"]);
    assert!(fails(&a).contains("graph is n=300 d=8 M=4"));
    let mut a = base.to_vec();
    let missing = root.join("missing.hnswg");
    a.extend(["--graph", s(&missing)]);
    assert!(fails(&a).contains("missing.hnswg: not found"));
    let mut a = base.to_vec();
    a.extend(["--graph", s(&pages)]);
    assert!(fails(&a).contains("not an .hnswg file"));

    // stack distances of the dumped pgvector pages
    let sd = root.join("sd.u64");
    let t = ok(&["stackdist", "--pages", s(&pages), "--out", s(&sd)]);
    assert!(t.starts_with("{\"references\": "), "{t}");
    assert_eq!(fs::metadata(&sd).unwrap().len() % 8, 0);
    assert!(fails(&["stackdist"]).contains("--pages is required"));
    assert!(fails(&["stackdist", "--pages", s(&pages)]).contains("--out is required"));
    assert!(fails(&["stackdist", "--pages", s(&saved), "--out", s(&sd)]).contains("not a .pages file"));
    assert!(fails(&["stackdist", "--pages", s(&pages), "--out", s(&root.join("no/such/dir"))]).os_error_says("No such file"));

    // write-index for each layout from the saved graph
    for lay in ["colocated", "split", "pgvector"] {
        let f = root.join(format!("{lay}.bin"));
        let t = ok(&["write-index", "--data", s(&data), "--graph", s(&saved), "--layout", lay, "--out", s(&f)]);
        assert_eq!(t.trim(), format!("{{\"bytes\": {}}}", fs::metadata(&f).unwrap().len()));
    }
    let f = root.join("default.bin");
    ok(&["write-index", "--data", s(&data), "--graph", s(&saved), "--out", s(&f)]);
    assert_eq!(fs::read(&f).unwrap(), fs::read(root.join("colocated.bin")).unwrap());
    let w = |extra: &[&str]| {
        let mut a = vec!["write-index"];
        a.extend_from_slice(extra);
        fails(&a)
    };
    assert!(w(&[]).contains("--data is required"));
    assert!(w(&["--data", s(&data)]).contains("--graph is required"));
    assert!(w(&["--data", s(&data), "--graph", s(&pages)]).contains("not an .hnswg file"));
    assert!(w(&["--data", s(&data), "--graph", s(&saved)]).contains("--out is required"));
    assert!(w(&["--data", s(&data), "--graph", s(&saved), "--layout", "zz", "--out", s(&f)]).contains("unknown layout zz"));
    assert!(w(&["--data", s(&root), "--graph", s(&saved)]).contains("no base.fvecs or corpus.npy"));
    assert!(w(&["--data", s(&data), "--graph", s(&saved), "--out", s(&root.join("no/such/x.bin"))]).os_error_says("No such file"));
    let other = fvecs_data("run-other", 20, 8, 2);
    assert!(w(&["--data", s(&other), "--graph", s(&saved)]).contains("graph does not match data"));
}

#[test]
fn run_npy_l2_without_io() {
    let root = dir("npy");
    let data = root.join("pg");
    fs::create_dir_all(&data).unwrap();
    npy(&data.join("corpus.npy"), &values(120 * 4, 3), 4);
    npy(&data.join("probes_zipf1.1.npy"), &values(10 * 4, 4), 4);
    fs::write(data.join("meta.json"), "{\"skew\": \"high\"}").unwrap();
    let out = root.join("out");
    let t = ok(&[
        "run", "--data", s(&data), "--probes", "zipf1.1", "--queries", "2", "--metric", "l2", "--M", "4", "--efc", "8",
        "--io-queries", "0", "--out", s(&out), "--cache", s(&root.join("c")), "--rebuild",
    ]);
    assert!(t.contains("recall@10"));
    let j = fs::read_to_string(out.join("run-n120-d4-M4-ef40-pg.json")).unwrap();
    assert!(j.contains("\"queries\": 2"), "{j}");
    assert!(j.contains("\"skew\": null"));
    assert!(!j.contains("\"calibration\""));
    // --queries 0 keeps every probe
    let t = ok(&[
        "run", "--data", s(&data), "--probes", "zipf1.1", "--queries", "0", "--M", "4", "--efc", "8", "--io-queries", "0",
        "--out", s(&out), "--cache", s(&root.join("c")), "--tag", "all",
    ]);
    assert!(t.contains("tracing 10 queries"), "{t}");
    // missing probes file
    assert!(fails(&["run", "--data", s(&data), "--out", s(&out), "--cache", s(&root.join("c"))]).os_error_says("No such file"));
    // broken corpus
    fs::write(data.join("corpus.npy"), b"nope").unwrap();
    assert!(fails(&["run", "--data", s(&data), "--out", s(&out), "--cache", s(&root.join("c"))]).contains("not a .npy file"));
}

#[test]
fn run_meta_without_skew_and_bad_inputs() {
    let data = fvecs_data("bad", 30, 4, 1);
    let root = data.parent().unwrap().to_path_buf();
    let (o, c) = (root.join("o"), root.join("c"));
    let r = |extra: &[&str]| {
        let mut a = vec!["run", "--data", s(&data), "--out", s(&o), "--cache", s(&c)];
        a.extend_from_slice(extra);
        fails(&a)
    };
    assert!(fails(&["run"]).contains("--data is required"));
    assert!(fails(&["run", "--frobnicate"]).contains("unknown flag --frobnicate"));
    assert!(fails(&["stackdist", "--x"]).contains("unknown flag --x"));
    assert!(fails(&["write-index", "--x"]).contains("unknown flag --x"));
    assert!(r(&[]).contains("need at least 2 queries of dimension 4"));
    assert!(r(&["--ratios", "1,x"]).contains("bad number \"x\""));
    assert!(r(&["--io-ratios", "y"]).contains("bad number \"y\""));
    assert!(r(&["--metric", "ip"]).contains("metric must be cosine or l2, not ip"));
    assert!(r(&["--M", "-1"]).contains("--M: cannot parse"));
    // queries of another dimension
    fvecs(&data.join("queries.fvecs"), &values(4 * 3, 5), 3);
    assert!(r(&[]).contains("need at least 2 queries of dimension 4"));
    // bad fvecs files
    // under 4 bytes reads as empty, as np.fromfile does
    fs::write(data.join("queries.fvecs"), [1u8, 0, 0]).unwrap();
    assert!(r(&[]).contains("need at least 2 queries"));
    fs::write(data.join("queries.fvecs"), [1u8, 0, 0, 0, 0]).unwrap();
    assert!(r(&[]).contains("size 5 is not a multiple of 8"));
    fs::write(data.join("base.fvecs"), (-1i32).to_le_bytes()).unwrap();
    assert!(r(&[]).contains("dimension -1"));
    // out and cache that cannot be created (a file is in the way)
    let blocker = root.join("file");
    fs::write(&blocker, "x").unwrap();
    let in_file = blocker.join("sub");
    assert!(fails(&["run", "--data", s(&data), "--out", s(&in_file)]).os_error_says("ot a directory"));
    assert!(fails(&["run", "--data", s(&data), "--out", s(&o), "--cache", s(&in_file)]).os_error_says("ot a directory"));

    // meta.json without "skew", and an unreadable cache path for the graph write
    let data = fvecs_data("noskew", 40, 4, 4);
    fs::write(data.join("meta.json"), "{\"n\": 40}").unwrap();
    let root = data.parent().unwrap().to_path_buf();
    let o = root.join("o");
    let t = ok(&["run", "--data", s(&data), "--out", s(&o), "--cache", s(&root.join("c")), "--M", "4", "--efc", "8", "--io-queries", "0", "--tag", "x"]);
    assert!(t.contains("wrote"));
    assert!(fs::read_to_string(o.join("run-x.json")).unwrap().contains("\"skew\": null"));
    // --save-graph and --dump-pages into a missing folder
    let bad = s(&root.join("no/such/f")).to_string();
    let cdir = root.join("c");
    let common = ["run", "--data", s(&data), "--out", s(&o), "--cache", s(&cdir), "--M", "4", "--efc", "8", "--io-queries", "0"];
    let mut a = common.to_vec();
    a.extend(["--save-graph", &bad]);
    assert!(fails(&a).os_error_says("No such file"));
    let mut a = common.to_vec();
    a.extend(["--dump-pages", &bad]);
    assert!(fails(&a).os_error_says("No such file"));
    // results JSON path that is a folder
    fs::create_dir_all(o.join("run-y.json")).unwrap();
    let mut a = common.to_vec();
    a.extend(["--tag", "y"]);
    assert!(fails(&a).contains("run-y.json"));
}
