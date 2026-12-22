//! `hnsw-cliff {formula,run,stackdist,write-index}`. The Rust twin of
//! `python -m hnsw_cliff`: `run` takes the same flags and writes the same
//! results JSON and CSV, with "implementation": "rust". Synthetic data comes
//! from `python -m hnsw_cliff data` (or any TEXMEX .fvecs pair), or from a
//! data folder of the pgvector harness (corpus.npy + probes_<skew>.npy).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use hnsw_cliff::data::brute_force_topk;
use hnsw_cliff::formats;
use hnsw_cliff::formula;
use hnsw_cliff::hnsw::{metric_name, parse_metric, Hnsw, Trace, KIND_HEAP, KIND_LINKS, KIND_UPPER, KIND_VECTOR};
use hnsw_cliff::json::{to_pretty, utc_now, J};
use hnsw_cliff::layout::Layout;
use hnsw_cliff::pageio::{calibrate, io_curve, write_index, UncachedReader};
use hnsw_cliff::replay::{stack_distances, FaultModel, COLD};

// Same defaults as cli.py: 1/x for every x the pgvector harness sweeps, plus deeper points.
const RATIOS: &str = "1.6666666666666667,1.25,1.1111111111111112,1.0,0.95,0.9090909090909091,0.9,0.85,0.8,0.7,\
0.6666666666666666,0.6,0.5,0.4,0.3333333333333333,0.3,0.25,0.2,0.1,0.05";
const IO_RATIOS: &str = "1.0,0.8,0.6666666666666666,0.5,0.3333333333333333,0.25,0.1";
const RECALL_QUERIES: usize = 200;

type Res<T> = Result<T, String>;

fn log(msg: &str) {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let t = s % 86400;
    println!("[{:02}:{:02}:{:02}Z] {msg}", t / 3600, (t / 60) % 60, t % 60);
}

/// Minimal `--flag value` / `--switch` parser. Unknown flags are errors.
struct Args {
    kv: HashMap<String, String>,
}

impl Args {
    fn parse(raw: &[String], switches: &[&str], known: &[&str]) -> Res<Args> {
        let mut a = Args { kv: HashMap::new() };
        let mut i = 0;
        while i < raw.len() {
            let s = &raw[i];
            let Some(name) = s.strip_prefix("--") else {
                return Err(format!("unexpected argument {s:?}"));
            };
            let (name, inline) = match name.split_once('=') {
                Some((n, v)) => (n.to_string(), Some(v.to_string())),
                None => (name.to_string(), None),
            };
            if switches.contains(&name.as_str()) {
                a.kv.insert(name, "1".into());
            } else if known.contains(&name.as_str()) {
                let v = match inline {
                    Some(v) => v,
                    None => {
                        i += 1;
                        raw.get(i).cloned().ok_or(format!("--{name} needs a value"))?
                    }
                };
                a.kv.insert(name, v);
            } else {
                return Err(format!("unknown flag --{name}"));
            }
            i += 1;
        }
        Ok(a)
    }
    fn s(&self, k: &str) -> Option<&str> {
        self.kv.get(k).map(|s| s.as_str())
    }
    fn on(&self, k: &str) -> bool {
        self.kv.contains_key(k)
    }
    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Res<T> {
        match self.s(k) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("--{k}: cannot parse {v:?}")),
        }
    }
}

fn floats(s: &str) -> Res<Vec<f64>> {
    s.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse().map_err(|_| format!("bad number {x:?}"))).collect()
}

fn write(path: &Path, text: &str) -> Res<()> {
    fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn harness_dir() -> PathBuf {
    // rust/ sits inside the harness folder; results default to ../results like the Python CLI.
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."))
}

fn platform() -> &'static str {
    platform_of(std::env::consts::OS)
}

/// Same strings as Python's sys.platform, so results files compare.
fn platform_of(os: &'static str) -> &'static str {
    match os {
        "macos" => "darwin",
        "windows" => "win32",
        other => other,
    }
}

// ------------------------------------------------------------------ formula
fn cmd_formula(raw: &[String]) -> Res<()> {
    let a = Args::parse(raw, &[], &["d", "M", "ram-gib", "threads", "json"])?;
    let (d, m) = (a.num("d", 768u64)?, a.num("M", 16u64)?);
    let ram = a.num("ram-gib", 128.0f64)?;
    let s = formula::summary(d, m, ram, a.num("threads", 1u64)?);
    let g = |k: &str| s.get(k).and_then(J::as_f64).unwrap_or(f64::NAN);
    println!("d={d} M={m} RAM={ram} GiB");
    println!("  level-0 record (4d + 8M + 12)       {:>10} B", g("level0_record_bytes"));
    println!("  vector share / graph share         {:>8.1}% / {:.1}%", 100.0 * g("vector_share"), 100.0 * g("graph_share"));
    println!("  upper layers (4M+4)/(M-1)           {:>10.2} B", g("upper_layer_bytes"));
    println!("  capacity, level-0 only              {:>13}", g("capacity_level0_only"));
    for (plat, _) in formula::MUTEX {
        println!("  full per-element bytes, {plat:<12} {:>9.1} B  -> capacity {}", g(&format!("full_bytes_{plat}")), g(&format!("capacity_full_{plat}")));
    }
    if let Some(p) = a.s("json") {
        write(Path::new(p), &to_pretty(&s))?;
    }
    Ok(())
}

// ------------------------------------------------------------------ run
type Dataset = (Vec<f32>, usize, usize, Vec<f32>, usize);

/// Ours (base.fvecs + queries.fvecs, all queries) or the pgvector harness's
/// (corpus.npy + probes_<probes>.npy, the first 2 x `queries`); same rule as cli.py.
fn load_dataset(dir: &Path, probes: &str, queries: usize) -> Res<Dataset> {
    let (base, n, d, q, nq_all, dq) = if dir.join("base.fvecs").exists() {
        let (base, n, d) = formats::read_fvecs(&dir.join("base.fvecs")).map_err(|e| e.to_string())?;
        let (q, nq_all, dq) = formats::read_fvecs(&dir.join("queries.fvecs")).map_err(|e| e.to_string())?;
        (base, n, d, q, nq_all, dq)
    } else if dir.join("corpus.npy").exists() {
        let (base, n, d) = formats::read_npy_f32(&dir.join("corpus.npy")).map_err(|e| e.to_string())?;
        let (q, nq_all, dq) = formats::read_npy_f32(&dir.join(format!("probes_{probes}.npy"))).map_err(|e| e.to_string())?;
        let keep = if queries > 0 { nq_all.min(2 * queries) } else { nq_all };
        (base, n, d, q[..keep * dq].to_vec(), keep, dq)
    } else {
        return Err(format!("{}: no base.fvecs or corpus.npy", dir.display()));
    };
    if nq_all < 2 || dq != d {
        return Err(format!("{}: need at least 2 queries of dimension {d}", dir.display()));
    }
    let half = nq_all / 2;
    Ok((base, n, d, q[..2 * half * d].to_vec(), half))
}

fn data_skew(dir: &Path) -> J {
    // meta.json is written by the Python generator; read "skew" without a JSON parser.
    let Ok(t) = fs::read_to_string(dir.join("meta.json")) else { return J::Null };
    let Some(i) = t.find("\"skew\"") else { return J::Null };
    let rest = t[i + 6..].trim_start().trim_start_matches(':').trim_start();
    let end = rest.find([',', '}', '\n']).unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().map(J::from).unwrap_or(J::Null)
}

fn save(out: &mut J, path: &Path) -> Res<()> {
    out.set("generated", utc_now().into());
    write(path, &to_pretty(out))
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for x in v {
        s += x;
        n += 1;
    }
    if n == 0 {
        f64::NAN
    } else {
        s / n as f64
    }
}

fn cmd_run(raw: &[String]) -> Res<()> {
    let a = Args::parse(
        raw,
        &["rebuild", "no-plot"],
        &[
            "data", "probes", "n", "d", "queries", "skew", "generator", "clusters", "sigma", "n-probes", "M", "efc", "ef", "metric",
            "seed", "ratios",
            "io-ratios", "io-queries", "out", "cache", "tag", "graph", "save-graph", "dump-pages",
        ],
    )?;
    let t_start = Instant::now();
    let mut timings = J::obj();
    let data_dir = PathBuf::from(a.s("data").ok_or("--data is required (generate it with `python -m hnsw_cliff data DIR`)")?);
    let out_dir = a.s("out").map(PathBuf::from).unwrap_or_else(|| harness_dir().join("results"));
    let cache = a.s("cache").map(PathBuf::from).unwrap_or_else(|| harness_dir().join(".cache"));
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&cache).map_err(|e| e.to_string())?;
    let m: usize = a.num("M", 16)?;
    let efc: usize = a.num("efc", 64)?;
    let ef: usize = a.num("ef", 40)?;
    let metric = parse_metric(a.s("metric").unwrap_or("cosine"))?;
    let seed: u64 = a.num("seed", 1)?;
    let io_queries: usize = a.num("io-queries", 100)?;
    let ratios_s = a.s("ratios").unwrap_or(RATIOS).to_string();
    let io_ratios_s = a.s("io-ratios").unwrap_or(IO_RATIOS).to_string();
    let (ratios, io_ratios) = (floats(&ratios_s)?, floats(&io_ratios_s)?);

    let t0 = Instant::now();
    let (base, n, d, queries, nq) = load_dataset(&data_dir, a.s("probes").unwrap_or("uniform"), a.num("queries", 400usize)?)?;
    timings.set("load_s", t0.elapsed().as_secs_f64().into());

    let dname = data_dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "data".into());
    let tag = a.s("tag").map(String::from).unwrap_or_else(|| format!("n{n}-d{d}-M{m}-ef{ef}-{dname}"));
    let jpath = out_dir.join(format!("run-{tag}.json"));
    let mut cfg = J::obj();
    cfg.set("data", data_dir.display().to_string().into())
        .set("n", n.into())
        .set("d", d.into())
        .set("M", m.into())
        .set("efc", efc.into())
        .set("ef", ef.into())
        .set("metric", metric_name(metric).into())
        .set("queries", nq.into())
        .set("seed", seed.into())
        .set("ratios", ratios_s.clone().into())
        .set("io_ratios", io_ratios_s.clone().into())
        .set("io_queries", io_queries.into())
        .set("skew", data_skew(&data_dir));
    let mut plat = J::obj();
    plat.set("sys", platform().into()).set("page", 4096u64.into());
    let mut out = J::obj();
    out.set("implementation", "rust".into())
        .set("config", cfg)
        .set("formula", formula::summary(d as u64, m as u64, 128.0, 1))
        .set("platform", plat);

    // graph
    let t0 = Instant::now();
    let graph_path = a.s("graph").map(PathBuf::from).unwrap_or_else(|| cache.join(format!("graph-{dname}-{}-M{m}-efc{efc}-seed{seed}.rs.hnswg", metric_name(metric))));
    let mut h = if graph_path.exists() && !a.on("rebuild") {
        log(&format!("loading graph {}", graph_path.display()));
        let g = formats::read_graph(&graph_path).map_err(|e| e.to_string())?;
        if g.n as usize != n || g.d as usize != d || g.m as usize != m {
            return Err(format!("{}: graph is n={} d={} M={}, data is n={n} d={d} M={m}", graph_path.display(), g.n, g.d, g.m));
        }
        if g.metric != metric {
            return Err(format!("{}: graph was built with metric {}, run asks for {}", graph_path.display(), metric_name(g.metric), metric_name(metric)));
        }
        let h = Hnsw::from_graph(&g, base.clone());
        timings.set("build_s", 0.0.into()).set("graph_load_s", t0.elapsed().as_secs_f64().into());
        h
    } else {
        if a.s("graph").is_some() {
            return Err(format!("{}: not found", graph_path.display()));
        }
        log(&format!("building HNSW n={n} d={d} M={m} efC={efc}"));
        let mut h = Hnsw::with_metric(d, m, efc, seed, metric);
        let step = (n / 10).max(1);
        for i in 0..n {
            h.add(&base[i * d..(i + 1) * d]);
            if (i + 1) % step == 0 {
                log(&format!("  {}/{n} inserted ({:.0}s)", i + 1, t0.elapsed().as_secs_f64()));
            }
        }
        timings.set("build_s", t0.elapsed().as_secs_f64().into());
        formats::write_graph(&graph_path, &h.to_graph()).map_err(|e| e.to_string())?;
        h
    };
    if let Some(p) = a.s("save-graph") {
        formats::write_graph(Path::new(p), &h.to_graph()).map_err(|e| e.to_string())?;
    }

    // trace
    log(&format!("tracing {} queries at ef={ef}", 2 * nq));
    let t0 = Instant::now();
    let mut traces: Vec<Trace> = Vec::with_capacity(2 * nq);
    let mut results: Vec<Vec<u32>> = Vec::with_capacity(2 * nq);
    for qi in 0..2 * nq {
        let mut tr = Vec::new();
        results.push(h.search(&queries[qi * d..(qi + 1) * d], 10, ef, Some(&mut tr)));
        traces.push(tr);
    }
    timings.set("trace_s", t0.elapsed().as_secs_f64().into());

    // recall
    let t0 = Instant::now();
    let n_check = RECALL_QUERIES.min(nq);
    let truth = brute_force_topk(&base, n, d, &queries[nq * d..(nq + n_check) * d], 10, metric);
    let recall = mean(truth.iter().zip(&results[nq..nq + n_check]).map(|(t, g)| g.iter().filter(|x| t.contains(x)).count() as f64 / 10.0));
    out.set("recall_at_10", recall.into());
    timings.set("recall_s", t0.elapsed().as_secs_f64().into());
    log(&format!("recall@10 = {recall:.3} on {n_check} queries"));

    let count = |tr: &Trace, k: u8| tr.iter().filter(|&&(kk, _)| kk == k).count() as f64;
    let mut tj = J::obj();
    tj.set("hops_mean", mean(traces[nq..].iter().map(|t| count(t, KIND_LINKS))).into())
        .set("vector_reads_mean", mean(traces[nq..].iter().map(|t| count(t, KIND_VECTOR))).into())
        .set("upper_reads_mean", mean(traces[nq..].iter().map(|t| count(t, KIND_UPPER))).into())
        .set("heap_reads_mean", mean(traces[nq..].iter().map(|t| count(t, KIND_HEAP))).into());
    out.set("trace", tj);
    save(&mut out, &jpath)?;

    // replay + io
    let (nn, dd, mm) = (n as u64, d as u64, m as u64);
    let variants = [
        ("colocated", Layout::colocated(nn, dd, mm), false),
        ("split", Layout::split(nn, dd, mm), false),
        ("split-graph-pinned", Layout::split(nn, dd, mm), true),
        ("pgvector", Layout::pgvector(dd, mm, &h.levels), false),
    ];
    let mut layouts = J::obj();
    let (mut replay_s, mut io_s) = (0.0, 0.0);
    for (name, lay, pin) in variants {
        log(&format!("replaying {name}: {} pages", lay.total_pages()));
        let t0 = Instant::now();
        let qpages: Vec<Vec<u64>> = traces
            .iter()
            .map(|t| {
                let mut p = Vec::new();
                lay.pages_for_trace(t, &mut p);
                p
            })
            .collect();
        if name == "pgvector" {
            if let Some(p) = a.s("dump-pages") {
                formats::write_pages(Path::new(p), &qpages).map_err(|e| e.to_string())?;
            }
        }
        let graph = lay.graph_pages();
        let pinned = if pin { graph.clone() } else { 0..0 };
        let model = FaultModel::new(&qpages, nq, lay.total_pages(), pinned.clone());
        let mp = &qpages[nq..];
        let distinct = |p: &Vec<u64>| {
            let mut s = p.clone();
            s.sort_unstable();
            s.dedup();
            s.len() as f64
        };
        let touch = if graph.is_empty() {
            J::Null
        } else {
            mean(mp.iter().map(|p| p.iter().filter(|x| graph.contains(x)).count() as f64 / p.len() as f64)).into()
        };
        let mut e = J::obj();
        e.set("total_pages", lay.total_pages().into())
            .set("index_bytes", lay.total_bytes().into())
            .set("pinned_pages", (pinned.end - pinned.start).into())
            .set("pages_touched_mean", mean(mp.iter().map(|p| p.len() as f64)).into())
            .set("distinct_pages_mean", mean(mp.iter().map(distinct)).into())
            .set("graph_touch_share", touch)
            .set("curve", model.curve(&ratios));
        if let Some(pg) = &lay.pg {
            e.set("sizes", pg_sizes(pg, nn, dd, mm));
        }
        replay_s += t0.elapsed().as_secs_f64();
        if io_queries > 0 {
            let t0 = Instant::now();
            let bin = cache.join(format!("index-{}-{tag}.rs.bin", lay.name()));
            write_index(&h, &lay, &bin).map_err(|e| format!("{}: {e}", bin.display()))?;
            let mut rd = UncachedReader::open(&bin, lay.page as usize).map_err(|e| e.to_string())?;
            if out.get("calibration").is_none() {
                let c = calibrate(&mut rd, lay.total_pages(), 2000, seed).map_err(|e| e.to_string())?;
                let g = |k: &str| c.get(k).and_then(J::as_f64).unwrap_or(f64::NAN);
                log(&format!(
                    "device: random 4K p50 {:.0} us, p99 {:.0} us, same-page p50 {:.0} us ({})",
                    g("random_us_p50"),
                    g("random_us_p99"),
                    g("same_page_us_p50"),
                    rd.mode
                ));
                out.set("calibration", c);
            }
            e.set("io", io_curve(&mut rd, &model, &io_ratios, io_queries).map_err(|e| e.to_string())?);
            io_s += t0.elapsed().as_secs_f64();
        }
        layouts.set(name, e);
        out.set("layouts", layouts.clone());
        save(&mut out, &jpath)?;
    }
    timings.set("replay_s", replay_s.into()).set("io_s", io_s.into()).set("total_s", t_start.elapsed().as_secs_f64().into());
    out.set("timings", timings);
    save(&mut out, &jpath)?;
    write_csv(&out, &out_dir.join(format!("run-{tag}.csv")))?;
    print_table(&out, &ratios);
    if !a.on("no-plot") {
        log(&format!("draw the figure with: python -m hnsw_cliff plot {}", jpath.display()));
    }
    log(&format!("wrote {}", jpath.display()));
    Ok(())
}

/// Same keys as PgvectorLayout.sizes() in layout.py.
fn pg_sizes(pg: &hnsw_cliff::layout::PgPlace, n: u64, d: u64, m: u64) -> J {
    use hnsw_cliff::layout::{pg_element_tuple_bytes, pg_neighbor_tuple_bytes, PG_PAGE};
    let nf = n.max(1) as f64;
    let mut per = J::obj();
    per.set("index", ((pg.index_pages * PG_PAGE) as f64 / nf).into())
        .set("heap", ((pg.heap_pages * PG_PAGE) as f64 / nf).into())
        .set("toast", ((pg.toast_pages * PG_PAGE) as f64 / nf).into());
    let mut s = J::obj();
    s.set("index_bytes", (pg.index_pages * PG_PAGE).into())
        .set("heap_bytes", (pg.heap_pages * PG_PAGE).into())
        .set("toast_bytes", (pg.toast_pages * PG_PAGE).into())
        .set("bytes_per_row", per)
        .set("element_tuple_bytes", pg_element_tuple_bytes(d).into())
        .set("neighbor_tuple_bytes_level0", pg_neighbor_tuple_bytes(0, m).into())
        .set("heap_tuple_bytes", pg.heap_tuple_bytes.into())
        .set("toast_chunks_per_row", pg.toast_chunks.len().into());
    s
}

fn rows(j: Option<&J>) -> &[J] {
    match j {
        Some(J::Arr(v)) => v,
        _ => &[],
    }
}

fn feasible(r: &J) -> bool {
    matches!(r.get("feasible"), Some(J::Bool(true)))
}

/// Number formatting that matches Python's str(round(x, digits)) closely enough for a CSV.
fn num_str(j: Option<&J>, digits: Option<usize>) -> String {
    match j.and_then(J::as_f64) {
        None => String::new(),
        Some(x) => match digits {
            Some(dg) => {
                let s = format!("{x:.dg$}");
                let s = s.trim_end_matches('0').trim_end_matches('.');
                if s.contains('.') {
                    s.to_string()
                } else {
                    format!("{s}.0")
                }
            }
            None => format!("{x:?}"),
        },
    }
}

fn write_csv(out: &J, path: &Path) -> Res<()> {
    let mut s = String::from("layout,cache_ratio,index_over_cache,faults_mean,faults_p50,faults_p99,hit_rate,io_us_p50,io_us_p99\n");
    if let Some(J::Obj(ls)) = out.get("layouts") {
        for (name, e) in ls {
            let io: Vec<&J> = rows(e.get("io")).iter().filter(|r| feasible(r)).collect();
            for r in rows(e.get("curve")).iter().filter(|r| feasible(r)) {
                let cr = r.get("cache_ratio").and_then(J::as_f64);
                let i = io.iter().find(|x| x.get("cache_ratio").and_then(J::as_f64) == cr);
                s += &format!(
                    "{name},{},{},{},{},{},{},{},{}\n",
                    num_str(r.get("cache_ratio"), None),
                    num_str(r.get("index_over_cache"), Some(3)),
                    num_str(r.get("faults_mean"), Some(2)),
                    num_str(r.get("faults_p50"), None),
                    num_str(r.get("faults_p99"), None),
                    num_str(r.get("hit_rate"), Some(4)),
                    i.map(|x| num_str(x.get("io_us_p50"), None)).unwrap_or_default(),
                    i.map(|x| num_str(x.get("io_us_p99"), None)).unwrap_or_default(),
                );
            }
        }
    }
    write(path, &s)
}

fn print_table(out: &J, ratios: &[f64]) {
    println!("\nfaults per query (mean / p99) by working set over cache size");
    let Some(J::Obj(ls)) = out.get("layouts") else { return };
    print!("{:>12} ", "set/cache");
    for (n, _) in ls {
        print!("{n:>22} ");
    }
    println!();
    for &r in ratios {
        print!("{:>12.2} ", 1.0 / r);
        for (_, e) in ls {
            let row = rows(e.get("curve")).iter().find(|x| x.get("cache_ratio").and_then(J::as_f64) == Some(r));
            match row {
                Some(x) if feasible(x) => print!(
                    "{:>12.1} / {:>6.0} ",
                    x.get("faults_mean").and_then(J::as_f64).unwrap_or(f64::NAN),
                    x.get("faults_p99").and_then(J::as_f64).unwrap_or(f64::NAN)
                ),
                _ => print!("{:>22} ", "(graph > cache)"),
            }
        }
        println!();
    }
}

// ------------------------------------------------------------------ parity helpers
/// Stack distances of one page stream (all queries of a .pages file
/// concatenated), written as little-endian u64 with COLD = u64::MAX.
fn cmd_stackdist(raw: &[String]) -> Res<()> {
    let a = Args::parse(raw, &[], &["pages", "out"])?;
    let streams = formats::read_pages(Path::new(a.s("pages").ok_or("--pages is required")?)).map_err(|e| e.to_string())?;
    let flat: Vec<u64> = streams.concat();
    let t0 = Instant::now();
    let sd = stack_distances(&flat);
    let secs = t0.elapsed().as_secs_f64();
    let mut b = Vec::with_capacity(8 * sd.len());
    for x in &sd {
        b.extend_from_slice(&x.to_le_bytes());
    }
    let out = a.s("out").ok_or("--out is required")?;
    fs::write(out, b).map_err(|e| e.to_string())?;
    let cold = sd.iter().filter(|&&x| x == COLD).count();
    println!("{{\"references\": {}, \"cold\": {cold}, \"seconds\": {secs}}}", sd.len());
    Ok(())
}

fn cmd_write_index(raw: &[String]) -> Res<()> {
    let a = Args::parse(raw, &[], &["data", "graph", "layout", "out"])?;
    let dir = PathBuf::from(a.s("data").ok_or("--data is required")?);
    let (base, n, d, _, _) = load_dataset(&dir, "uniform", 0)?;
    let g = formats::read_graph(Path::new(a.s("graph").ok_or("--graph is required")?)).map_err(|e| e.to_string())?;
    if g.n as usize != n || g.d as usize != d {
        return Err("graph does not match data".into());
    }
    let h = Hnsw::from_graph(&g, base);
    let lay = match a.s("layout").unwrap_or("colocated") {
        "colocated" => Layout::colocated(n as u64, d as u64, g.m as u64),
        "split" => Layout::split(n as u64, d as u64, g.m as u64),
        "pgvector" => Layout::pgvector(d as u64, g.m as u64, &g.levels),
        other => return Err(format!("unknown layout {other}")),
    };
    let bytes = write_index(&h, &lay, Path::new(a.s("out").ok_or("--out is required")?)).map_err(|e| e.to_string())?;
    println!("{{\"bytes\": {bytes}}}");
    Ok(())
}

const USAGE: &str = "usage: hnsw-cliff <command> [flags]

  formula      [--d 768] [--M 16] [--ram-gib 128] [--threads 1] [--json PATH]
  run          --data DIR [--probes uniform|zipf1.1 --queries --M --efc --ef --metric cosine|l2
               --seed --ratios --io-ratios --io-queries --out --cache --tag --graph
               --save-graph --dump-pages --rebuild --no-plot]
  stackdist    --pages IN.pages --out OUT.u64
  write-index  --data DIR --graph G.hnswg --layout colocated|split|pgvector --out FILE

Flags match `python -m hnsw_cliff`. Make data with `python -m hnsw_cliff data DIR`.";

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let rest = &argv[1..];
    let r = match cmd.as_str() {
        "formula" => cmd_formula(rest),
        "run" => cmd_run(rest),
        "stackdist" => cmd_stackdist(rest),
        "write-index" => cmd_write_index(rest),
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command {other}\n\n{USAGE}")),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn platform_names_match_python() {
        assert_eq!(platform_of("macos"), "darwin");
        assert_eq!(platform_of("windows"), "win32");
        assert_eq!(platform_of("linux"), "linux");
        assert_eq!(platform(), platform_of(std::env::consts::OS));
    }

    #[test]
    fn mean_and_num_str_edges() {
        assert!(mean(std::iter::empty()).is_nan());
        assert_eq!(num_str(None, Some(2)), "");
        assert_eq!(num_str(Some(&J::Null), None), "");
        assert_eq!(num_str(Some(&J::Num(2.0)), Some(3)), "2.0");
        assert_eq!(num_str(Some(&J::Num(0.12345)), Some(3)), "0.123");
    }

    #[test]
    fn csv_without_layouts_is_just_the_header() {
        let p = std::env::temp_dir().join(format!("hnsw-cliff-main-{}.csv", std::process::id()));
        write_csv(&J::obj(), &p).unwrap();
        assert_eq!(fs::read_to_string(&p).unwrap().lines().count(), 1);
        print_table(&J::obj(), &[1.0]);
    }
}
