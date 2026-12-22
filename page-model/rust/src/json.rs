//! A minimal JSON writer, so the crate needs no dependencies. Output keeps key
//! order and matches the schema the Python side writes.

use std::fmt::Write as _;

#[derive(Clone, Debug)]
pub enum J {
    Null,
    Bool(bool),
    Int(i64),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    pub fn obj() -> J {
        J::Obj(Vec::new())
    }

    /// Append a key to an object (panics on non-objects: a programming error).
    pub fn set(&mut self, key: &str, value: J) -> &mut Self {
        match self {
            J::Obj(v) => {
                if let Some(slot) = v.iter_mut().find(|(k, _)| k == key) {
                    slot.1 = value;
                } else {
                    v.push((key.to_string(), value));
                }
            }
            _ => panic!("J::set on a non-object"),
        }
        self
    }

    pub fn get(&self, key: &str) -> Option<&J> {
        match self {
            J::Obj(v) => v.iter().find(|(k, _)| k == key).map(|(_, j)| j),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            J::Num(x) => Some(*x),
            J::Int(i) => Some(*i as f64),
            _ => None,
        }
    }
}

impl From<f64> for J {
    fn from(x: f64) -> J {
        J::Num(x)
    }
}
impl From<i64> for J {
    fn from(x: i64) -> J {
        J::Int(x)
    }
}
impl From<u64> for J {
    fn from(x: u64) -> J {
        J::Int(x as i64)
    }
}
impl From<usize> for J {
    fn from(x: usize) -> J {
        J::Int(x as i64)
    }
}
impl From<bool> for J {
    fn from(x: bool) -> J {
        J::Bool(x)
    }
}
impl From<&str> for J {
    fn from(x: &str) -> J {
        J::Str(x.to_string())
    }
}
impl From<String> for J {
    fn from(x: String) -> J {
        J::Str(x)
    }
}

fn escape(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write(j: &J, out: &mut String, indent: usize) {
    let pad = |out: &mut String, n: usize| {
        for _ in 0..n {
            out.push_str("  ");
        }
    };
    match j {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Int(i) => {
            let _ = write!(out, "{i}");
        }
        J::Num(x) => {
            if x.is_finite() {
                let _ = write!(out, "{x:?}");
            } else {
                out.push_str("null");
            }
        }
        J::Str(s) => escape(s, out),
        J::Arr(v) => {
            if v.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            for (i, x) in v.iter().enumerate() {
                pad(out, indent + 1);
                write(x, out, indent + 1);
                if i + 1 < v.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            pad(out, indent);
            out.push(']');
        }
        J::Obj(v) => {
            if v.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            for (i, (k, x)) in v.iter().enumerate() {
                pad(out, indent + 1);
                escape(k, out);
                out.push_str(": ");
                write(x, out, indent + 1);
                if i + 1 < v.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            pad(out, indent);
            out.push('}');
        }
    }
}

pub fn to_pretty(j: &J) -> String {
    let mut s = String::new();
    write(j, &mut s, 0);
    s.push('\n');
    s
}

/// ISO-8601 UTC timestamp without a date library (Hinnant's civil-from-days).
pub fn utc_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_nested_values() {
        let mut o = J::obj();
        o.set("a", 1i64.into()).set("b", J::Arr(vec![0.5.into(), J::Null])).set("s", "q\"x".into());
        let s = to_pretty(&o);
        assert!(s.contains("\"a\": 1"));
        assert!(s.contains("0.5"));
        assert!(s.contains("\"q\\\"x\""));
    }

    #[test]
    fn timestamp_shape() {
        let t = utc_now();
        assert_eq!(t.len(), 20);
        assert!(t.ends_with('Z'));
    }
}

#[cfg(test)]
mod edge_tests {
    use super::*;

    #[test]
    fn escapes_control_characters_and_writes_empty_containers() {
        let mut o = J::obj();
        o.set("s", String::from("a\"b\\c\nd\re\tf\u{1}g").into())
            .set("t", true.into())
            .set("f", false.into())
            .set("nan", f64::NAN.into())
            .set("arr", J::Arr(Vec::new()))
            .set("obj", J::obj())
            .set("u", 7u64.into())
            .set("z", 8usize.into())
            .set("null", J::Null);
        o.set("u", 9u64.into()); // replaces in place
        let s = to_pretty(&o);
        assert!(s.contains(r#""s": "a\"b\\c\nd\re\tf\u0001g""#), "{s}");
        for want in ["\"t\": true", "\"f\": false", "\"nan\": null", "\"arr\": []", "\"obj\": {}", "\"u\": 9", "\"z\": 8", "\"null\": null"] {
            assert!(s.contains(want), "{want} in {s}");
        }
        assert_eq!(o.get("u").and_then(J::as_f64), Some(9.0));
        assert_eq!(o.get("nan").and_then(J::as_f64).map(f64::is_nan), Some(true));
        assert_eq!(o.get("s").and_then(J::as_f64), None);
        assert!(o.get("missing").is_none());
        assert!(J::Null.get("x").is_none());
    }

    #[test]
    #[should_panic(expected = "J::set on a non-object")]
    fn set_on_array_panics() {
        J::Arr(Vec::new()).set("k", J::Null);
    }
}
