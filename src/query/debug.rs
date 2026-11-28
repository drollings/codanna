//! Structured debug tracing for AI troubleshooting of recall flow.
//!
//! JSONL to stderr when enabled; silent otherwise, never served.

/// One debug event; the caller decides the destination.
#[must_use]
pub fn format_event(stage: &str, query: &str, fields: &[(&str, &str)]) -> String {
    let mut parts = vec![
        format!("\"stage\":\"{stage}\""),
        format!("\"query\":\"{}\"", escape(query)),
    ];
    for (key, value) in fields {
        parts.push(format!("\"{key}\":\"{}\"", escape(value)));
    }
    format!("{{{}}}", parts.join(","))
}

/// Emit one JSONL diagnostics line to stderr when enabled.
pub fn emit(enabled: bool, stage: &str, query: &str, fields: &[(&str, String)]) {
    if !enabled {
        return;
    }
    let borrowed: Vec<(&str, &str)> = fields
        .iter()
        .map(|(key, value)| (*key, value.as_str()))
        .collect();
    eprintln!("{}", format_event(stage, query, &borrowed));
}

fn escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}
