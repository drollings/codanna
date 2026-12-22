//! Optional compiler-index (SCIP) overlay reader.
//!
//! Disabled by default: nothing here runs unless indexing settings name
//! SCIP artifacts. The decoder implements the documented SCIP protobuf
//! wire subset this overlay consumes (Index -> Document -> Occurrence
//! -> Range); unknown fields are skipped, malformed input fails loudly
//! with a named error, and tree-sitter remains the sole producer of
//! nodes, spans, and full-text fields. SCIP only *adds* cross-file
//! edges for covered files, each stamped with provenance.

/// One decoded SCIP range (0-indexed lines/columns, as stored).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScipRange {
    /// 0-indexed start line.
    pub start_line: u32,
    /// 0-indexed start column.
    pub start_column: u32,
    /// 0-indexed end line.
    pub end_line: u32,
    /// 0-indexed end column.
    pub end_column: u32,
}

/// One decoded occurrence inside a document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScipOccurrence {
    /// Full SCIP symbol string.
    pub symbol: String,
    /// Occurrence span, when present.
    pub span: Option<ScipRange>,
    /// Enclosing-range span for references, when present.
    pub enclosing_range: Option<ScipRange>,
    /// True when the symbol-roles bitmask marks a definition.
    pub is_definition: bool,
}

/// One decoded SCIP document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScipDocument {
    /// Workspace-relative source path.
    pub relative_path: String,
    /// Document language tag, when present.
    pub language: String,
    /// Occurrences in file order.
    pub occurrences: Vec<ScipOccurrence>,
}

/// One decoded SCIP index artifact.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScipIndex {
    /// Documents in artifact order.
    pub documents: Vec<ScipDocument>,
}

enum FieldVal<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn varint(&mut self) -> Result<u64, String> {
        let mut value: u64 = 0;
        let mut shift = 0u32;
        loop {
            let byte = *self
                .buf
                .get(self.pos)
                .ok_or_else(|| "truncated varint".to_string())?;
            self.pos += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            shift += 7;
            if shift >= 64 {
                return Err("varint overflow".to_string());
            }
        }
    }

    /// Next field within `end`; `None` at a clean message boundary.
    fn next_field(&mut self, end: usize) -> Result<Option<(u32, FieldVal<'a>)>, String> {
        if self.pos >= end {
            return Ok(None);
        }
        let tag = self.varint()?;
        let field = (tag >> 3) as u32;
        if field == 0 {
            return Err("zero field number".to_string());
        }
        let value = match tag & 0x7 {
            0 => FieldVal::Varint(self.varint()?),
            2 => {
                let len =
                    usize::try_from(self.varint()?).map_err(|_| "length overflow".to_string())?;
                let start = self.pos;
                let stop = start
                    .checked_add(len)
                    .filter(|stop| *stop <= end && *stop <= self.buf.len())
                    .ok_or_else(|| "length-delimited field overruns message".to_string())?;
                self.pos = stop;
                FieldVal::Bytes(&self.buf[start..stop])
            }
            1 => {
                let start = self.pos;
                let stop = start
                    .checked_add(8)
                    .filter(|stop| *stop <= end && *stop <= self.buf.len())
                    .ok_or_else(|| "truncated fixed64".to_string())?;
                self.pos = stop;
                FieldVal::Bytes(&self.buf[start..stop])
            }
            5 => {
                let start = self.pos;
                let stop = start
                    .checked_add(4)
                    .filter(|stop| *stop <= end && *stop <= self.buf.len())
                    .ok_or_else(|| "truncated fixed32".to_string())?;
                self.pos = stop;
                FieldVal::Bytes(&self.buf[start..stop])
            }
            wire => return Err(format!("unsupported wire type {wire}")),
        };
        Ok(Some((field, value)))
    }
}

fn parse_range(bytes: &[u8]) -> Result<ScipRange, String> {
    let mut reader = Reader::new(bytes);
    let (mut start_line, mut start_column, mut end_line, mut end_column) = (0u32, 0u32, 0u32, 0u32);
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        match (field, value) {
            (1, FieldVal::Varint(v)) => start_line = v as u32,
            (2, FieldVal::Varint(v)) => start_column = v as u32,
            (3, FieldVal::Varint(v)) => end_line = v as u32,
            (4, FieldVal::Varint(v)) => end_column = v as u32,
            (5, FieldVal::Bytes(packed)) => {
                // Packed [start_line, start_column, end_line, end_column].
                let mut packed_reader = Reader::new(packed);
                let mut values = [0u32; 4];
                for slot in &mut values {
                    *slot = packed_reader.varint()? as u32;
                }
                [start_line, start_column, end_line, end_column] = values;
            }
            _ => {}
        }
    }
    // Same-line omission: absent end fields mean the end equals start.
    if end_line == 0 && end_column == 0 {
        end_line = start_line;
        end_column = start_column;
    }
    Ok(ScipRange {
        start_line,
        start_column,
        end_line,
        end_column,
    })
}

fn parse_occurrence(bytes: &[u8]) -> Result<ScipOccurrence, String> {
    let mut reader = Reader::new(bytes);
    let mut symbol = String::new();
    let mut span = None;
    let mut enclosing_range = None;
    let mut roles: u64 = 0;
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        match (field, value) {
            (1, FieldVal::Bytes(text)) => {
                symbol = String::from_utf8_lossy(text).into_owned();
            }
            (2, FieldVal::Bytes(range)) => span = Some(parse_range(range)?),
            (3, FieldVal::Varint(v)) => roles = v,
            (4, FieldVal::Bytes(range)) => enclosing_range = Some(parse_range(range)?),
            _ => {}
        }
    }
    Ok(ScipOccurrence {
        symbol,
        span,
        enclosing_range,
        is_definition: roles & 1 == 1,
    })
}

fn parse_document(bytes: &[u8]) -> Result<ScipDocument, String> {
    let mut reader = Reader::new(bytes);
    let mut relative_path = String::new();
    let mut language = String::new();
    let mut occurrences = Vec::new();
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        match (field, value) {
            (1, FieldVal::Bytes(text)) => {
                relative_path = String::from_utf8_lossy(text).into_owned();
            }
            (2, FieldVal::Bytes(occurrence)) => {
                occurrences.push(parse_occurrence(occurrence)?);
            }
            (3, FieldVal::Bytes(text)) => {
                language = String::from_utf8_lossy(text).into_owned();
            }
            _ => {}
        }
    }
    Ok(ScipDocument {
        relative_path,
        language,
        occurrences,
    })
}

/// Decode one SCIP index artifact. Unknown fields are skipped;
/// truncated or structurally invalid input is a loud `Err`.
pub fn decode_index(bytes: &[u8]) -> Result<ScipIndex, String> {
    let mut reader = Reader::new(bytes);
    let mut index = ScipIndex::default();
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        if field == 1
            && let FieldVal::Bytes(document) = value
        {
            index.documents.push(parse_document(document)?);
        }
    }
    Ok(index)
}

/// Human name from a SCIP symbol string: the last descriptor token,
/// stripped of call/index suffixes (e.g. `foo().` -> `foo`).
#[must_use]
pub fn symbol_short_name(symbol: &str) -> Option<String> {
    let token = symbol.rsplit(char::is_whitespace).next()?.trim();
    let token = token.trim_end_matches('.');
    let after_hash = token.rsplit('#').next().unwrap_or(token);
    let after_hash = after_hash.rsplit('.').next().unwrap_or(after_hash);
    let name: String = after_hash
        .chars()
        .take_while(|ch| ch.is_alphanumeric() || *ch == '_')
        .collect();
    (!name.is_empty()).then_some(name)
}

/// Innermost symbol whose stored line span contains a SCIP point.
/// Stored symbol lines and SCIP lines are both 0-indexed, so points
/// compare directly. Columns break ties on boundary lines only.
#[must_use]
pub fn innermost_containing(
    symbols: &[crate::Symbol],
    line0: u32,
    column0: u32,
) -> Option<crate::SymbolId> {
    let mut best: Option<&crate::Symbol> = None;
    let mut best_span = u64::MAX;
    for symbol in symbols {
        let (start, end) = (symbol.range.start_line, symbol.range.end_line);
        if line0 < start || line0 > end {
            continue;
        }
        if line0 == start && column0 < u32::from(symbol.range.start_column) {
            continue;
        }
        if line0 == end && column0 > u32::from(symbol.range.end_column) {
            continue;
        }
        let span = u64::from(end.saturating_sub(start)) * 10_000
            + u64::from(
                symbol
                    .range
                    .end_column
                    .saturating_sub(symbol.range.start_column),
            );
        if span < best_span {
            best_span = span;
            best = Some(symbol);
        }
    }
    best.map(|symbol| symbol.id)
}

/// Collect artifact files from configured paths (files directly,
/// directories recursively for `*.scip`). Missing paths become gaps.
pub fn collect_artifacts(
    paths: &[std::path::PathBuf],
) -> (Vec<std::path::PathBuf>, Vec<crate::query::Gap>) {
    let mut files = Vec::new();
    let mut gaps = Vec::new();
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|entry| entry.path());
        for entry in entries {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "scip") {
                out.push(path);
            }
        }
    }
    for path in paths {
        if path.is_file() {
            files.push(path.clone());
        } else if path.is_dir() {
            walk(path, &mut files);
        } else {
            gaps.push(crate::query::Gap {
                kind: "scip-missing".to_string(),
                detail: format!(
                    "configured SCIP artifact {} does not exist; heuristic resolution serving",
                    path.display()
                ),
            });
        }
    }
    files.sort();
    files.dedup();
    (files, gaps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(mut value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                return out;
            }
        }
    }

    fn field_varint(field: u32, value: u64) -> Vec<u8> {
        let mut out = varint(u64::from(field) << 3);
        out.extend(varint(value));
        out
    }

    fn field_bytes(field: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = varint((u64::from(field) << 3) | 2);
        out.extend(varint(payload.len() as u64));
        out.extend(payload);
        out
    }

    fn range_bytes(start_line: u64, start_col: u64, end_line: u64, end_col: u64) -> Vec<u8> {
        let mut out = field_varint(1, start_line);
        out.extend(field_varint(2, start_col));
        out.extend(field_varint(3, end_line));
        out.extend(field_varint(4, end_col));
        out
    }

    fn occurrence_bytes(symbol: &str, span: &[u8], roles: u64) -> Vec<u8> {
        let mut out = field_bytes(1, symbol.as_bytes());
        out.extend(field_bytes(2, span));
        out.extend(field_varint(3, roles));
        out
    }

    fn document_bytes(path: &str, occurrences: &[Vec<u8>]) -> Vec<u8> {
        let mut out = field_bytes(1, path.as_bytes());
        for occurrence in occurrences {
            out.extend(field_bytes(2, occurrence));
        }
        out
    }

    pub(super) fn sample_index() -> Vec<u8> {
        let definition = occurrence_bytes(
            "scip-rust crate demo 0.1.0 src/a.rs#foo().",
            &range_bytes(2, 4, 2, 9),
            1,
        );
        let reference = occurrence_bytes(
            "scip-rust crate demo 0.1.0 src/a.rs#foo().",
            &range_bytes(5, 8, 5, 11),
            0,
        );
        let mut document = document_bytes("src/a.rs", &[definition]);
        document.extend(field_bytes(3, b"rust"));
        let mut index = field_bytes(1, &document);
        let mut other = document_bytes("src/b.rs", &[reference]);
        other.extend(field_bytes(3, b"rust"));
        index.extend(field_bytes(1, &other));
        index
    }

    #[test]
    fn decodes_documents_occurrences_and_roles() {
        let index = decode_index(&sample_index()).expect("decodes");
        assert_eq!(index.documents.len(), 2);
        assert_eq!(index.documents[0].relative_path, "src/a.rs");
        assert_eq!(index.documents[0].language, "rust");
        let definition = &index.documents[0].occurrences[0];
        assert!(definition.is_definition);
        assert_eq!(definition.span.expect("span").start_line, 2);
        let reference = &index.documents[1].occurrences[0];
        assert!(!reference.is_definition);
        assert_eq!(symbol_short_name(&reference.symbol).as_deref(), Some("foo"));
    }

    #[test]
    fn malformed_inputs_fail_loudly() {
        assert!(decode_index(&[0xff, 0xff]).is_err());
        assert!(decode_index(&field_bytes(1, &[0x08])).is_err());
        assert!(decode_index(&[0x0b]).is_err());
    }

    #[test]
    fn short_names_strip_descriptor_suffixes() {
        assert_eq!(
            symbol_short_name("scip-go gopkg demo pkg.Foo().").as_deref(),
            Some("Foo")
        );
        assert_eq!(
            symbol_short_name("scip-python demo foo()").as_deref(),
            Some("foo")
        );
        assert_eq!(symbol_short_name("").as_deref(), None);
    }
}
