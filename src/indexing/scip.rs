//! Optional compiler-index (SCIP) overlay reader.
//!
//! Disabled by default: nothing here runs unless indexing settings name
//! SCIP artifacts. The decoder implements the documented SCIP protobuf
//! wire subset this overlay consumes (Index -> Document -> Occurrence
//! -> Range, plus SymbolInformation relationships); unknown fields are
//! skipped, malformed input fails loudly with a named error, and
//! tree-sitter remains the sole producer of nodes, spans, and full-text
//! fields. SCIP only *adds* cross-file edges for covered files, each
//! stamped with provenance.
//!
//! Field numbers follow `scip.proto` (scip-code/scip): Index documents
//! are field 2, Document occurrences field 2 and symbols field 3,
//! Occurrence range field 1 plus the current `single_line_range`/`multi_line_range`
//! fields 8/9, symbol field 2, and symbol roles field 3.

/// One decoded SCIP range (0-indexed lines/columns, as stored).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

/// One decoded relationship attached to a `SymbolInformation`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScipRelationship {
    /// Related symbol string.
    pub symbol: String,
    /// Relationship marks a reference.
    pub is_reference: bool,
    /// Relationship marks an implementation of the related symbol.
    pub is_implementation: bool,
    /// Relationship marks a type definition.
    pub is_type_definition: bool,
    /// Relationship marks a definition.
    pub is_definition: bool,
}

/// One decoded `SymbolInformation` entry.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScipSymbolInfo {
    /// Symbol string.
    pub symbol: String,
    /// Relationships to other symbols.
    pub relationships: Vec<ScipRelationship>,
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
    /// Symbol information entries in document order.
    pub symbols: Vec<ScipSymbolInfo>,
}

/// One decoded SCIP index artifact.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScipIndex {
    /// Documents in artifact order.
    pub documents: Vec<ScipDocument>,
}

/// Persisted relation role of one SCIP identity record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScipRecordKind {
    /// Compiler definition occurrence.
    Definition,
    /// Compiler reference occurrence resolved to an indexed or external symbol.
    Reference,
    /// Compiler implementation relationship.
    Implements,
    /// Compiler type/inheritance relationship mapped conservatively to Extends.
    Extends,
}

impl ScipRecordKind {
    /// Stored spelling used on the `relation_kind` field.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Definition => "Definition",
            Self::Reference => "Reference",
            Self::Implements => "Implements",
            Self::Extends => "Extends",
        }
    }

    /// Parse a stored relation-kind spelling.
    #[must_use]
    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "Definition" => Some(Self::Definition),
            "Reference" => Some(Self::Reference),
            "Implements" => Some(Self::Implements),
            "Extends" => Some(Self::Extends),
            _ => None,
        }
    }
}

/// One durable SCIP definition/reference identity record stored in the
/// existing Tantivy index (no second truth store).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ScipRecord {
    /// Full parsed SCIP symbol string.
    pub symbol: String,
    /// Canonical parsed symbol normalization (or the raw symbol when local/malformed).
    pub symbol_norm: String,
    /// Parsed package coordinate, when available.
    pub package_norm: Option<String>,
    /// Workspace-relative source file path.
    pub file_path: String,
    /// Resolved indexed symbol id, or `None` for external/unresolved identity.
    pub symbol_id: Option<u32>,
    /// Enclosing indexed symbol id for reference/relationship occurrences.
    pub enclosing_symbol_id: Option<u32>,
    /// Resolved target indexed symbol id for relationship/reference rows.
    pub to_symbol_id: Option<u32>,
    /// Related target SCIP symbol for relationship records.
    pub target_symbol: Option<String>,
    /// Definition/reference/implementation/extension role.
    pub relation_kind: ScipRecordKind,
    /// True when the subject symbol has no indexed definition.
    pub external: bool,
    /// Occurrence span (0-indexed).
    pub span: Option<ScipRange>,
    /// Occurrence start line (0-indexed).
    pub occurrence_line: u32,
    /// Occurrence start column (0-indexed).
    pub occurrence_column: u32,
    /// Artifact/indexed language tag.
    pub language: String,
    /// Per-file indexed content freshness hash.
    pub file_hash: String,
    /// Provenance label (`scip`).
    pub provenance: &'static str,
}

impl ScipRecord {
    /// Build one identity record, delegating all symbol parsing to
    /// [`parse_scip_symbol`]. Local/malformed symbols keep their raw text as
    /// a conservative normalization fallback.
    #[must_use]
    pub fn new(
        symbol: &str,
        file_path: &str,
        relation_kind: ScipRecordKind,
        symbol_id: Option<u32>,
        enclosing_symbol_id: Option<u32>,
        to_symbol_id: Option<u32>,
        target_symbol: Option<String>,
        span: Option<ScipRange>,
        language: &str,
        file_hash: &str,
    ) -> Self {
        let parts = parse_scip_symbol(symbol);
        let symbol_norm = parts
            .as_ref()
            .map(|parts| parts.symbol_norm.clone())
            .unwrap_or_else(|| symbol.to_string());
        let package_norm = parts.and_then(|parts| parts.package_norm);
        let occurrence_line = span.map_or(0, |span| span.start_line);
        let occurrence_column = span.map_or(0, |span| span.start_column);
        Self {
            symbol: symbol.to_string(),
            symbol_norm,
            package_norm,
            file_path: file_path.to_string(),
            symbol_id,
            enclosing_symbol_id,
            to_symbol_id,
            target_symbol,
            relation_kind,
            external: symbol_id.is_none(),
            span,
            occurrence_line,
            occurrence_column,
            language: language.to_string(),
            file_hash: file_hash.to_string(),
            provenance: "scip",
        }
    }
}

/// Parsed `<scheme> <manager> <package> <version> <descriptor>` SCIP symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScipSymbolParts {
    /// Symbol scheme (`scip-rust`, `scip-typescript`, ...).
    pub scheme: String,
    /// Package manager token.
    pub manager: String,
    /// Package name token.
    pub package_name: String,
    /// Package version token.
    pub version: String,
    /// Descriptor suffix (everything after the version token).
    pub descriptor: String,
    /// Version-stripped canonical form.
    pub symbol_norm: String,
    /// Package coordinate, or `None` when placeholders were emitted.
    pub package_norm: Option<String>,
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

fn packed_varints(bytes: &[u8]) -> Result<Vec<u32>, String> {
    let mut reader = Reader::new(bytes);
    let mut out = Vec::new();
    while reader.pos < bytes.len() {
        out.push(reader.varint()? as u32);
    }
    Ok(out)
}

/// Build a range from the deprecated repeated `[line, start, (endLine,) end]`
/// integer list. One-element ranges cover the whole line; columns are
/// padded to `u32::MAX` so containment checks never miss a point on the line.
fn range_from_ints(ints: &[u32]) -> Option<ScipRange> {
    match ints {
        [] => None,
        [line] => Some(ScipRange {
            start_line: *line,
            start_column: 0,
            end_line: *line,
            end_column: u32::MAX,
        }),
        [line, start] => Some(ScipRange {
            start_line: *line,
            start_column: *start,
            end_line: *line,
            end_column: u32::MAX,
        }),
        [line, start, end] => Some(ScipRange {
            start_line: *line,
            start_column: *start,
            end_line: *line,
            end_column: *end,
        }),
        [start_line, start_col, end_line, end_col, ..] => Some(ScipRange {
            start_line: *start_line,
            start_column: *start_col,
            end_line: *end_line,
            end_column: *end_col,
        }),
    }
}

fn parse_range_message(bytes: &[u8]) -> Result<ScipRange, String> {
    let mut reader = Reader::new(bytes);
    let (mut start_line, mut start_column, mut end_line, mut end_column) = (0u32, 0u32, 0u32, 0u32);
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        match (field, value) {
            (1, FieldVal::Varint(v)) => start_line = v as u32,
            (2, FieldVal::Varint(v)) => start_column = v as u32,
            (3, FieldVal::Varint(v)) => end_line = v as u32,
            (4, FieldVal::Varint(v)) => end_column = v as u32,
            _ => {}
        }
    }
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

/// Current SCIP `SingleLineRange { line = 1; start_character = 2; end_character = 3; }`.
fn parse_single_line_range(bytes: &[u8]) -> Result<ScipRange, String> {
    let mut reader = Reader::new(bytes);
    let (mut line, mut start, mut end) = (0u32, 0u32, 0u32);
    let mut saw_end = false;
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        if let FieldVal::Varint(v) = value {
            match field {
                1 => line = v as u32,
                2 => start = v as u32,
                3 => {
                    end = v as u32;
                    saw_end = true;
                }
                _ => {}
            }
        }
    }
    if !saw_end {
        end = u32::MAX;
    }
    Ok(ScipRange {
        start_line: line,
        start_column: start,
        end_line: line,
        end_column: end,
    })
}

/// Current SCIP `MultiLineRange { start_line = 1; start_character = 2;
/// end_line = 3; end_character = 4; }`.
fn parse_multi_line_range(bytes: &[u8]) -> Result<ScipRange, String> {
    let mut reader = Reader::new(bytes);
    let (mut start_line, mut start_column, mut end_line, mut end_column) =
        (0u32, 0u32, 0u32, u32::MAX);
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        if let FieldVal::Varint(v) = value {
            match field {
                1 => start_line = v as u32,
                2 => start_column = v as u32,
                3 => end_line = v as u32,
                4 => end_column = v as u32,
                _ => {}
            }
        }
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
    let mut deprecated_range: Vec<u32> = Vec::new();
    let mut enclosing_ints: Vec<u32> = Vec::new();
    let mut span = None;
    let mut enclosing_range = None;
    let mut roles: u64 = 0;
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        match (field, value) {
            // Deprecated range = 1: repeated int32 (packed or unpacked).
            (1, FieldVal::Bytes(packed)) => {
                deprecated_range.extend(packed_varints(packed)?);
            }
            (1, FieldVal::Varint(v)) => deprecated_range.push(v as u32),
            // symbol = 2
            (2, FieldVal::Bytes(text)) => {
                symbol = String::from_utf8_lossy(text).into_owned();
            }
            // symbol_roles = 3
            (3, FieldVal::Varint(v)) => roles = v,
            // Legacy/unknown field 4: only treat as a range message when it
            // is length-delimited (real syntax_kind is a varint enum).
            (4, FieldVal::Bytes(range)) => {
                if let Ok(parsed) = parse_range_message(range) {
                    enclosing_range = Some(parsed);
                }
            }
            // enclosing_range = 5: repeated int32.
            (5, FieldVal::Bytes(packed)) => {
                enclosing_ints.extend(packed_varints(packed)?);
            }
            (5, FieldVal::Varint(v)) => enclosing_ints.push(v as u32),
            // single_line_range = 8
            (8, FieldVal::Bytes(range)) => {
                span = Some(parse_single_line_range(range)?);
            }
            // multi_line_range = 9
            (9, FieldVal::Bytes(range)) => {
                span = Some(parse_multi_line_range(range)?);
            }
            _ => {}
        }
    }
    if span.is_none() {
        span = range_from_ints(&deprecated_range);
    }
    if enclosing_range.is_none() {
        enclosing_range = range_from_ints(&enclosing_ints);
    }
    Ok(ScipOccurrence {
        symbol,
        span,
        enclosing_range,
        is_definition: roles & 1 == 1,
    })
}

fn parse_relationship(bytes: &[u8]) -> Result<ScipRelationship, String> {
    let mut reader = Reader::new(bytes);
    let mut relationship = ScipRelationship::default();
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        match (field, value) {
            (1, FieldVal::Bytes(text)) => {
                relationship.symbol = String::from_utf8_lossy(text).into_owned();
            }
            (2, FieldVal::Varint(v)) => relationship.is_reference = v != 0,
            (3, FieldVal::Varint(v)) => relationship.is_implementation = v != 0,
            (4, FieldVal::Varint(v)) => relationship.is_type_definition = v != 0,
            (5, FieldVal::Varint(v)) => relationship.is_definition = v != 0,
            _ => {}
        }
    }
    Ok(relationship)
}

fn parse_symbol_info(bytes: &[u8]) -> Result<ScipSymbolInfo, String> {
    let mut reader = Reader::new(bytes);
    let mut info = ScipSymbolInfo::default();
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        match (field, value) {
            (1, FieldVal::Bytes(text)) => {
                info.symbol = String::from_utf8_lossy(text).into_owned();
            }
            (4, FieldVal::Bytes(relationship)) => {
                info.relationships.push(parse_relationship(relationship)?);
            }
            _ => {}
        }
    }
    Ok(info)
}

fn parse_document(bytes: &[u8]) -> Result<ScipDocument, String> {
    let mut reader = Reader::new(bytes);
    let mut relative_path = String::new();
    let mut language = String::new();
    let mut occurrences = Vec::new();
    let mut symbols = Vec::new();
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        match (field, value) {
            // Document.relative_path = 1
            (1, FieldVal::Bytes(text)) => {
                relative_path = String::from_utf8_lossy(text).into_owned();
            }
            // Document.occurrences = 2
            (2, FieldVal::Bytes(occurrence)) => {
                occurrences.push(parse_occurrence(occurrence)?);
            }
            // Document.symbols = 3
            (3, FieldVal::Bytes(symbol)) => {
                symbols.push(parse_symbol_info(symbol)?);
            }
            // Document.language = 4
            (4, FieldVal::Bytes(text)) => {
                language = String::from_utf8_lossy(text).into_owned();
            }
            _ => {}
        }
    }
    Ok(ScipDocument {
        relative_path,
        language,
        occurrences,
        symbols,
    })
}

/// Decode one SCIP index artifact. Unknown fields are skipped;
/// truncated or structurally invalid input is a loud `Err`.
pub fn decode_index(bytes: &[u8]) -> Result<ScipIndex, String> {
    let mut reader = Reader::new(bytes);
    let mut index = ScipIndex::default();
    while let Some((field, value)) = reader.next_field(bytes.len())? {
        // Index.documents = 2; metadata = 1 and external_symbols = 3 are skipped.
        if field == 2
            && let FieldVal::Bytes(document) = value
        {
            index.documents.push(parse_document(document)?);
        }
    }
    Ok(index)
}

/// Parse a global SCIP symbol header
/// `<scheme> <manager> <package-name> <version> <descriptors>`.
/// Returns `None` for `local N` symbols and malformed headers.
#[must_use]
pub fn parse_scip_symbol(symbol: &str) -> Option<ScipSymbolParts> {
    if symbol.is_empty() || symbol.starts_with("local ") {
        return None;
    }
    let mut tokens = Vec::with_capacity(4);
    let mut index = 0usize;
    for _ in 0..4 {
        let next = symbol[index..].find(' ')?;
        tokens.push(symbol[index..index + next].to_string());
        index += next + 1;
    }
    let descriptor = symbol[index..].to_string();
    if descriptor.is_empty() {
        return None;
    }
    let scheme = tokens[0].clone();
    let manager = tokens[1].clone();
    let package_name = tokens[2].clone();
    let version = tokens[3].clone();
    let placeholder = package_name.is_empty() || package_name == ".";
    Some(ScipSymbolParts {
        symbol_norm: format!("{scheme} {manager} {package_name} . {descriptor}"),
        package_norm: (!placeholder).then(|| format!("{scheme} {manager} {package_name}")),
        scheme,
        manager,
        package_name,
        version,
        descriptor,
    })
}

/// Descriptor names in a SCIP descriptor suffix, in outer-to-inner order.
fn descriptor_names(descriptor: &str) -> Vec<String> {
    let mut names = Vec::new();
    let bytes = descriptor.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() {
        // Skip overload/type-parameter disambiguator blocks such as
        // `(+2)` or `[T]`; they are metadata, never the symbol name.
        if matches!(bytes[index], b'(' | b'[' | b'{') {
            let mut stack = vec![match bytes[index] {
                b'(' => b')',
                b'[' => b']',
                _ => b'}',
            }];
            index += 1;
            while index < bytes.len() && !stack.is_empty() {
                match bytes[index] {
                    b'(' => stack.push(b')'),
                    b'[' => stack.push(b']'),
                    b'{' => stack.push(b'}'),
                    byte if stack.last() == Some(&byte) => {
                        stack.pop();
                    }
                    _ => {}
                }
                index += 1;
            }
            continue;
        }
        // Skip whitespace and stray suffix markers from an empty segment.
        while index < bytes.len()
            && (bytes[index].is_ascii_whitespace()
                || matches!(bytes[index], b'/' | b'#' | b'.' | b':' | b')' | b']' | b'}'))
        {
            index += 1;
        }
        if index >= bytes.len() {
            break;
        }
        let name = if bytes[index] == b'`' {
            let start = index + 1;
            match descriptor[start..].find('`') {
                Some(rel) => {
                    let end = start + rel;
                    index = end + 1;
                    descriptor[start..end].to_string()
                }
                None => break,
            }
        } else {
            let start = index;
            while index < bytes.len()
                && !matches!(
                    bytes[index],
                    b'/' | b'#' | b'.' | b':' | b'(' | b')' | b'[' | b']' | b'{' | b'}' | b' '
                )
            {
                index += 1;
            }
            descriptor[start..index].to_string()
        };
        let cleaned: String = name
            .chars()
            .filter(|ch| ch.is_alphanumeric() || *ch == '_' || *ch == '$')
            .collect();
        if !cleaned.is_empty() {
            names.push(cleaned);
        }
    }
    names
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

/// Human name from a SCIP symbol string: the last descriptor token,
/// stripped of call/index suffixes (e.g. `foo().` -> `foo`).
#[must_use]
pub fn symbol_short_name(symbol: &str) -> Option<String> {
    if let Some(parts) = parse_scip_symbol(symbol)
        && let Some(name) = descriptor_names(&parts.descriptor).pop()
    {
        return Some(name);
    }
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

    fn packed_range(start_line: u64, start_col: u64, end_line: u64, end_col: u64) -> Vec<u8> {
        let mut packed = Vec::new();
        for value in [start_line, start_col, end_line, end_col] {
            packed.extend(varint(value));
        }
        field_bytes(1, &packed)
    }

    fn occurrence_bytes(symbol: &str, range: &[u8], roles: u64) -> Vec<u8> {
        let mut out = range.to_vec();
        out.extend(field_bytes(2, symbol.as_bytes()));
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
            &packed_range(2, 4, 2, 9),
            1,
        );
        let reference = occurrence_bytes(
            "scip-rust crate demo 0.1.0 src/a.rs#foo().",
            &packed_range(5, 8, 5, 11),
            0,
        );
        let mut document = document_bytes("src/a.rs", &[definition]);
        document.extend(field_bytes(4, b"rust"));
        let mut index = field_bytes(2, &document);
        let mut other = document_bytes("src/b.rs", &[reference]);
        other.extend(field_bytes(4, b"rust"));
        index.extend(field_bytes(2, &other));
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
    fn decodes_single_and_multi_line_ranges() {
        let mut single = field_bytes(8, &{
            let mut range = field_varint(1, 3);
            range.extend(field_varint(2, 5));
            range.extend(field_varint(3, 11));
            range
        });
        single.extend(field_bytes(2, b"foo"));
        let mut multi = field_bytes(9, &{
            let mut range = field_varint(1, 10);
            range.extend(field_varint(2, 2));
            range.extend(field_varint(3, 14));
            range.extend(field_varint(4, 8));
            range
        });
        multi.extend(field_bytes(2, b"bar"));
        let doc = document_bytes("src/a.rs", &[single, multi]);
        let index = decode_index(&field_bytes(2, &doc)).expect("decodes");
        let single = index.documents[0].occurrences[0].span.expect("single");
        assert_eq!(
            (
                single.start_line,
                single.start_column,
                single.end_line,
                single.end_column
            ),
            (3, 5, 3, 11)
        );
        let multi = index.documents[0].occurrences[1].span.expect("multi");
        assert_eq!(
            (
                multi.start_line,
                multi.start_column,
                multi.end_line,
                multi.end_column
            ),
            (10, 2, 14, 8)
        );
    }

    #[test]
    fn decodes_symbol_information_relationships() {
        let mut relationship = field_bytes(1, b"scip-rust crate demo 0.1.0 src/a.rs#Widget#");
        relationship.extend(field_varint(3, 1));
        let mut info = field_bytes(1, b"scip-rust crate demo 0.1.0 src/a.rs#Button#");
        info.extend(field_bytes(4, &relationship));
        let mut doc = document_bytes("src/a.rs", &[]);
        doc.extend(field_bytes(3, &info));
        let index = decode_index(&field_bytes(2, &doc)).expect("decodes");
        assert_eq!(index.documents[0].symbols.len(), 1);
        let info = &index.documents[0].symbols[0];
        assert_eq!(symbol_short_name(&info.symbol).as_deref(), Some("Button"));
        assert_eq!(info.relationships.len(), 1);
        assert!(info.relationships[0].is_implementation);
    }

    #[test]
    fn parses_global_symbol_headers() {
        let parts = parse_scip_symbol("scip-rust crate demo 0.1.0 src/a.rs#foo().")
            .expect("global symbol parses");
        assert_eq!(parts.scheme, "scip-rust");
        assert_eq!(parts.manager, "crate");
        assert_eq!(parts.package_name, "demo");
        assert_eq!(parts.version, "0.1.0");
        assert_eq!(parts.descriptor, "src/a.rs#foo().");
        assert_eq!(parts.symbol_norm, "scip-rust crate demo . src/a.rs#foo().");
        assert_eq!(parts.package_norm.as_deref(), Some("scip-rust crate demo"));
        assert!(parse_scip_symbol("local 42").is_none());
        assert!(parse_scip_symbol("too few").is_none());
    }

    #[test]
    fn malformed_inputs_fail_loudly() {
        assert!(decode_index(&[0xff, 0xff]).is_err());
        assert!(decode_index(&field_bytes(2, &[0x08])).is_err());
        assert!(decode_index(&[0x0b]).is_err());
    }

    #[test]
    fn overloaded_generic_and_qualified_symbols_map_conservatively() {
        let overload = "scip-rust crate demo 0.1.0 src/a.rs#Widget#make(+2).";
        let parts = parse_scip_symbol(overload).expect("overload header parses");
        assert_eq!(
            parts.symbol_norm,
            "scip-rust crate demo . src/a.rs#Widget#make(+2)."
        );
        assert_eq!(symbol_short_name(overload).as_deref(), Some("make"));
        let record = ScipRecord::new(
            overload,
            "src/a.rs",
            ScipRecordKind::Definition,
            Some(7),
            None,
            None,
            None,
            Some(ScipRange {
                start_line: 3,
                start_column: 4,
                end_line: 3,
                end_column: 8,
            }),
            "rust",
            "hash",
        );
        assert_eq!(record.symbol, overload);
        assert!(record.symbol_norm.contains(". src/a.rs#Widget#make(+2)."));
        assert_eq!(record.package_norm.as_deref(), Some("scip-rust crate demo"));
        assert_eq!(record.occurrence_line, 3);
        assert!(!record.external);
        let local = ScipRecord::new(
            "local 42",
            "src/a.rs",
            ScipRecordKind::Reference,
            None,
            None,
            None,
            None,
            None,
            "rust",
            "hash",
        );
        assert_eq!(local.symbol_norm, "local 42");
        assert!(local.external);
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
        assert_eq!(
            symbol_short_name("scip-rust crate demo 0.1.0 src/a.rs#Widget#").as_deref(),
            Some("Widget")
        );
        assert_eq!(symbol_short_name("").as_deref(), None);
    }
}
