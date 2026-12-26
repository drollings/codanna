//! Benchmark command - parser performance testing.

use std::path::PathBuf;
use std::time::Instant;

use crate::display::tables::create_benchmark_table;
use crate::display::theme::Theme;
use crate::parsing::{
    CSharpParser, GoParser, LanguageParser, LuaParser, PhpParser, PythonParser, RustParser,
    TypeScriptParser,
};
use crate::types::{FileId, SymbolCounter};
use console::style;

/// Resolve and validate the configured decision backend kind for reports.
fn report_decision_kind(
    config: &crate::config::Settings,
    backend_override: Option<&str>,
) -> &'static str {
    use crate::decision::decision_selection;

    let decision = &config.models.decision;
    if let Err(e) = decision.validate() {
        eprintln!("decision config invalid: {e}");
        std::process::exit(2);
    }
    if !decision.enabled {
        eprintln!("decision gate is disabled; enable [models.decision] to calibrate");
        std::process::exit(2);
    }
    let label = backend_override
        .or(Some(decision.backend.as_str()))
        .unwrap_or("auto");
    let selected = match label {
        "local" => Some("local"),
        "remote" => Some("remote"),
        _ => decision_selection(config),
    };
    match selected {
        Some(kind) => kind,
        None => {
            eprintln!("decision gate enabled but no backend configured");
            std::process::exit(2);
        }
    }
}

/// Run the decision relevance calibration report over frozen goldens.
pub fn run_decision_report(
    config: &crate::config::Settings,
    backend_override: Option<&str>,
    by_spec: bool,
    promote: bool,
) {
    use crate::decision::{
        DecisionPoint, backend_for_selection_with_spec, load_goldens, probe_canary, run_report,
    };

    let decision = &config.models.decision;
    let kind = report_decision_kind(config, backend_override);
    let goldens = match load_goldens() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("decision goldens invalid: {e}");
            std::process::exit(2);
        }
    };
    let spec = DecisionPoint::RecallRelevance.spec(config);
    let backend = match backend_for_selection_with_spec(kind, config, &spec) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("decision client build failed: {e}");
            std::process::exit(2);
        }
    };
    let report = run_report(
        &goldens,
        backend.as_backend(),
        backend.kind(),
        &decision.model,
    );
    // Canary probes the native endpoint; the local leg has no HTTP
    // surface, so a local report records unavailability, never green.
    let canary = match backend.kind() {
        "remote" => probe_canary(&decision.base_url, &decision.model, decision.timeout_ms),
        _ => crate::decision::CanaryOutcome {
            green: false,
            drifts: vec!["canary unavailable for local leg".to_string()],
        },
    };
    if by_spec {
        let split = report.spec_split();
        let value = serde_json::to_value(&report).unwrap_or(serde_json::Value::Null);
        let canary_value = serde_json::to_value(&canary).unwrap_or(serde_json::Value::Null);
        println!(
            "{}",
            serde_json::json!({"report": value, "by_spec": split, "canary": canary_value})
        );
    } else {
        println!("{}", report.stable_json());
    }
    eprintln!(
        "decision-report backend={} judged={}/{} bars_met={} canary_green={} latency_ms={}<{}>",
        report.backend,
        report.judged,
        report.attempted,
        report.bars_met,
        canary.green,
        report.latency_ms,
        if report.postmortem.is_empty() {
            "selected"
        } else {
            &report.postmortem
        }
    );
    if promote {
        match try_promote(config, &report, &canary, goldens.version) {
            Ok(path) => eprintln!("decision-report promoted: {}", path.display()),
            Err(e) => {
                eprintln!("decision-report not promoted: {e}");
                std::process::exit(2);
            }
        }
    }
}

/// Run the recall.rerank choice calibration report over the frozen battery.
pub fn run_choice_calibration_report(
    config: &crate::config::Settings,
    backend_override: Option<&str>,
    by_spec: bool,
    promote: bool,
) {
    use crate::decision::{
        DecisionPoint, backend_for_selection_with_spec, load_choice_goldens, probe_canary,
        run_choice_report,
    };

    let decision = &config.models.decision;
    let kind = report_decision_kind(config, backend_override);
    let goldens = match load_choice_goldens() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("choice battery invalid: {e}");
            std::process::exit(2);
        }
    };
    let point = DecisionPoint::RecallRerank;
    let spec = point.spec(config);
    let backend = match backend_for_selection_with_spec(kind, config, &spec) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("decision client build failed: {e}");
            std::process::exit(2);
        }
    };
    let report = run_choice_report(&goldens, &backend, config, backend.kind(), &decision.model);
    let canary = match backend.kind() {
        "remote" => probe_canary(&decision.base_url, &decision.model, decision.timeout_ms),
        _ => crate::decision::CanaryOutcome {
            green: false,
            drifts: vec!["canary unavailable for local leg".to_string()],
        },
    };
    if by_spec {
        let value = serde_json::to_value(&report).unwrap_or(serde_json::Value::Null);
        let canary_value = serde_json::to_value(&canary).unwrap_or(serde_json::Value::Null);
        println!(
            "{}",
            serde_json::json!({"report": value, "canary": canary_value})
        );
    } else {
        println!("{}", report.stable_json());
    }
    eprintln!(
        "choice-report backend={} model={} judged={}/{} bars_met={} canary_green={} latency_ms={}<{}>",
        report.backend,
        report.model,
        report.judged,
        report.cases,
        report.bars_met,
        canary.green,
        report.latency_ms,
        if report.postmortem.is_empty() {
            "selected"
        } else {
            &report.postmortem
        }
    );
    if promote {
        match try_promote_choice(config, &report, &canary) {
            Ok(path) => eprintln!("choice-report promoted: {}", path.display()),
            Err(e) => {
                eprintln!("choice-report not promoted: {e}");
                std::process::exit(2);
            }
        }
    }
}

/// Write an earned choice point beside the index; fail closed otherwise.
fn try_promote_choice(
    config: &crate::config::Settings,
    report: &crate::decision::ChoiceCalibrationReport,
    canary: &crate::decision::CanaryOutcome,
) -> Result<std::path::PathBuf, String> {
    use crate::decision::{DecisionPoint, fingerprint_for, promote_choice_entry, registry_path};
    use fluent_decision::decision::CalibrationRegistry;
    let entry = promote_choice_entry(
        DecisionPoint::RecallRerank,
        report,
        &fingerprint_for(&report.model),
        canary,
    )?;
    let path = registry_path(config);
    let mut registry = if path.exists() {
        CalibrationRegistry::load(&path)?
    } else {
        CalibrationRegistry::empty()
    };
    registry.upsert(entry);
    registry
        .save(&path)
        .map_err(|e| format!("registry save failed: {e}"))?;
    Ok(path)
}

/// Write the earned entry beside the index; unmet bars or a red canary
/// fail closed with a reason and write nothing.
fn try_promote(
    config: &crate::config::Settings,
    report: &crate::decision::CalibrationReport,
    canary: &crate::decision::CanaryOutcome,
    goldens_version: u32,
) -> Result<std::path::PathBuf, String> {
    use crate::decision::{fingerprint_for, promote_entry, registry_path};
    use fluent_decision::decision::CalibrationRegistry;
    let entry = promote_entry(
        report,
        &fingerprint_for(&report.model),
        canary,
        goldens_version,
    )?;
    let path = registry_path(config);
    let mut registry = if path.exists() {
        CalibrationRegistry::load(&path)?
    } else {
        CalibrationRegistry::empty()
    };
    registry.upsert(entry);
    registry
        .save(&path)
        .map_err(|e| format!("registry save failed: {e}"))?;
    Ok(path)
}

/// Probe the chat transport: handshake against the configured endpoint.
/// Redaction and caps apply exactly as a real send; the audit carries
/// metadata only. Fails loud when chat is unconfigured or unreachable.
pub fn run_chat_probe(config: &crate::config::Settings) {
    use crate::decision::ChatClient;
    use fluent_llm::ChatMessage;

    let Some(client) = ChatClient::for_settings(config) else {
        eprintln!("chat transport is not configured; enable [models.chat] to probe");
        std::process::exit(2);
    };
    let probe = vec![ChatMessage {
        role: "user".to_string(),
        content: "ping".to_string(),
    }];
    match client.send(&probe) {
        Ok((reply, audit)) => {
            println!(
                "{}",
                serde_json::json!({
                    "ok": true,
                    "model": audit.model,
                    "host": audit.host,
                    "redacted": audit.redacted,
                    "reply_chars": reply.chars().count(),
                })
            );
            eprintln!(
                "chat-probe ok model={} host={} sent_chars={}",
                audit.model, audit.host, audit.sent_chars
            );
        }
        Err(e) => {
            eprintln!("chat-probe failed: {e}");
            std::process::exit(2);
        }
    }
}
/// Run the recall calibration report over frozen NL goldens.
pub fn run_recall_report() {
    use crate::query::{load_goldens, run_recall_sweep};

    let goldens = match load_goldens() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("recall goldens invalid: {e}");
            std::process::exit(2);
        }
    };
    let report = run_recall_sweep(&goldens);
    println!("{}", report.stable_json());
    eprintln!(
        "recall-report judged={}/{} bars_met={} latency_ms={}<{}>",
        report.judged,
        report.attempted,
        report.bars_met,
        report.latency_ms,
        if report.postmortem.is_empty() {
            "selected"
        } else {
            &report.postmortem
        }
    );
}

/// Run parser performance benchmarks
pub fn run(language: &str, custom_file: Option<PathBuf>) {
    // Print styled header
    if Theme::should_disable_colors() {
        println!("\n=== Codanna Parser Benchmarks ===\n");
    } else {
        println!(
            "\n{}\n",
            style("=== Codanna Parser Benchmarks ===").cyan().bold()
        );
    }

    match language.to_lowercase().as_str() {
        "rust" => benchmark_rust_parser(custom_file),
        "python" => benchmark_python_parser(custom_file),
        "php" => benchmark_php_parser(custom_file),
        "typescript" | "ts" => benchmark_typescript_parser(custom_file),
        "go" => benchmark_go_parser(custom_file),
        "lua" => benchmark_lua_parser(custom_file),
        "csharp" | "c#" | "cs" => benchmark_csharp_parser(custom_file),
        "all" => {
            benchmark_csharp_parser(None);
            println!();
            benchmark_go_parser(None);
            println!();
            benchmark_lua_parser(None);
            println!();
            benchmark_php_parser(None);
            println!();
            benchmark_python_parser(None);
            println!();
            benchmark_rust_parser(None);
            println!();
            benchmark_typescript_parser(None);
        }
        _ => {
            eprintln!("Unknown language: {language}");
            eprintln!("Available languages: csharp, go, lua, php, python, rust, typescript, all");
            std::process::exit(1);
        }
    }

    // Print target info with styling
    if Theme::should_disable_colors() {
        println!("\nTarget: >10,000 symbols/second");
    } else {
        println!(
            "\n{}: {}",
            style("Target").dim(),
            style(">10,000 symbols/second").dim()
        );
    }
}

fn benchmark_rust_parser(custom_file: Option<PathBuf>) {
    let (code, file_path) = if let Some(path) = custom_file {
        let content = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("Failed to read {}: {e}", path.display());
            std::process::exit(1);
        });
        (content, Some(path))
    } else {
        (generate_rust_benchmark_code(), None)
    };

    let mut parser = RustParser::new().expect("Failed to create Rust parser");
    benchmark_parser("Rust", &mut parser, &code, file_path);
}

fn benchmark_python_parser(custom_file: Option<PathBuf>) {
    let (code, file_path) = if let Some(path) = custom_file {
        let content = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("Failed to read {}: {e}", path.display());
            std::process::exit(1);
        });
        (content, Some(path))
    } else if std::path::Path::new("tests/python_comprehensive_features.py").exists() {
        match std::fs::read_to_string("tests/python_comprehensive_features.py") {
            Ok(content) => (content, None),
            Err(e) => {
                eprintln!("Warning: Failed to read test file: {e}");
                eprintln!("Generating benchmark code instead...");
                (generate_python_benchmark_code(), None)
            }
        }
    } else {
        (generate_python_benchmark_code(), None)
    };

    let mut parser = PythonParser::new().expect("Failed to create Python parser");
    benchmark_parser("Python", &mut parser, &code, file_path);
}

fn benchmark_php_parser(custom_file: Option<PathBuf>) {
    let (code, file_path) = if let Some(path) = custom_file {
        let content = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("Failed to read {}: {e}", path.display());
            std::process::exit(1);
        });
        (content, Some(path))
    } else {
        (generate_php_benchmark_code(), None)
    };

    let mut parser = PhpParser::new().expect("Failed to create PHP parser");
    benchmark_parser("PHP", &mut parser, &code, file_path);
}

fn benchmark_typescript_parser(custom_file: Option<PathBuf>) {
    let (code, file_path) = if let Some(path) = custom_file {
        let content = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("Failed to read {}: {e}", path.display());
            std::process::exit(1);
        });
        (content, Some(path))
    } else {
        (generate_typescript_benchmark_code(), None)
    };

    let mut parser = TypeScriptParser::new().expect("Failed to create TypeScript parser");
    benchmark_parser("TypeScript", &mut parser, &code, file_path);
}

fn benchmark_go_parser(custom_file: Option<PathBuf>) {
    let (code, file_path) = if let Some(path) = custom_file {
        let content = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("Failed to read {}: {e}", path.display());
            std::process::exit(1);
        });
        (content, Some(path))
    } else {
        (generate_go_benchmark_code(), None)
    };

    let mut parser = GoParser::new().expect("Failed to create Go parser");
    benchmark_parser("Go", &mut parser, &code, file_path);
}

fn benchmark_lua_parser(custom_file: Option<PathBuf>) {
    let (code, file_path) = if let Some(path) = custom_file {
        let content = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("Failed to read {}: {e}", path.display());
            std::process::exit(1);
        });
        (content, Some(path))
    } else {
        (generate_lua_benchmark_code(), None)
    };

    let mut parser = LuaParser::new().expect("Failed to create Lua parser");
    benchmark_parser("Lua", &mut parser, &code, file_path);
}

fn benchmark_csharp_parser(custom_file: Option<PathBuf>) {
    let (code, file_path) = if let Some(path) = custom_file {
        let content = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("Failed to read {}: {e}", path.display());
            std::process::exit(1);
        });
        (content, Some(path))
    } else {
        (generate_csharp_benchmark_code(), None)
    };

    let mut parser = CSharpParser::new().expect("Failed to create C# parser");
    benchmark_parser("C#", &mut parser, &code, file_path);
}

fn benchmark_parser(
    language: &str,
    parser: &mut dyn LanguageParser,
    code: &str,
    file_path: Option<PathBuf>,
) {
    let file_id = FileId::new(1).expect("Failed to create file ID");
    let mut counter = SymbolCounter::new();

    // Warm up
    let _ = parser.parse(code, file_id, &mut counter);

    // Measure parsing performance (average of 3 runs)
    let mut total_duration = std::time::Duration::ZERO;
    let mut symbols_count = 0;

    for _ in 0..3 {
        counter = SymbolCounter::new();
        let start = Instant::now();
        let symbols = parser.parse(code, file_id, &mut counter);
        total_duration += start.elapsed();
        symbols_count = symbols.len();
    }

    let avg_duration = total_duration / 3;
    let rate = symbols_count as f64 / avg_duration.as_secs_f64();

    let table = create_benchmark_table(
        language,
        file_path
            .as_ref()
            .map(|p| p.to_str().unwrap_or("<invalid path>")),
        symbols_count,
        avg_duration,
        rate,
    );

    println!("\n{table}");

    // Verify zero-cost abstractions (silently)
    let calls = parser.find_calls(code);
    if !calls.is_empty() {
        let (caller, _callee, _) = &calls[0];
        let caller_ptr = caller.as_ptr();
        let code_ptr = code.as_ptr();
        let within_bounds =
            caller_ptr >= code_ptr && caller_ptr < unsafe { code_ptr.add(code.len()) };

        if !within_bounds {
            println!("\nWarning: String allocation detected!");
        }
    }
}

fn generate_rust_benchmark_code() -> String {
    let mut code = String::from("//! Rust benchmark file\n\n");

    // Generate 500 functions
    for i in 0..500 {
        code.push_str(&format!(
            r#"/// Function {i} documentation
fn function_{i}(param1: i32, param2: &str) -> bool {{
    let result = param1 * 2;
    result > 0
}}

"#
        ));
    }

    // Generate 50 structs with methods
    for i in 0..50 {
        code.push_str(&format!(
            r#"/// Struct {i} documentation
struct Struct{i} {{
    value: i32,
}}

impl Struct{i} {{
    fn new(value: i32) -> Self {{
        Self {{ value }}
    }}

    fn method_a(&self) -> i32 {{
        self.value * 2
    }}
}}

"#
        ));
    }

    code
}

fn generate_python_benchmark_code() -> String {
    let mut code = String::from("\"\"\"Python benchmark file\"\"\"\n\n");

    // Generate 500 functions
    for i in 0..500 {
        code.push_str(&format!(
            r#"def function_{i}(param1: int, param2: str = 'default') -> bool:
    """Function {i} documentation."""
    result = param1 * 2
    return result > 0

"#
        ));
    }

    // Generate 50 classes
    for i in 0..50 {
        code.push_str(&format!(
            r#"class Class_{i}:
    """Class {i} documentation."""

    def __init__(self, value: int):
        self.value = value

    def method_a(self) -> int:
        return self.value * 2

"#
        ));
    }

    code
}

fn generate_php_benchmark_code() -> String {
    let mut code = String::from("<?php\n/**\n * PHP benchmark file\n */\n\n");

    // Generate 500 functions
    for i in 0..500 {
        code.push_str(&format!(
            r#"/**
 * Function {i} documentation
 */
function function_{i}(int $param1, string $param2 = 'default'): bool {{
    $result = $param1 * 2;
    return $result > 0;
}}

"#
        ));
    }

    // Generate 50 classes with methods
    for i in 0..50 {
        code.push_str(&format!(
            r#"/**
 * Class {i} documentation
 */
class Class_{i} {{
    private int $value;

    public function __construct(int $value) {{
        $this->value = $value;
    }}

    public function methodA(): int {{
        return $this->value * 2;
    }}

    public function methodB(string $param): string {{
        return strtoupper($param);
    }}
}}

"#
        ));
    }

    // Generate 25 interfaces
    for i in 0..25 {
        code.push_str(&format!(
            r#"interface Interface_{i} {{
    public function method_{i}(): void;
}}

"#
        ));
    }

    // Generate 25 traits
    for i in 0..25 {
        code.push_str(&format!(
            r#"trait Trait_{i} {{
    public function traitMethod_{i}(): string {{
        return 'trait_{i}';
    }}
}}

"#
        ));
    }

    code.push_str("?>");
    code
}

fn generate_typescript_benchmark_code() -> String {
    let mut code = String::from("// TypeScript benchmark file\n\n");

    // Generate 500 functions with various TypeScript features
    for i in 0..500 {
        code.push_str(&format!(
            r#"/**
 * Function {i} documentation
 * @param param1 The first parameter
 * @param param2 The second parameter
 * @returns A boolean result
 */
export function function_{i}(param1: number, param2: string = 'default'): boolean {{
    const result = param1 > 0 && param2.length > 0;
    return result;
}}

"#
        ));
    }

    // Generate 50 interfaces
    for i in 0..50 {
        code.push_str(&format!(
            r#"/**
 * Interface {i} for data structure
 */
export interface Interface_{i} {{
    id: number;
    name: string;
    optional?: boolean;
    readonly immutable: string;
    method(param: string): void;
}}

"#
        ));
    }

    // Generate 50 classes with methods
    for i in 0..50 {
        code.push_str(&format!(
            r#"/**
 * Class {i} implementation
 */
export class Class_{i} implements Interface_{i} {{
    public id: number;
    public name: string;
    public optional?: boolean;
    public readonly immutable: string;
    private _internal: number;
    protected _protected: string;

    constructor(id: number, name: string) {{
        this.id = id;
        this.name = name;
        this.immutable = 'fixed';
        this._internal = 0;
        this._protected = 'protected';
    }}

    public method(param: string): void {{
        console.log(param);
    }}

    private privateMethod(): number {{
        return this._internal;
    }}

    protected protectedMethod(): string {{
        return this._protected;
    }}

    static staticMethod(): void {{
        console.log('static');
    }}
}}

"#
        ));
    }

    // Generate 50 type aliases
    for i in 0..50 {
        code.push_str(&format!(
            r#"/**
 * Type alias {i}
 */
export type TypeAlias_{i} = string | number | boolean;

type ComplexType_{i} = {{
    field1: TypeAlias_{i};
    field2: Interface_{i};
    field3: (param: string) => void;
}};

"#
        ));
    }

    // Generate 50 enums
    for i in 0..50 {
        code.push_str(&format!(
            r#"/**
 * Enum {i} definition
 */
export enum Enum_{i} {{
    First = 0,
    Second = 1,
    Third = 'three',
    Fourth = 'four'
}}

"#
        ));
    }

    // Add some arrow functions and const declarations
    for i in 0..50 {
        code.push_str(&format!(
            r#"export const arrowFunction_{i} = (x: number, y: number): number => x + y;

export const constant_{i}: string = 'constant value';

let variable_{i}: number = {i};

"#
        ));
    }

    code
}

fn generate_go_benchmark_code() -> String {
    let mut code =
        String::from("// Go benchmark file\n\npackage bench\n\nimport (\n\t\"fmt\"\n)\n\n");

    // Generate 500 free functions
    for i in 0..500 {
        code.push_str(&format!(
            r#"// Function {i} documentation
func Function_{i}(param1 int, param2 string) bool {{
    result := param1 * 2
    return result > 0 && len(param2) > 0
}}

"#
        ));
    }

    // Generate 50 structs with methods and interface satisfaction
    for i in 0..50 {
        code.push_str(&format!(
            r#"// Struct {i} documentation
type Struct{i} struct {{
    Value int
}}

func NewStruct{i}(v int) *Struct{i} {{
    return &Struct{i}{{Value: v}}
}}

func (s *Struct{i}) MethodA() int {{
    return s.Value * 2
}}

func (s *Struct{i}) Do(param string) int {{
    fmt.Println(param)
    return len(param) + s.Value
}}

"#
        ));
    }

    // Generate 25 interfaces
    for i in 0..25 {
        code.push_str(&format!(
            r#"// Interface {i} documentation
type Interface_{i} interface {{
    Do(param string) int
}}

"#
        ));
    }

    // A small main-like entry to keep parser busy with calls/selectors
    code.push_str(
        r#"// Entry point (not used, just for call patterns)
func main() {
    s := NewStruct0(42)
    _ = s.MethodA()
    _ = s.Do("hello")
    ok := Function_0(1, "x")
    if ok {
        fmt.Println("ok")
    }
}
"#,
    );

    code
}

fn generate_lua_benchmark_code() -> String {
    let mut code = String::from("-- Lua benchmark file\n\nlocal M = {}\n\n");

    // Generate 500 functions
    for i in 0..500 {
        code.push_str(&format!(
            r#"--- Function {i} documentation
--- @param param1 number The first parameter
--- @param param2 string The second parameter
--- @return boolean
function M.function_{i}(param1, param2)
    local result = param1 * 2
    return result > 0 and #param2 > 0
end

"#
        ));
    }

    // Generate 50 "classes" (table-based OOP)
    for i in 0..50 {
        code.push_str(&format!(
            r#"--- Class {i} documentation
local Class{i} = {{}}
Class{i}.__index = Class{i}

function Class{i}:new(value)
    local instance = setmetatable({{}}, self)
    instance.value = value
    return instance
end

function Class{i}:methodA()
    return self.value * 2
end

function Class{i}:methodB(param)
    return string.upper(param)
end

M.Class{i} = Class{i}

"#
        ));
    }

    // Generate 25 local helper functions
    for i in 0..25 {
        code.push_str(&format!(
            r#"local function _helper_{i}(data)
    return data * {i}
end

"#
        ));
    }

    // Generate some module-level variables and constants
    for i in 0..25 {
        code.push_str(&format!(
            r#"local CONSTANT_{i} = {i}
local variable_{i} = "value_{i}"

"#
        ));
    }

    code.push_str("return M\n");
    code
}

fn generate_csharp_benchmark_code() -> String {
    let mut code = String::from(
        "// C# benchmark file\n\nusing System;\nusing System.Collections.Generic;\nusing System.Linq;\n\nnamespace BenchmarkNamespace\n{\n",
    );

    // Generate 500 static classes with methods
    for i in 0..500 {
        code.push_str(&format!(
            r#"    /// <summary>
    /// Static class {i} documentation
    /// </summary>
    public static class StaticClass{i}
    {{
        public static int Method{i}(int param)
        {{
            return param * 2;
        }}

        public static string Process{i}(string input)
        {{
            return input.ToUpper();
        }}
    }}

"#
        ));
    }

    // Generate 50 classes with properties/fields/constructors
    for i in 0..50 {
        code.push_str(&format!(
            r#"    /// <summary>
    /// Class {i} documentation
    /// </summary>
    public class Class{i}
    {{
        private int _value;

        public int Value {{ get; set; }}
        public string Name {{ get; set; }}

        public Class{i}(int value, string name)
        {{
            _value = value;
            Value = value;
            Name = name;
        }}

        public int Calculate()
        {{
            return _value * 2;
        }}

        public void Process(string input)
        {{
            Console.WriteLine(input);
        }}
    }}

"#
        ));
    }

    // Generate 25 interfaces
    for i in 0..25 {
        code.push_str(&format!(
            r#"    /// <summary>
    /// Interface {i} documentation
    /// </summary>
    public interface IInterface{i}
    {{
        void Process(string input);
        int Calculate();
    }}

"#
        ));
    }

    // Program class with Main method
    code.push_str(
        r#"    /// <summary>
    /// Entry point class
    /// </summary>
    class Program
    {
        static void Main(string[] args)
        {
            var obj = new Class0(42, "test");
            var result = obj.Calculate();
            obj.Process("hello");

            var staticResult = StaticClass0.Method0(10);
            var processed = StaticClass0.Process0("world");

            Console.WriteLine($"Result: {result}, Static: {staticResult}, Processed: {processed}");
        }
    }
}
"#,
    );

    code
}
