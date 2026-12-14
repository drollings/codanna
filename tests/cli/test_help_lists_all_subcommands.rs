//! `--help` lists every subcommand: the top-level help is a hand-rolled
//! string, so a new `Commands` variant would otherwise ship invisible.
//! The list here mirrors the enum; add new subcommands in both places.

use std::process::Command;

const SUBCOMMANDS: &[&str] = &[
    "init",
    "index",
    "add-dir",
    "remove-dir",
    "list-dirs",
    "retrieve",
    "check",
    "fix",
    "explain",
    "dump",
    "config",
    "serve",
    "mcp-test",
    "mcp",
    "benchmark",
    "parse",
    "plugin",
    "documents",
    "profile",
    "grant-remote-embedding",
];

#[test]
fn help_lists_every_subcommand() {
    let out = Command::new(env!("CARGO_BIN_EXE_codanna"))
        .arg("--help")
        .output()
        .expect("codanna runs");
    assert!(out.status.success(), "--help exits 0");
    let text =
        String::from_utf8(out.stdout).expect("help output is UTF-8");
    for name in SUBCOMMANDS {
        assert!(
            text.lines().any(|line| line
                .split_whitespace()
                .next()
                .is_some_and(|word| word == *name)),
            "subcommand missing from --help: {name}"
        );
    }
}
