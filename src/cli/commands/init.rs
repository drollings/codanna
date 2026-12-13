//! Init and Config commands.

use std::path::PathBuf;

use crate::config::Settings;

/// Run init command - create configuration file.
pub fn run_init(force: bool) {
    let config_path = PathBuf::from(".codanna/settings.toml");

    if config_path.exists() && !force {
        eprintln!(
            "Configuration file already exists at: {}",
            config_path.display()
        );
        eprintln!("Use --force to overwrite");
        std::process::exit(1);
    }

    match Settings::init_config_file(force) {
        Ok(path) => {
            println!("Created configuration file at: {}", path.display());
            println!("Edit this file to customize your settings.");
        }
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    }
}

/// Run config command - display current configuration.
///
/// Without `--sources`, prints the effective TOML. With `--sources`, prints
/// the winning layer (`defaults`/`user`/`project`/`env`) per setting plus the
/// shelves consulted — the provenance that makes "same config → same rows"
/// auditable.
pub fn run_config(config: &Settings, sources: bool, loaded: &crate::config::LoadedSettings) {
    if !sources {
        println!("Current Configuration:");
        println!("{}", "=".repeat(50));
        match toml::to_string_pretty(&config.for_display()) {
            Ok(toml_str) => println!("{toml_str}"),
            Err(e) => eprintln!("Error displaying config: {e}"),
        }
        return;
    }

    println!("Effective configuration (winning layer per setting):");
    println!("{}", "=".repeat(50));
    let mut keys: Vec<&String> = loaded.provenance.keys().collect();
    keys.sort();
    let width = keys.iter().map(|k| k.len()).max().unwrap_or(0);
    for key in keys {
        let layer = &loaded.provenance[key];
        println!("{key:width$}  {layer}");
    }

    println!();
    println!("Layers (lowest precedence first):");
    for layer in &loaded.layers {
        let origin = layer
            .path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(built-in)".to_string());
        // A shelf that was never consulted is not an absent file.
        let status = if !layer.consulted {
            "not consulted"
        } else if layer.present {
            "present"
        } else {
            "absent"
        };
        println!("  {:<8} {origin} [{status}]", layer.kind.name());
    }
    if !loaded.stripped_user_keys.is_empty() {
        println!();
        println!("Project-local keys ignored in the user layer:");
        for key in &loaded.stripped_user_keys {
            println!("  - {key}");
        }
    }
    if !loaded.unknown_keys.is_empty() {
        println!();
        println!("Unknown keys (no table claims them):");
        for key in &loaded.unknown_keys {
            println!("  - {key}");
        }
    }
}
