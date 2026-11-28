//! Embedding resolution precedence plus the geometry gate.

use codanna::config::{ModelsConfig, Settings};
use codanna::semantic::{
    EmbeddingSource, SemanticMetadata, check_compatible, resolve_embedding_source,
    validate_remote_base,
};
use std::sync::Mutex;

static SERIAL: Mutex<()> = Mutex::new(());
fn lock() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn clear_env() {
    for key in ["CODANNA_EMBED_URL", "CODANNA_EMBED_MODEL", "CODANNA_EMBED_DIM"] {
        unsafe { std::env::remove_var(key) };
    }
}

fn stamp_remote() -> SemanticMetadata {
    SemanticMetadata::new_remote("embed-x".to_string(), 512, 10)
}

fn stamp_local() -> SemanticMetadata {
    SemanticMetadata::new("AllMiniLML6V2".to_string(), 384, 10)
}

#[test]
fn resolution_precedence_explicit_stamp_env_default() {
    let _g = lock();
    clear_env();
    // Built-in default: local pool, current model.
    let settings = Settings::default();
    assert_eq!(
        resolve_embedding_source(&settings, None).unwrap(),
        EmbeddingSource::Local { model: "AllMiniLML6V2".to_string() }
    );
    // Env and file keys resolve remote when nothing pins geometry.
    unsafe { std::env::set_var("CODANNA_EMBED_URL", "http://127.0.0.1:8100") };
    unsafe { std::env::set_var("CODANNA_EMBED_MODEL", "env-model") };
    let remote = resolve_embedding_source(&settings, None).unwrap();
    assert_eq!(
        remote,
        EmbeddingSource::Remote {
            base_url: "http://127.0.0.1:8100".to_string(),
            model: "env-model".to_string(),
            dim: None,
        }
    );
    // The existing stamp pins geometry above env: model and dim stay put.
    let stamped = resolve_embedding_source(&settings, Some(&stamp_remote())).unwrap();
    assert_eq!(
        stamped,
        EmbeddingSource::Remote {
            base_url: "http://127.0.0.1:8100".to_string(),
            model: "embed-x".to_string(),
            dim: Some(512),
        }
    );
    // The explicit table wins over the stamp.
    let mut explicit = Settings::default();
    explicit.models.embedding.enabled = true;
    explicit.models.embedding.base_url = "http://127.0.0.1:8200".to_string();
    explicit.models.embedding.model = "table-model".to_string();
    let won = resolve_embedding_source(&explicit, Some(&stamp_remote())).unwrap();
    assert_eq!(
        won,
        EmbeddingSource::Remote {
            base_url: "http://127.0.0.1:8200".to_string(),
            model: "table-model".to_string(),
            dim: None,
        }
    );
    // Explicit disabled selects local even with a remote env set.
    explicit.models.embedding.enabled = false;
    let local = resolve_embedding_source(&explicit, Some(&stamp_remote())).unwrap();
    assert!(!local.is_remote());
    clear_env();
}

#[test]
fn legacy_file_keys_resolve_remote() {
    let _g = lock();
    clear_env();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.toml");
    std::fs::write(
        &path,
        "[semantic_search]\nremote_url = \"http://127.0.0.1:8300\"\nremote_model = \"file-model\"\nremote_dim = 256\n",
    )
    .unwrap();
    let settings = Settings::load_from(&path).unwrap();
    assert_eq!(
        resolve_embedding_source(&settings, None).unwrap(),
        EmbeddingSource::Remote {
            base_url: "http://127.0.0.1:8300".to_string(),
            model: "file-model".to_string(),
            dim: Some(256),
        }
    );
    // The same values spelled under [models.embedding] resolve identically.
    let modern = dir.path().join("modern.toml");
    std::fs::write(
        &modern,
        "[models.embedding]\nenabled = true\nbase_url = \"http://127.0.0.1:8300\"\nmodel = \"file-model\"\n[semantic_search]\nremote_dim = 256\n",
    )
    .unwrap();
    let modern = Settings::load_from(&modern).unwrap();
    assert_eq!(
        resolve_embedding_source(&modern, None).unwrap(),
        resolve_embedding_source(&settings, None).unwrap()
    );
    clear_env();
}

#[test]
fn compatibility_gate_matches_geometry_not_names() {
    let _g = lock();
    clear_env();
    let stamp = stamp_remote();
    // Exact identity opens.
    let same = EmbeddingSource::Remote {
        base_url: "http://127.0.0.1:9".to_string(),
        model: "embed-x".to_string(),
        dim: Some(512),
    };
    assert!(check_compatible(&same, &stamp, 512).is_ok());
    // Same dimensions, different model: names lie, the gate refuses.
    let renamed = EmbeddingSource::Remote {
        base_url: "http://127.0.0.1:9".to_string(),
        model: "embed-y".to_string(),
        dim: Some(512),
    };
    let err = check_compatible(&renamed, &stamp, 512).expect_err("model drift refuses");
    let msg = err.to_string();
    assert!(msg.contains("embed-x") && msg.contains("embed-y"), "{msg}");
    assert!(msg.contains("--force"), "names the fix: {msg}");
    // Dimension drift refuses through the existing mismatch shape.
    let redim = EmbeddingSource::Remote {
        base_url: "http://127.0.0.1:9".to_string(),
        model: "embed-x".to_string(),
        dim: Some(256),
    };
    let err = check_compatible(&redim, &stamp, 256).expect_err("dim drift refuses");
    assert!(err.to_string().contains("--force"));
    // Kind drift refuses instead of warning into mixed geometry.
    let local = EmbeddingSource::Local { model: "embed-x".to_string() };
    let err = check_compatible(&local, &stamp, 512).expect_err("kind drift refuses");
    assert!(err.to_string().contains("--force"));
    clear_env();
}

#[test]
fn remote_url_validation_pins() {
    let _g = lock();
    assert!(validate_remote_base("http://127.0.0.1:8100").is_ok());
    assert!(validate_remote_base("http://localhost:8100").is_ok());
    assert!(validate_remote_base("https://embed.example.com").is_ok());
    let err = validate_remote_base("http://192.168.1.10:8100").expect_err("LAN plaintext refuses");
    assert!(err.contains("loopback or https"), "{err}");
    assert!(validate_remote_base("").is_err());
    assert!(validate_remote_base("ftp://127.0.0.1/x").is_err());
}

#[test]
fn local_default_serves_current_behavior() {
    let _g = lock();
    clear_env();
    let settings = Settings::default();
    assert!(!ModelsConfig::default().embedding.enabled);
    let source = resolve_embedding_source(&settings, Some(&stamp_local())).unwrap();
    assert_eq!(
        source,
        EmbeddingSource::Local { model: "AllMiniLML6V2".to_string() }
    );
    let status = codanna::indexing::facade::format_semantic_status(&settings, Some(&stamp_local()));
    assert!(status.contains("AllMiniLML6V2"), "{status}");
    assert!(!status.contains("remote"), "{status}");
    clear_env();
}
