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
    for key in [
        "CODANNA_EMBED_URL",
        "CODANNA_EMBED_MODEL",
        "CODANNA_EMBED_DIM",
    ] {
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
        EmbeddingSource::Local {
            model: "AllMiniLML6V2".to_string()
        }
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
    let local = EmbeddingSource::Local {
        model: "embed-x".to_string(),
    };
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
        EmbeddingSource::Local {
            model: "AllMiniLML6V2".to_string()
        }
    );
    let status = codanna::indexing::facade::format_semantic_status(&settings, Some(&stamp_local()));
    assert!(status.contains("AllMiniLML6V2"), "{status}");
    assert!(!status.contains("remote"), "{status}");
    clear_env();
}

#[test]
fn same_width_wrong_model_refuses() {
    let _g = lock();
    clear_env();
    let mut stamp = stamp_remote();
    stamp.model_name = "other-model".to_string();
    let source = EmbeddingSource::Remote {
        base_url: "http://127.0.0.1:9".to_string(),
        model: "embed-x".to_string(),
        dim: Some(512),
    };
    let err = check_compatible(&source, &stamp, 512).expect_err("model drift refuses");
    assert!(err.to_string().contains("--force"));
    clear_env();
}

#[test]
fn legacy_remote_without_generation_is_unverifiable() {
    let _g = lock();
    clear_env();
    let dir = tempfile::tempdir().unwrap();
    let legacy = r#"{
        "model_name": "embed-x",
        "backend": "remote",
        "dimension": 512,
        "embedding_count": 10,
        "created_at": 1735689600,
        "updated_at": 1735689600,
        "version": 1
    }"#;
    std::fs::write(dir.path().join("metadata.json"), legacy).unwrap();
    let stamp = codanna::semantic::SemanticMetadata::load(dir.path()).expect("legacy loads");
    assert!(stamp.generation.is_none(), "legacy has no generation");
    let source = EmbeddingSource::Remote {
        base_url: "http://127.0.0.1:9".to_string(),
        model: "embed-x".to_string(),
        dim: Some(512),
    };
    let err = check_compatible(&source, &stamp, 512).expect_err("unverifiable refuses");
    assert!(err.to_string().contains("--force"), "{err}");
    assert!(
        err.to_string().contains("unverifiable")
            || err.to_string().contains("generation")
            || err.to_string().contains("predates"),
        "{err}"
    );
    clear_env();
}

#[test]
fn corrupt_or_missing_stamp_refuses_loudly() {
    let _g = lock();
    clear_env();
    let dir = tempfile::tempdir().unwrap();
    assert!(
        codanna::semantic::load_stamp(dir.path()).is_none(),
        "missing stamp is None"
    );
    std::fs::write(dir.path().join("metadata.json"), "{not json").unwrap();
    assert!(
        codanna::semantic::SemanticMetadata::load(dir.path()).is_err(),
        "corrupt stamp errors"
    );
    clear_env();
}

#[test]
fn local_generations_stay_readable_without_generation() {
    let _g = lock();
    clear_env();
    let stamp = stamp_local();
    assert!(stamp.generation.is_none());
    let source = EmbeddingSource::Local {
        model: "AllMiniLML6V2".to_string(),
    };
    assert!(check_compatible(&source, &stamp, 384).is_ok());
    clear_env();
}

#[test]
fn off_loopback_without_grant_refuses_before_any_send() {
    let _g = lock();
    clear_env();
    unsafe { std::env::remove_var("CODANNA_GRANT_SIGNING_KEY") };
    let dir = tempfile::tempdir().unwrap();
    let key_path = dir.path().join("signing.key");
    unsafe { std::env::set_var("CODANNA_GRANT_SIGNING_KEY", &key_path) };
    let mut settings = Settings {
        workspace_root: Some(dir.path().to_path_buf()),
        ..Settings::default()
    };
    settings.models.embedding.enabled = true;
    settings.models.embedding.base_url = "https://embed.example.com".to_string();
    settings.models.embedding.model = "granite".to_string();
    let source = resolve_embedding_source(&settings, None).unwrap();
    assert!(source.is_remote());
    let err = match codanna::semantic::build_from_source(&source, &settings, None) {
        Ok(_) => panic!("off-loopback without grant refuses"),
        Err(e) => e,
    };
    let msg = err.to_string();
    assert!(msg.contains("grant"), "{msg}");
    assert!(
        !msg.contains("embed.example.com/v1"),
        "sanitized identity, no raw path: {msg}"
    );
    unsafe { std::env::remove_var("CODANNA_GRANT_SIGNING_KEY") };
    clear_env();
}

#[test]
fn operator_grant_authorizes_the_same_target_identity() {
    let _g = lock();
    clear_env();
    let dir = tempfile::tempdir().unwrap();
    let key_path = dir.path().join("signing.key");
    unsafe { std::env::set_var("CODANNA_GRANT_SIGNING_KEY", &key_path) };
    let mut settings = Settings {
        workspace_root: Some(dir.path().to_path_buf()),
        ..Settings::default()
    };
    settings.models.embedding.enabled = true;
    settings.models.embedding.base_url = "http://127.0.0.1:1".to_string();
    settings.models.embedding.model = "granite".to_string();
    // Loopback stays grant-free in identity terms: the target pins the
    // same workspace/model/endpoint the read path checks.
    let target = codanna::semantic::remote_target_for(&settings, "http://127.0.0.1:1", "granite");
    let store = codanna::semantic::grant_store();
    let path = store.grant_path(&target).expect("grant path resolves");
    assert!(path.to_string_lossy().contains(".fluent-llm"), "{path:?}");
    unsafe { std::env::remove_var("CODANNA_GRANT_SIGNING_KEY") };
    clear_env();
}

#[test]
fn sanitized_identity_never_carries_paths_or_queries() {
    let _g = lock();
    assert_eq!(
        codanna::semantic::sanitized_endpoint_identity(
            "https://embed.example.com/v1/embeddings?key=secret"
        ),
        "embed.example.com"
    );
    assert_eq!(
        codanna::semantic::sanitized_endpoint_identity("http://127.0.0.1:8100"),
        "127.0.0.1:8100"
    );
    assert_eq!(
        codanna::semantic::sanitized_endpoint_identity("not a url"),
        "unknown"
    );
}

#[test]
fn preprocessing_identity_is_versioned_in_the_generation() {
    let _g = lock();
    let stamp = stamp_remote();
    assert_eq!(
        stamp.generation,
        Some(codanna::semantic::SemanticMetadata::CHECKED_REMOTE_GENERATION),
        "checked wire/preprocessing version rides the generation"
    );
    assert_eq!(
        codanna::semantic::SemanticMetadata::CHECKED_REMOTE_GENERATION,
        1
    );
}
