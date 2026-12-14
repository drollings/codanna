// Gateway for CLI-related integration tests

#[path = "cli/common.rs"]
mod common;

#[path = "cli/test_plugin_commands.rs"]
mod test_plugin_commands;

#[path = "cli/test_mcp_index_info_remote_status.rs"]
mod test_mcp_index_info_remote_status;

#[path = "cli/test_mcp_exit_code_matrix.rs"]
mod test_mcp_exit_code_matrix;

#[path = "cli/test_mcp_line_convention.rs"]
mod test_mcp_line_convention;

#[path = "cli/test_mcp_call_metadata_matrix.rs"]
mod test_mcp_call_metadata_matrix;

#[path = "cli/test_emission_version_gate.rs"]
mod test_emission_version_gate;

#[path = "cli/test_file_path_portable.rs"]
mod test_file_path_portable;

#[path = "cli/test_index_seed_ownership.rs"]
mod test_index_seed_ownership;

#[path = "cli/test_index_force_invalid_path.rs"]
mod test_index_force_invalid_path;

#[path = "cli/test_index_dangling_relative_import.rs"]
mod test_index_dangling_relative_import;

#[path = "cli/test_serve_stdio_dual_generation.rs"]
mod test_serve_stdio_dual_generation;

#[path = "cli/test_serve_http_sessionless.rs"]
mod test_serve_http_sessionless;

#[path = "cli/test_serve_https_mode.rs"]
mod test_serve_https_mode;

#[path = "cli/test_serve_watch_reload_persists_roots.rs"]
mod test_serve_watch_reload_persists_roots;

#[path = "cli/test_serve_watch_stack.rs"]
mod test_serve_watch_stack;

#[path = "cli/test_mcp_test_client_generation.rs"]
mod test_mcp_test_client_generation;

#[path = "cli/test_version_stamp.rs"]
mod test_version_stamp;

/// `--help` lists every subcommand (hand-rolled string must not drift).
#[path = "cli/test_fix_unindexed_skipped.rs"]
mod test_fix_unindexed_skipped;

#[path = "cli/test_help_lists_all_subcommands.rs"]
mod test_help_lists_all_subcommands;

/// `codanna dump` envelope stream and stale gate
#[path = "cli/test_dump.rs"]
mod test_dump;

#[path = "cli/test_config_parse_failure_exit_code.rs"]
mod test_config_parse_failure_exit_code;

#[path = "cli/test_search_documents_readonly.rs"]
mod test_search_documents_readonly;

#[path = "cli/test_config_env_surface.rs"]
mod test_config_env_surface;

#[path = "cli/test_config_stack_defaults.rs"]
mod test_config_stack_defaults;

#[path = "cli/test_config_defaults_agreement.rs"]
mod test_config_defaults_agreement;

#[path = "cli/test_explain_vectors_gate.rs"]
mod test_explain_vectors_gate;

#[path = "cli/test_explain_index_activity.rs"]
mod test_explain_index_activity;

#[path = "cli/test_text_json_parity.rs"]
mod test_text_json_parity;
