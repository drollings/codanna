//! Argument parsing utilities for Unix-style key:value format

use std::collections::HashMap;

/// Full parse: first positional, any extra positionals, key:value pairs,
/// and the keys whose values arrived quoted (shell-literal quotes mark a
/// value as a string: `max_depth:"2"` must not coerce to a number the way
/// bare `max_depth:2` does). One core so the strict one-shot and the
/// lenient legacy callers cannot disagree on splitting.
pub fn parse_positional_args_full(
    args: &[String],
) -> (
    Option<String>,
    Vec<String>,
    HashMap<String, String>,
    std::collections::HashSet<String>,
) {
    if args.is_empty() {
        return (
            None,
            Vec::new(),
            HashMap::new(),
            std::collections::HashSet::new(),
        );
    }

    let mut params = HashMap::new();
    let mut quoted = std::collections::HashSet::new();
    let mut first_positional = None;
    let mut extras = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let arg = &args[i];

        if let Some((key, value)) = arg.split_once(':') {
            // This is a key:value pair
            let (final_value, was_quoted) = if value.starts_with('"') && !value.ends_with('"') {
                // Opening quote but no closing quote - value was split by shell
                // Reconstruct the full value
                let mut full_value = value.to_string();
                i += 1;

                while i < args.len() {
                    let next_part = &args[i];
                    full_value.push(' ');
                    full_value.push_str(next_part);

                    if next_part.ends_with('"') {
                        // Found the closing quote
                        break;
                    }
                    i += 1;
                }

                // Remove surrounding quotes if present
                if full_value.starts_with('"') && full_value.ends_with('"') {
                    (full_value[1..full_value.len() - 1].to_string(), true)
                } else {
                    (full_value, true)
                }
            } else if value.starts_with('"') && value.ends_with('"') && value.len() > 1 {
                // Complete quoted value - remove quotes
                (value[1..value.len() - 1].to_string(), true)
            } else {
                // No quotes or complete value
                (value.to_string(), false)
            };

            if was_quoted {
                quoted.insert(key.to_string());
            }
            params.insert(key.to_string(), final_value);
        } else if first_positional.is_none() {
            // First non-key:value argument becomes the positional argument
            first_positional = Some(arg.clone());
        } else {
            // Additional positional arguments are collected for the caller
            // to decide: `explain` joins them, every other tool rejects them.
            extras.push(arg.clone());
        }

        i += 1;
    }

    (first_positional, extras, params, quoted)
}

/// Legacy two-tuple shape over the same core: first positional plus
/// key:value pairs. Extra positionals warn here for the older callers;
/// the strict one-shot surface decides for itself via the full form.
pub fn parse_positional_args(args: &[String]) -> (Option<String>, HashMap<String, String>) {
    let (first, extras, params, _) = parse_positional_args_full(args);
    for arg in extras {
        eprintln!("Warning: Ignoring extra positional argument: {arg}");
    }
    (first, params)
}

/// Extract a required string parameter or use positional argument
pub fn get_required_string(
    positional: Option<String>,
    params: &HashMap<String, String>,
    key: &str,
    error_msg: &str,
) -> Result<String, String> {
    positional
        .or_else(|| params.get(key).cloned())
        .ok_or_else(|| error_msg.to_string())
}

/// Extract an optional usize parameter with default
pub fn get_usize_param(params: &HashMap<String, String>, key: &str, default: usize) -> usize {
    params
        .get(key)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default)
}

/// Extract an optional string parameter
pub fn get_string_param(params: &HashMap<String, String>, key: &str) -> Option<String> {
    params.get(key).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_positional() {
        let args = vec!["search_term".to_string()];
        let (pos, params) = parse_positional_args(&args);
        assert_eq!(pos, Some("search_term".to_string()));
        assert!(params.is_empty());
    }

    #[test]
    fn test_parse_key_value_pairs() {
        let args = vec!["limit:10".to_string(), "kind:function".to_string()];
        let (pos, params) = parse_positional_args(&args);
        assert_eq!(pos, None);
        assert_eq!(params.get("limit"), Some(&"10".to_string()));
        assert_eq!(params.get("kind"), Some(&"function".to_string()));
    }

    #[test]
    fn test_parse_mixed() {
        let args = vec!["main".to_string(), "limit:5".to_string()];
        let (pos, params) = parse_positional_args(&args);
        assert_eq!(pos, Some("main".to_string()));
        assert_eq!(params.get("limit"), Some(&"5".to_string()));
    }

    #[test]
    fn test_parse_quoted_value() {
        let args = vec!["query:\"test value\"".to_string()];
        let (pos, params) = parse_positional_args(&args);
        assert_eq!(pos, None);
        assert_eq!(params.get("query"), Some(&"test value".to_string()));
    }

    #[test]
    fn test_parse_split_quoted_value() {
        let args = vec![
            "query:\"error".to_string(),
            "handling".to_string(),
            "in".to_string(),
            "parser\"".to_string(),
            "limit:3".to_string(),
        ];
        let (pos, params) = parse_positional_args(&args);
        assert_eq!(pos, None);
        assert_eq!(
            params.get("query"),
            Some(&"error handling in parser".to_string())
        );
        assert_eq!(params.get("limit"), Some(&"3".to_string()));
    }
}
