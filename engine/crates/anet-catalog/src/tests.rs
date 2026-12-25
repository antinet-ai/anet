use super::*;

#[test]
fn the_embedded_catalog_reads() {
    let catalog = Catalog::embedded().unwrap();
    assert!(!catalog.entries().is_empty());
    let entry = catalog.entry("qwen3", Some("4b")).unwrap();
    assert_eq!(entry.file, "Qwen3-4B-Q4_K_M.gguf");
    assert!(entry.parts.is_empty());
}

/// RRK-20: each reranker resolves by its name alone.
#[test]
fn the_rerankers_resolve_by_name() {
    let catalog = Catalog::embedded().unwrap();
    for (name, file) in [
        ("bge-reranker-v2-m3", "bge-reranker-v2-m3-F16.gguf"),
        ("qwen3-reranker", "Qwen3-Reranker-0.6B.F16.gguf"),
    ] {
        assert_eq!(catalog.entry(name, None).unwrap().file, file);
    }
}

/// FIM-46: both sizes complete code and are not offered for conversation.
#[test]
fn the_code_models_are_for_completion_only() {
    let catalog = Catalog::embedded().unwrap();
    for (tag, file) in [
        ("1.5b", "Qwen2.5-Coder-1.5B.Q4_K_M.gguf"),
        ("7b", "Qwen2.5-Coder-7B.Q4_K_M.gguf"),
    ] {
        let entry = catalog.entry("qwen2.5-coder", Some(tag)).unwrap();
        assert_eq!(entry.file, file);
        assert_eq!(entry.infill_format.as_deref(), Some("qwen-coder"));
        assert!(entry.completion_only);
    }
}

/// RRK-21: the short name gives the very file the full name gives, and
/// the store keeps it under the full name.
#[test]
fn the_short_name_reranker_stands_for_one_entry() {
    let catalog = Catalog::embedded().unwrap();
    let entry = catalog.entry("reranker", None).unwrap();
    let by_full_name = catalog.entry("qwen3-reranker", Some("0.6b")).unwrap();
    assert!(std::ptr::eq(entry, by_full_name));
    assert_eq!(entry.store_name(), "qwen3-reranker-0.6b");
}

/// RRK-22.
#[test]
fn a_short_name_takes_no_tag_and_is_listed_for_an_unknown_name() {
    let catalog = Catalog::embedded().unwrap();
    for tag in ["latest", "0.6b"] {
        let error = catalog
            .entry("reranker", Some(tag))
            .unwrap_err()
            .to_string();
        assert!(error.contains("qwen3-reranker:0.6b"), "{error}");
    }
    let error = catalog.entry("nope", None).unwrap_err().to_string();
    assert!(error.contains(", reranker)"), "{error}");
}

/// RRK-22.
#[test]
fn malformed_short_names_are_refused() {
    let with_short_names = |first: &[&str], second: &[&str]| {
        let model = |name: &str, digit: &str, short_names: &[&str]| {
            serde_json::json!({
                "name": name, "tag": "t", "short_names": short_names,
                "repository": "o/r", "revision": "0".repeat(40),
                "file": "m.gguf", "sha256": digit.repeat(64), "size": 1,
                "licence": "x"
            })
        };
        let json = serde_json::json!({
            "format_version": 1,
            "models": [model("m", "a", first), model("n", "b", second)]
        });
        Catalog::from_bytes(json.to_string().as_bytes())
    };
    assert!(with_short_names(&["s"], &["z"]).is_ok());
    for (first, second, expected) in [
        (&["S"][..], &[][..], "is not a model name"),
        (&["a:b"], &[], "is not a model name"),
        (&[""], &[], "is not a model name"),
        (&["m"], &[], "already names a model"),
        (&["n"], &[], "already names a model"),
        (&["n-t"], &[], "already names a model"),
        (&["s", "s"], &[], "already names a model"),
        (&["s"], &["s"], "already names a model"),
    ] {
        let error = with_short_names(first, second).unwrap_err().to_string();
        assert!(error.contains(expected), "{error} lacks {expected:?}");
    }
}

/// A renaming pass once rewrote a publisher's owner name into ours, and
/// the hub has no such repository, so every pull of it failed. No
/// catalog model is published under an anet owner.
#[test]
fn no_entry_names_an_anet_owner() {
    let catalog = Catalog::embedded().unwrap();
    for entry in catalog.entries() {
        assert!(
            !entry.repository.to_ascii_lowercase().starts_with("anet"),
            "{}:{} names {}",
            entry.name,
            entry.tag,
            entry.repository
        );
    }
}

#[test]
fn a_name_with_several_sizes_needs_a_tag() {
    let catalog = Catalog::embedded().unwrap();
    let error = catalog.entry("qwen3", None).unwrap_err().to_string();
    assert!(
        error.contains("qwen3:0.6b") && error.contains("qwen3:4b"),
        "{error}"
    );
    assert!(catalog.entry("gpt-oss", None).is_ok());
}

#[test]
fn unknown_names_and_tags_are_refused_by_name() {
    let catalog = Catalog::embedded().unwrap();
    let error = catalog.entry("nope", None).unwrap_err().to_string();
    assert!(error.contains("nope") && error.contains("hf.co"), "{error}");
    let error = catalog.entry("qwen3", Some("99b")).unwrap_err().to_string();
    assert!(error.contains("99b"), "{error}");
}

#[test]
fn malformed_entries_are_refused() {
    let entry = |field: &str, value: &str| {
        let mut json = serde_json::json!({
            "format_version": 1,
            "models": [{
                "name": "m", "tag": "t", "repository": "o/r",
                "revision": "0".repeat(40), "file": "m.gguf",
                "sha256": "a".repeat(64), "size": 1, "licence": "x"
            }]
        });
        json["models"][0][field] = serde_json::Value::String(value.to_string());
        Catalog::from_bytes(json.to_string().as_bytes())
    };
    assert!(entry("licence", "x").is_ok());
    assert!(entry("repository", "o/r/x").is_err());
    assert!(entry("file", "../m.gguf").is_err());
    assert!(entry("file", "m.bin").is_err());
    assert!(entry("revision", "main").is_err());
    assert!(entry("sha256", &"A".repeat(64)).is_err());
}

fn split_entry(parts: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "format_version": 1,
        "models": [{
            "name": "m", "tag": "t", "repository": "o/r",
            "revision": "0".repeat(40), "file": "M-Q4_K_M-00001-of-00003.gguf",
            "sha256": "a".repeat(64), "size": 10, "licence": "x",
            "parts": parts
        }]
    })
}

fn part(file: &str, digit: &str, size: u64) -> serde_json::Value {
    serde_json::json!({ "file": file, "sha256": digit.repeat(64), "size": size })
}

/// SPL-9: a catalog entry names its parts with a digest and size each.
#[test]
fn a_split_entry_holds_every_part_in_order() {
    let json = split_entry(serde_json::json!([
        part("M-Q4_K_M-00002-of-00003.gguf", "b", 20),
        part("M-Q4_K_M-00003-of-00003.gguf", "c", 30),
    ]));
    let catalog = Catalog::from_bytes(json.to_string().as_bytes()).unwrap();
    let parts: Vec<(&str, u64)> = catalog.entries()[0]
        .parts
        .iter()
        .map(|part| (part.file.as_str(), part.size))
        .collect();
    assert_eq!(
        parts,
        [
            ("M-Q4_K_M-00002-of-00003.gguf", 20),
            ("M-Q4_K_M-00003-of-00003.gguf", 30),
        ]
    );
}

#[test]
fn malformed_split_entries_are_refused_naming_why() {
    let refused = |json: serde_json::Value, expected: &str| {
        let error = Catalog::from_bytes(json.to_string().as_bytes())
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{error} lacks {expected:?}");
    };
    let second = || part("M-Q4_K_M-00002-of-00003.gguf", "b", 20);
    let third = || part("M-Q4_K_M-00003-of-00003.gguf", "c", 30);

    refused(split_entry(serde_json::json!([])), "names 3 parts, but 1");
    refused(
        split_entry(serde_json::json!([second()])),
        "names 3 parts, but 2",
    );
    refused(
        split_entry(serde_json::json!([third(), second()])),
        "part 2 is",
    );
    refused(
        split_entry(serde_json::json!([
            second(),
            part("N-Q4_K_M-00003-of-00003.gguf", "c", 30)
        ])),
        "part 3 is",
    );
    refused(
        split_entry(serde_json::json!([
            second(),
            part("../M-Q4_K_M-00003-of-00003.gguf", "c", 30)
        ])),
        "part 3 is",
    );
    refused(
        split_entry(serde_json::json!([
            second(),
            part("M-Q4_K_M-00003-of-00003.gguf", "C", 30)
        ])),
        "not 64 lower-case hex",
    );
    refused(
        split_entry(serde_json::json!([
            second(),
            part("M-Q4_K_M-00003-of-00003.gguf", "b", 30)
        ])),
        "same SHA-256",
    );
    refused(
        split_entry(serde_json::json!([
            second(),
            part("M-Q4_K_M-00003-of-00003.gguf", "c", 0)
        ])),
        "size of M-Q4_K_M-00003-of-00003.gguf is zero",
    );

    let mut extra_field = split_entry(serde_json::json!([second(), third()]));
    extra_field["models"][0]["parts"][0]["url"] = serde_json::json!("https://x");
    refused(extra_field, "unknown field");

    let mut not_first = split_entry(serde_json::json!([second(), third()]));
    not_first["models"][0]["file"] = serde_json::json!("M-Q4_K_M-00002-of-00003.gguf");
    refused(not_first, "not its first");

    let mut whole_with_parts = split_entry(serde_json::json!([second()]));
    whole_with_parts["models"][0]["file"] = serde_json::json!("M-Q4_K_M.gguf");
    refused(whole_with_parts, "not a split model's first part");

    let mut too_many = split_entry(serde_json::json!([]));
    too_many["models"][0]["file"] = serde_json::json!("M-00001-of-00065.gguf");
    too_many["models"][0]["parts"] = (2..=65)
        .map(|number| {
            serde_json::json!({
                "file": format!("M-{number:05}-of-00065.gguf"),
                "sha256": format!("{number:064x}"),
                "size": 1
            })
        })
        .collect();
    refused(too_many, "at most 64");
}
