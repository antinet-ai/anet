use super::*;
use crate::pull::tests::file;
use serde_json::json;

fn projector() -> PinnedFile {
    PinnedFile {
        file: "mmproj-F16.gguf".to_string(),
        ..file(600 << 20)
    }
}

fn one() -> PublishedProjector {
    PublishedProjector::One {
        file: projector(),
        has_another_name: false,
    }
}

fn chosen(arguments: &[&str], published: &PublishedProjector, status: &Value) -> Choice {
    let arguments: Vec<String> = arguments.iter().map(|text| text.to_string()).collect();
    choice(&Options::parse(&arguments).unwrap(), published, status)
}

/// WPM-18, WPM-19 and WPM-25.
#[test]
fn a_published_projector_is_brought_unless_the_person_or_the_service_takes_none() {
    let takes = json!({ "pull_takes": ["projector", "pieces"] });
    let brought = Choice::One {
        file: projector(),
        has_another_name: false,
    };
    assert_eq!(chosen(&["m"], &one(), &takes), brought);
    assert_eq!(
        chosen(&["m", "--no-projector"], &one(), &takes),
        Choice::Nothing
    );
    let several = PublishedProjector::NotTaken("two of them".to_string());
    assert_eq!(
        chosen(&["m"], &several, &takes),
        Choice::NotBrought("two of them".to_string())
    );
    for before in [json!({}), json!({ "pull_takes": ["pieces"] })] {
        match chosen(&["m"], &one(), &before) {
            Choice::NotBrought(reason) => assert!(reason.contains("restarted"), "{reason}"),
            other => panic!("{other:?}"),
        }
        assert_eq!(
            chosen(&["m"], &PublishedProjector::None, &before),
            Choice::Nothing
        );
    }
}

fn listed(role: &str, media: &[&str]) -> Value {
    json!({
        "role": role,
        "media": media,
        "cache": { "needed_bytes_in_full": 3u64 << 30 },
    })
}

/// WPM-20: a stored model gets the projector it lacks and keeps the one it
/// has.
#[test]
fn only_a_stored_chat_model_without_a_projector_gets_one() {
    let brought = || Choice::One {
        file: projector(),
        has_another_name: true,
    };
    let lacks = HeldModel::Lacks {
        file: projector(),
        has_another_name: true,
    };
    assert_eq!(judge_held(&listed("explanation", &[]), brought()), lacks);
    for stays in [
        listed("explanation", &["vision"]),
        json!({ "role": "explanation" }),
    ] {
        for choice in [brought(), Choice::Nothing] {
            assert_eq!(judge_held(&stays, choice), HeldModel::HasOne);
        }
    }
    for role in ["embedding", "reranking"] {
        let pooled = listed(role, &[]);
        assert_eq!(judge_held(&pooled, brought()), HeldModel::TakesNone);
        assert_eq!(judge_held(&pooled, Choice::Nothing), HeldModel::StaysAsItIs);
    }
    let text_only = listed("explanation", &[]);
    assert_eq!(
        judge_held(&text_only, Choice::Nothing),
        HeldModel::StaysAsItIs
    );
    assert_eq!(
        judge_held(&text_only, Choice::NotBrought("why".to_string())),
        HeldModel::LacksFor("why".to_string())
    );
}

/// specs/0203, PRJ-10: only an answer that the projector does not open is
/// told, and not one about memory or about a model that cannot be judged now.
#[test]
fn a_stored_projector_that_does_not_open_is_told_with_the_way_out() {
    let answer = |companion| json!({ "model": { "fits": true }, "companion": companion });
    let refused = answer(json!({ "fits": false, "reason": "no\u{1b} tensor", "opens": false }));
    let told = does_not_open("m", &refused).unwrap();
    for part in ["tensor", "`anet rm m`", "--no-projector", "text only"] {
        assert!(told.contains(part), "{part} in {told}");
    }
    assert!(!told.contains('\u{1b}'));
    for other in [
        Value::Null,
        json!({ "fits": true, "reason": null }),
        json!({ "fits": false, "reason": "with it the model does not fit" }),
        json!({ "fits": null, "reason": "no room" }),
    ] {
        assert_eq!(does_not_open("m", &answer(other)), None);
    }
}

/// The header of a vision projector with one tensor of `tensor_bytes`.
fn header(projector_type: &str, width: Option<u32>) -> GgufHeader {
    use anet_gguf::MetadataValue::{Bool, String, U32};
    let mut metadata = std::collections::BTreeMap::from([
        ("general.architecture".to_string(), String("clip".into())),
        ("clip.has_vision_encoder".to_string(), Bool(true)),
        (
            "clip.projector_type".to_string(),
            String(projector_type.into()),
        ),
    ]);
    if let Some(width) = width {
        metadata.insert("clip.vision.projection_dim".to_string(), U32(width));
    }
    GgufHeader {
        version: 3,
        alignment: 32,
        metadata,
        tensors: Vec::new(),
        data_offset: 0,
        data_size: 0,
        files: Vec::new(),
    }
}

/// WPM-15 and WPM-17: one named after another model has to show its width,
/// and one the runtime cannot open is never brought.
#[test]
fn a_projector_is_judged_by_its_header() {
    let width = |width| header("gemma3", width);
    let own = Judge::new(false, Some(2560));
    assert!(own.read(&width(None)).is_ok());
    assert!(own.read(&width(Some(1152))).is_ok());
    let others = Judge::new(true, Some(2560));
    assert!(others.read(&width(Some(2560))).is_ok());
    for unshown in [width(None), width(Some(1152))] {
        let refused = others.read(&unshown).unwrap_err();
        assert!(refused.contains("named after another model"), "{refused}");
    }
    assert!(Judge::new(true, None).read(&width(Some(2560))).is_err());
    let unknown = own.read(&header("a-later-type", None)).unwrap_err();
    assert!(unknown.contains("a-later-type"), "{unknown}");
}

/// WPM-24: two models that share a projector fetch it apart, and a folder
/// with something in it stays.
#[test]
fn each_model_has_its_own_folder_for_a_projector() {
    let staging = anet_test_support::private_temp_dir();
    let published = |digit: &str| anet_pull::ResolvedModel {
        files: vec![PinnedFile {
            sha256: digit.repeat(64),
            ..file(1)
        }],
        are_pieces: false,
        projector: one(),
    };
    let (first, second) = (published("a"), published("b"));
    let folder_of = |published| {
        let files = ModelFiles::of(published, staging.path()).unwrap();
        own_folder(&files, staging.path()).unwrap()
    };
    let (first, second) = (folder_of(&first), folder_of(&second));
    assert_ne!(first, second);
    std::fs::write(second.join("x.partial"), b"half").unwrap();
    for folder in [&first, &second, &first] {
        remove_folder_if_empty(folder).unwrap();
    }
    assert!(!first.exists() && second.exists());
}
