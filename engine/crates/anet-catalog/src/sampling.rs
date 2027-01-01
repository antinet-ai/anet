//! The values a model's maker advises for drawing an answer's words, as a
//! catalog entry states them (specs/0202, SMP-9 to SMP-12). An entry's set
//! names all seven, so that a model of the catalog never runs with a mixture
//! of its maker's values and the engine's own; whoever applies a set bounds
//! its numbers.

use crate::CatalogEntry;
use serde::Deserialize;

const MAX_PAGE_BYTES: usize = 200;

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogSampling {
    pub temperature: f64,
    pub top_p: f64,
    /// 0 takes no words out.
    pub top_k: u32,
    pub min_p: f64,
    pub repeat_penalty: f64,
    /// -1 looks back over the whole context.
    pub repeat_last_n: i32,
    pub presence_penalty: f64,
    /// The maker's page the values were read on (SMP-11).
    pub page: String,
    /// The day they were read, as `YYYY-MM-DD`.
    pub read_on: String,
}

pub(crate) fn check_sampling(entry: &CatalogEntry) -> Result<(), String> {
    let sets = [
        ("sampling", &entry.sampling),
        (
            "sampling_without_thinking",
            &entry.sampling_without_thinking,
        ),
    ];
    for (name, set) in sets {
        let Some(set) = set else {
            continue;
        };
        if entry.completion_only {
            return Err(format!(
                "{name} is stated, but the model is offered for completion only"
            ));
        }
        if set.repeat_last_n == 0 {
            return Err(format!(
                "{name}: a look-back of 0 would switch off a penalty a request names; -1 looks back over the whole context"
            ));
        }
        if !is_page(&set.page) {
            return Err(format!("{name}: the page is not an https address"));
        }
        if !is_day(&set.read_on) {
            return Err(format!("{name}: the day is not written as YYYY-MM-DD"));
        }
    }
    if entry.sampling.is_none() && entry.sampling_without_thinking.is_some() {
        return Err(
            "sampling_without_thinking is stated without the set it stands beside".to_string(),
        );
    }
    Ok(())
}

fn is_page(page: &str) -> bool {
    page.len() <= MAX_PAGE_BYTES
        && page.strip_prefix("https://").is_some_and(|rest| {
            !rest.is_empty() && rest.bytes().all(|byte| byte.is_ascii_graphic())
        })
}

fn is_day(day: &str) -> bool {
    let bytes = day.as_bytes();
    bytes.len() == 10
        && bytes.iter().enumerate().all(|(index, byte)| match index {
            4 | 7 => *byte == b'-',
            _ => byte.is_ascii_digit(),
        })
        && matches!(day[5..7].parse::<u8>(), Ok(1..=12))
        && matches!(day[8..10].parse::<u8>(), Ok(1..=31))
}

#[cfg(test)]
mod tests {
    use crate::Catalog;
    use serde_json::{Value, json};

    fn set() -> Value {
        json!({
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "repeat_penalty": 1.0, "repeat_last_n": -1, "presence_penalty": 0.0,
            "page": "https://example.org/maker/model", "read_on": "2027-01-01"
        })
    }

    fn catalog_with(change: impl FnOnce(&mut Value)) -> Result<Catalog, String> {
        let mut catalog = json!({
            "format_version": 1,
            "models": [{
                "name": "m", "tag": "t", "repository": "o/r",
                "revision": "0".repeat(40), "file": "m.gguf",
                "sha256": "a".repeat(64), "size": 1, "licence": "x",
                "sampling": set(), "sampling_without_thinking": set()
            }]
        });
        change(&mut catalog["models"][0]);
        Catalog::from_bytes(catalog.to_string().as_bytes()).map_err(|error| error.to_string())
    }

    /// SMP-9 and SMP-10: the chat models of the catalog state their maker's
    /// values, and the families with other values for answers without
    /// thinking state both sets.
    #[test]
    fn the_chat_models_of_the_catalog_state_their_makers_values() {
        let catalog = Catalog::embedded().unwrap();
        for (name, tag, temperature, second_set) in [
            ("qwen3", "0.6b", 0.6, Some(0.7)),
            ("qwen3", "4b", 0.6, Some(0.7)),
            ("lfm2", "8b-a1b", 0.3, None),
            ("lfm2.5", "8b-a1b", 0.2, None),
            ("gpt-oss", "20b", 1.0, None),
        ] {
            let entry = catalog.entry(name, Some(tag)).unwrap();
            let set = entry.sampling.as_ref().expect("the entry states values");
            assert_eq!(set.temperature, temperature, "{name}:{tag}");
            assert_eq!(
                entry
                    .sampling_without_thinking
                    .as_ref()
                    .map(|set| set.temperature),
                second_set,
                "{name}:{tag}"
            );
        }
        for entry in catalog.entries() {
            if entry.completion_only {
                assert!(entry.sampling.is_none(), "{}:{}", entry.name, entry.tag);
            }
        }
    }

    /// SMP-12: a set that does not name all seven values is refused.
    #[test]
    fn a_set_without_one_of_the_seven_values_is_refused() {
        assert!(catalog_with(|_| {}).is_ok());
        for value in [
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repeat_penalty",
            "repeat_last_n",
            "presence_penalty",
        ] {
            for set in ["sampling", "sampling_without_thinking"] {
                let refused = catalog_with(|entry| {
                    entry[set].as_object_mut().unwrap().remove(value);
                })
                .unwrap_err();
                assert!(refused.contains(value), "{refused}");
            }
        }
        let refused = catalog_with(|entry| entry["sampling"]["mirostat"] = json!(2)).unwrap_err();
        assert!(refused.contains("mirostat"), "{refused}");
        let refused =
            catalog_with(|entry| entry["sampling"]["repeat_last_n"] = json!(0)).unwrap_err();
        assert!(refused.contains("look-back of 0"), "{refused}");
    }

    /// SMP-11 and SMP-12: a set names the page it was read on and the day.
    #[test]
    fn a_set_without_its_page_or_its_day_is_refused() {
        for (field, value, said) in [
            ("page", json!("http://example.org/model"), "https address"),
            ("page", json!("https://"), "https address"),
            ("page", json!("https://example.org/a b"), "https address"),
            ("page", json!(""), "https address"),
            ("read_on", json!("1 January 2027"), "YYYY-MM-DD"),
            ("read_on", json!("2027-13-01"), "YYYY-MM-DD"),
            ("read_on", json!(""), "YYYY-MM-DD"),
        ] {
            let refused = catalog_with(|entry| entry["sampling"][field] = value).unwrap_err();
            assert!(refused.contains(said), "{refused}");
        }
        for field in ["page", "read_on"] {
            let refused = catalog_with(|entry| {
                entry["sampling"].as_object_mut().unwrap().remove(field);
            })
            .unwrap_err();
            assert!(refused.contains(field), "{refused}");
        }
    }

    #[test]
    fn a_second_set_alone_and_a_set_of_a_completion_model_are_refused() {
        let refused = catalog_with(|entry| {
            entry.as_object_mut().unwrap().remove("sampling");
        })
        .unwrap_err();
        assert!(refused.contains("without the set"), "{refused}");
        let refused = catalog_with(|entry| entry["completion_only"] = json!(true)).unwrap_err();
        assert!(refused.contains("completion only"), "{refused}");
    }
}
