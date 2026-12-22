//! The settings file of a site (specs/0158). The release before and the one
//! after must both be able to open it, so it holds a setting with a default
//! only where the site chose something else, and settings of a newer release
//! are left out and named instead of refused. A request to change settings
//! is read by `Settings` itself, which refuses what it does not know.

use super::sessions::Settings;
use serde_json::{Map, Value};

/// The settings that have no default when they are missing, so every
/// release needs them in the file.
const ALWAYS_WRITTEN: [&str; 5] = [
    "person_idle_minutes",
    "person_lifetime_hours",
    "program_idle_minutes",
    "program_lifetime_hours",
    "max_person_sessions",
];
const ALWAYS_WRITTEN_SERVE: [&str; 11] = [
    "max_request_bytes",
    "max_messages",
    "max_response_tokens",
    "max_schema_depth",
    "max_schema_bytes",
    "max_requests_per_session",
    "max_loaded_models",
    "keep_alive_seconds",
    "max_queue",
    "context_tokens",
    "device",
];
const MODEL_LIMITS: [&str; 4] = [
    "context_tokens",
    "max_response_tokens",
    "max_messages",
    "max_tools",
];
const TASK_SETTINGS: [&str; 4] = ["threshold", "model_allowance_bytes", "device", "config"];

pub struct StoredSettings {
    pub settings: Settings,
    /// The settings the file names and this release does not know.
    pub ignored: Vec<String>,
}

pub fn to_bytes(settings: &Settings) -> Result<Vec<u8>, serde_json::Error> {
    let defaults = serde_json::to_value(Settings::default())?;
    let mut written = serde_json::to_value(settings)?;
    if let (Some(written), Some(defaults)) = (
        object_in(&mut written, "serve"),
        defaults["serve"].as_object(),
    ) {
        leave_out_defaults(written, defaults, &ALWAYS_WRITTEN_SERVE);
    }
    // `serve`, already reduced, equals no default, so it always stays.
    if let (Some(written), Some(defaults)) = (written.as_object_mut(), defaults.as_object()) {
        leave_out_defaults(written, defaults, &ALWAYS_WRITTEN);
    }
    serde_json::to_vec_pretty(&written)
}

fn leave_out_defaults(
    written: &mut Map<String, Value>,
    defaults: &Map<String, Value>,
    always: &[&str],
) {
    written.retain(|name, value| {
        always.contains(&name.as_str()) || defaults.get(name) != Some(&*value)
    });
}

pub fn from_bytes(bytes: &[u8]) -> Result<StoredSettings, serde_json::Error> {
    let known = serde_json::to_value(Settings::default())?;
    let mut stored: Value = serde_json::from_slice(bytes)?;
    let mut ignored = Vec::new();
    if let (Some(stored), Some(known)) = (stored.as_object_mut(), known.as_object()) {
        take_unknown(stored, "", |name| known.contains_key(name), &mut ignored);
    }
    if let (Some(serve), Some(known)) =
        (object_in(&mut stored, "serve"), known["serve"].as_object())
    {
        take_unknown(
            serve,
            "serve.",
            |name| known.contains_key(name),
            &mut ignored,
        );
        if let Some(models) = serve.get_mut("model_limits") {
            take_unknown_of_each(models, "serve.model_limits", &MODEL_LIMITS, &mut ignored);
        }
    }
    if let Some(tasks) = stored.get_mut("tasks") {
        take_unknown_of_each(tasks, "tasks", &TASK_SETTINGS, &mut ignored);
    }
    Ok(StoredSettings {
        settings: serde_json::from_value(stored)?,
        ignored,
    })
}

fn object_in<'a>(value: &'a mut Value, name: &str) -> Option<&'a mut Map<String, Value>> {
    value.get_mut(name).and_then(Value::as_object_mut)
}

/// The settings of each named thing in `named`, without those this release
/// does not know.
fn take_unknown_of_each(named: &mut Value, place: &str, known: &[&str], ignored: &mut Vec<String>) {
    let Some(named) = named.as_object_mut() else {
        return;
    };
    for (name, settings) in named {
        if let Some(settings) = settings.as_object_mut() {
            let place = format!("{place}.{name}.");
            take_unknown(settings, &place, |name| known.contains(&name), ignored);
        }
    }
}

fn take_unknown(
    stored: &mut Map<String, Value>,
    place: &str,
    is_known: impl Fn(&str) -> bool,
    ignored: &mut Vec<String>,
) {
    stored.retain(|name, _| {
        let known = is_known(name);
        if !known {
            ignored.push(format!("{place}{name}"));
        }
        known
    });
}

#[cfg(test)]
mod tests {
    use super::super::sessions::{ServeSettings, TaskDevice, TaskSettings};
    use super::*;
    use serde_json::json;
    use std::collections::BTreeSet;

    fn written(settings: &Settings) -> Value {
        serde_json::from_slice(&to_bytes(settings).unwrap()).unwrap()
    }

    fn names(value: &Value) -> BTreeSet<&str> {
        value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect()
    }

    fn with_a_task() -> Settings {
        let mut settings = Settings::default();
        settings
            .serve
            .model_limits
            .insert("assistant".to_string(), settings.serve.limits());
        settings.tasks.insert(
            "vibration".to_string(),
            TaskSettings {
                threshold: 0.5,
                model_allowance_bytes: 1 << 20,
                device: TaskDevice::Cpu,
                config: json!({ "of_the_task": 1 }),
            },
        );
        settings
    }

    /// SRB-1: a setting without a default is missed by the types when it is
    /// left out, so the two lists are held to them.
    #[test]
    fn only_what_every_release_needs_is_always_written() {
        let settings = written(&Settings::default());
        assert_eq!(
            names(&settings),
            ALWAYS_WRITTEN.into_iter().chain(["serve"]).collect()
        );
        assert_eq!(
            names(&settings["serve"]),
            ALWAYS_WRITTEN_SERVE.into_iter().collect()
        );
        for name in ALWAYS_WRITTEN {
            let mut without = settings.clone();
            without.as_object_mut().unwrap().remove(name);
            assert!(
                serde_json::from_value::<Settings>(without).is_err(),
                "{name}"
            );
        }
        for name in ALWAYS_WRITTEN_SERVE {
            let mut without = settings["serve"].clone();
            without.as_object_mut().unwrap().remove(name);
            assert!(
                serde_json::from_value::<ServeSettings>(without).is_err(),
                "{name}"
            );
        }
        let task = serde_json::to_value(&with_a_task().tasks["vibration"]).unwrap();
        assert_eq!(names(&task), TASK_SETTINGS.into_iter().collect());
    }

    #[test]
    fn a_chosen_setting_is_written_and_all_read_back_as_they_were() {
        let mut settings = with_a_task();
        settings.serve.prefix_park_seconds += 1;
        settings.serve.context_tokens = 8192;
        let stored = written(&settings);
        assert!(stored["serve"].get("prefix_park_seconds").is_some());
        assert!(stored["serve"].get("repack").is_none());
        for settings in [Settings::default(), settings] {
            let read = from_bytes(&to_bytes(&settings).unwrap()).unwrap();
            assert_eq!(read.settings, settings);
            assert!(read.ignored.is_empty());
        }
    }

    /// SRB-2, SRB-3: a newer release's settings are left out and named;
    /// the same content in a request is refused.
    #[test]
    fn a_newer_releases_settings_are_ignored_by_name() {
        let mut newer = serde_json::to_value(with_a_task()).unwrap();
        newer["later_section"] = json!({ "a": 1 });
        newer["serve"]["later_setting"] = json!(true);
        newer["tasks"]["vibration"]["later_option"] = json!("x");
        newer["serve"]["model_limits"]["assistant"]["later_limit"] = json!(1);
        let bytes = serde_json::to_vec(&newer).unwrap();
        let read = from_bytes(&bytes).unwrap();
        assert_eq!(read.settings, with_a_task());
        assert_eq!(
            read.ignored,
            [
                "later_section",
                "serve.later_setting",
                "serve.model_limits.assistant.later_limit",
                "tasks.vibration.later_option"
            ]
        );
        assert!(serde_json::from_slice::<Settings>(&bytes).is_err());
    }

    /// SRB-4: earlier releases wrote every setting they knew.
    #[test]
    fn a_file_with_every_setting_opens() {
        let bytes = serde_json::to_vec_pretty(&with_a_task()).unwrap();
        let read = from_bytes(&bytes).unwrap();
        assert_eq!(read.settings, with_a_task());
        assert!(read.ignored.is_empty());
        assert!(from_bytes(b"[]").is_err());
        assert!(from_bytes(b"{}").is_err());
    }
}
