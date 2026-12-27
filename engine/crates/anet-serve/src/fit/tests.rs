use super::*;

/// specs/0173 KVC-9: a service from before the setting states its load
/// settings without the newer fields, and `anet pull` still reads them.
#[test]
fn an_older_status_answer_is_read_with_the_defaults() {
    let mut stated = serde_json::to_value(LoadSettings::of(
        &ServeSettings::default(),
        WeightReading::VerifiedChunks,
    ))
    .unwrap();
    for field in [
        "cache_precision",
        "draft_tokens",
        "site_prefix_store_bytes",
        "weight_reading",
        "gpu",
    ] {
        assert!(stated.as_object_mut().unwrap().remove(field).is_some());
    }
    let read: LoadSettings = serde_json::from_value(stated).unwrap();
    assert_eq!(read.cache_precision, CachePrecisionSetting::Automatic);
    assert_eq!(read.draft_tokens, 0);
    assert_eq!(read.site_prefix_store_bytes, 0);
    assert_eq!(read.weight_reading, WeightReading::InPlace);
    assert_eq!(read.gpu, None);
}

/// A card that shares the host's memory holds the weights there a second
/// time (specs/0102, JET-5), and the listing has to say so before the load.
#[test]
fn a_card_that_shares_the_hosts_memory_needs_the_weights_twice() {
    let file = std::env::var_os("TEST_MODEL").expect("Set TEST_MODEL to a GGUF model file");
    let header = anet_gguf::read(std::path::Path::new(&file)).unwrap();
    let file_bytes = std::fs::metadata(&file).unwrap().len();
    let needed_on = |shares_host_memory| {
        let mut settings =
            LoadSettings::of(&ServeSettings::default(), WeightReading::VerifiedChunks);
        settings.device = ServeDevice::Gpu;
        settings.gpu = Some(GpuTraits {
            backend: "CUDA".to_string(),
            shares_host_memory,
            total_bytes: 8 << 30,
        });
        settings
            .outlook(&header, Companions::default(), u64::MAX)
            .unwrap()
            .needs
            .full_bytes
    };
    assert_eq!(needed_on(true) - needed_on(false), file_bytes);
}

/// specs/0174, DRM-19: a command takes the settings of a later service,
/// whose kind of machine it does not know, and offers no drafter there.
#[test]
fn a_kind_of_machine_of_a_later_release_has_no_drafters() {
    let mut stated = serde_json::to_value(LoadSettings::of(
        &ServeSettings::default(),
        WeightReading::VerifiedChunks,
    ))
    .unwrap();
    for (kind, known) in [
        (
            serde_json::to_value(MachineKind::X86_64Cpu).unwrap(),
            Some(MachineKind::X86_64Cpu),
        ),
        ("a-later-kind".into(), None),
        (serde_json::Value::Null, None),
    ] {
        stated["machine"] = kind;
        let settings: LoadSettings = serde_json::from_value(stated.clone()).unwrap();
        assert_eq!(settings.machine, known);
    }
}
