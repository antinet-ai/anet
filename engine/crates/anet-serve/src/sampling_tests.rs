use super::*;
use anet_catalog::Catalog;
use anet_gguf::MetadataValue;

fn header(keys: &[(&str, MetadataValue)]) -> GgufHeader {
    GgufHeader {
        version: 3,
        alignment: 32,
        metadata: keys
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone()))
            .collect(),
        tensors: Vec::new(),
        data_offset: 0,
        data_size: 0,
        files: Vec::new(),
    }
}

fn digest_of(name: &str, tag: &str) -> Sha256Digest {
    let catalog = Catalog::embedded().unwrap();
    catalog
        .entry(name, Some(tag))
        .unwrap()
        .sha256
        .parse()
        .unwrap()
}

fn not_of_the_catalog() -> Sha256Digest {
    Sha256Digest::of_bytes(b"no model of the catalog")
}

fn values_of(set: &ChosenSet) -> [(f64, ValueSource); 7] {
    set.0.map(|chosen| (chosen.value, chosen.source))
}

const FROM_THE_ENGINE: [(f64, ValueSource); 7] = [
    (0.8, ValueSource::Engine),
    (0.95, ValueSource::Engine),
    (40.0, ValueSource::Engine),
    (0.0, ValueSource::Engine),
    (1.0, ValueSource::Engine),
    (-1.0, ValueSource::Engine),
    (0.0, ValueSource::Engine),
];

/// SMP-5 and SMP-28: a model that no place states values for gets the
/// engine's own, and a penalty without a stated look-back looks back over
/// the whole context.
#[test]
fn a_model_no_place_states_values_for_gets_the_engines_own() {
    let digests = [not_of_the_catalog()];
    let sampling = ModelSampling::of(Some(&header(&[])), &digests, ModelHost::Engine).unwrap();
    let chosen = sampling.under(None);
    assert_eq!(values_of(&chosen.values), FROM_THE_ENGINE);
    assert_eq!(chosen.without_thinking, None);
    assert!(chosen.not_applied.is_empty());
    assert!(sampling.left_out.is_empty());
    assert_eq!(sampling, ModelSampling::stating_nothing());
}

/// SMP-1 and SMP-2: the site before the catalog before the file before
/// the engine, each value by itself.
#[test]
fn each_value_comes_from_the_first_place_that_states_it() {
    let file = header(&[
        ("general.sampling.temp", MetadataValue::F32(0.5)),
        ("general.sampling.top_k", MetadataValue::I32(10)),
        ("general.sampling.penalty_repeat", MetadataValue::F32(1.25)),
    ]);
    let other = [not_of_the_catalog()];
    let from_the_file = ModelSampling::of(Some(&file), &other, ModelHost::Engine).unwrap();
    assert_eq!(
        values_of(&from_the_file.under(None).values),
        [
            (0.5, ValueSource::File),
            (0.95, ValueSource::Engine),
            (10.0, ValueSource::File),
            (0.0, ValueSource::Engine),
            (1.25, ValueSource::File),
            (-1.0, ValueSource::Engine),
            (0.0, ValueSource::Engine),
        ]
    );

    // The catalog's entry is for the very file, so it stands before the
    // file's own keys, whatever the file states.
    let listed = [digest_of("lfm2.5", "8b-a1b")];
    let from_the_catalog = ModelSampling::of(Some(&file), &listed, ModelHost::Engine).unwrap();
    let of_the_catalog = [
        (0.2, ValueSource::Catalog),
        (1.0, ValueSource::Catalog),
        (80.0, ValueSource::Catalog),
        (0.0, ValueSource::Catalog),
        (1.05, ValueSource::Catalog),
        (-1.0, ValueSource::Catalog),
        (0.0, ValueSource::Catalog),
    ];
    assert_eq!(
        values_of(&from_the_catalog.under(None).values),
        of_the_catalog
    );

    let site = SamplingValues {
        temperature: Some(0.4),
        min_p: Some(0.1),
        ..SamplingValues::default()
    };
    let with_the_site = from_the_catalog.under(Some(&site));
    let mut expected = of_the_catalog;
    expected[0] = (0.4, ValueSource::Site);
    expected[3] = (0.1, ValueSource::Site);
    assert_eq!(values_of(&with_the_site.values), expected);
    let mut expected = FROM_THE_ENGINE;
    expected[0] = (0.4, ValueSource::Site);
    expected[3] = (0.1, ValueSource::Site);
    let plain = ModelSampling::of(None, &other, ModelHost::Engine).unwrap();
    assert_eq!(values_of(&plain.under(Some(&site)).values), expected);
}

/// SMP-10: an entry with two sets gives the second for answers without
/// thinking, and a site's value stands in both.
#[test]
fn the_second_set_is_for_answers_without_thinking() {
    let listed = [digest_of("qwen3", "4b")];
    let sampling = ModelSampling::of(None, &listed, ModelHost::Engine).unwrap();
    let chosen = sampling.under(None);
    assert_eq!(
        chosen
            .for_an_answer(false)
            .of(SamplingValue::Temperature)
            .value,
        0.6
    );
    assert_eq!(
        chosen.for_an_answer(false).of(SamplingValue::TopP).value,
        0.95
    );
    assert_eq!(
        chosen
            .for_an_answer(true)
            .of(SamplingValue::Temperature)
            .value,
        0.7
    );
    assert_eq!(
        chosen.for_an_answer(true).of(SamplingValue::TopP).value,
        0.8
    );
    assert_eq!(
        chosen.for_an_answer(true).of(SamplingValue::TopK).value,
        20.0
    );

    let site = SamplingValues {
        temperature: Some(0.3),
        ..SamplingValues::default()
    };
    let chosen = sampling.under(Some(&site));
    for thinking_is_off in [false, true] {
        let temperature = chosen
            .for_an_answer(thinking_is_off)
            .of(SamplingValue::Temperature);
        assert_eq!(
            (temperature.value, temperature.source),
            (0.3, ValueSource::Site)
        );
    }
    assert_eq!(
        chosen.for_an_answer(true).of(SamplingValue::TopP).value,
        0.8
    );

    let one_set = [digest_of("gpt-oss", "20b")];
    let chosen = ModelSampling::of(None, &one_set, ModelHost::Engine)
        .unwrap()
        .under(None);
    assert_eq!(chosen.without_thinking, None);
    assert_eq!(
        chosen
            .for_an_answer(true)
            .of(SamplingValue::Temperature)
            .value,
        1.0
    );
}

/// SMP-7 and SMP-8: a value outside its bounds, or no number, is left out
/// and named by its key, and the next place gives the value.
#[test]
fn a_files_value_out_of_bounds_is_left_out_and_named() {
    let file = header(&[
        ("general.sampling.temp", MetadataValue::F32(50.0)),
        (
            "general.sampling.top_p",
            MetadataValue::String("0.9\u{1b}[31m\nhidden".to_string()),
        ),
        ("general.sampling.top_k", MetadataValue::I32(-5)),
        ("general.sampling.min_p", MetadataValue::F32(0.05)),
        ("general.sampling.penalty_last_n", MetadataValue::I32(-1)),
    ]);
    let other = [not_of_the_catalog()];
    let sampling = ModelSampling::of(Some(&file), &other, ModelHost::Engine).unwrap();
    assert_eq!(
        sampling.left_out,
        [
            LeftOutKey {
                key: "general.sampling.temp",
                held: Some(50.0)
            },
            LeftOutKey {
                key: "general.sampling.top_p",
                held: None
            },
            LeftOutKey {
                key: "general.sampling.top_k",
                held: Some(-5.0)
            },
        ]
    );
    let mut expected = FROM_THE_ENGINE;
    expected[3] = (0.05, ValueSource::File);
    expected[5] = (-1.0, ValueSource::File);
    assert_eq!(values_of(&sampling.under(None).values), expected);
}

/// SMP-20.
#[test]
fn the_files_other_sampling_keys_are_kept_by_name() {
    let file = header(&[
        ("general.sampling.mirostat", MetadataValue::I32(2)),
        ("general.sampling.xtc_probability", MetadataValue::F32(0.5)),
    ]);
    let other = [not_of_the_catalog()];
    let sampling = ModelSampling::of(Some(&file), &other, ModelHost::Engine).unwrap();
    assert_eq!(
        sampling.other_file_keys,
        [
            "general.sampling.xtc_probability",
            "general.sampling.mirostat"
        ]
    );
}

/// SMP-12: every set of this release's catalog is within the bounds, and a
/// set with a value outside them is refused with the value's name.
#[test]
fn the_catalogs_sets_are_within_the_bounds() {
    let catalog = Catalog::embedded().unwrap();
    let mut sets = 0;
    for entry in catalog.entries() {
        for set in [&entry.sampling, &entry.sampling_without_thinking]
            .into_iter()
            .flatten()
        {
            catalog_set(set).unwrap_or_else(|value| {
                panic!(
                    "{}:{} states a {} out of bounds",
                    entry.name,
                    entry.tag,
                    value.name()
                )
            });
            sets += 1;
        }
    }
    assert!(sets >= 5, "{sets}");

    let good = catalog
        .entry("qwen3", Some("4b"))
        .unwrap()
        .sampling
        .clone()
        .unwrap();
    let changed = |change: fn(&mut CatalogSampling)| {
        let mut set = good.clone();
        change(&mut set);
        catalog_set(&set)
    };
    assert_eq!(
        changed(|set| set.temperature = 2.5),
        Err(SamplingValue::Temperature)
    );
    assert_eq!(changed(|set| set.top_p = 0.0), Err(SamplingValue::TopP));
    assert_eq!(changed(|set| set.top_k = 1001), Err(SamplingValue::TopK));
    assert_eq!(changed(|set| set.min_p = 1.0), Err(SamplingValue::MinP));
    assert_eq!(
        changed(|set| set.repeat_penalty = 0.9),
        Err(SamplingValue::RepeatPenalty)
    );
    assert_eq!(
        changed(|set| set.repeat_last_n = -2),
        Err(SamplingValue::RepeatLastN)
    );
    assert_eq!(
        changed(|set| set.presence_penalty = 2.1),
        Err(SamplingValue::PresencePenalty)
    );
    assert!(changed(|_| {}).is_ok());
}

/// SMP-23: on a worker that applies three values, the model's other values
/// are named as not applied.
#[test]
fn a_worker_that_applies_three_values_names_the_others() {
    let listed = [digest_of("lfm2", "8b-a1b")];
    let language_worker = ModelHost::LanguageWorker(crate::lm_worker::LanguageRuntime::Intel);
    for host in [ModelHost::NpuCard, language_worker] {
        let sampling = ModelSampling::of(None, &listed, host).unwrap();
        assert!(sampling.applies_three_values_only());
        assert_eq!(
            sampling.under(None).not_applied,
            [SamplingValue::MinP, SamplingValue::RepeatPenalty]
        );
    }
    let in_the_engine = ModelSampling::of(None, &listed, ModelHost::Engine).unwrap();
    assert!(in_the_engine.under(None).not_applied.is_empty());
    let unlisted = [not_of_the_catalog()];
    let plain = ModelSampling::of(None, &unlisted, ModelHost::NpuCard).unwrap();
    assert!(plain.under(None).not_applied.is_empty());
}
