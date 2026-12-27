use super::super::WeightReading;
use super::*;
use anet_explain::memory::GpuTraits;

const GIB: u64 = 1 << 30;

fn header() -> GgufHeader {
    let file = std::env::var_os("TEST_MODEL").expect("Set TEST_MODEL to a GGUF model file");
    anet_gguf::read(std::path::Path::new(&file)).unwrap()
}

fn settings() -> LoadSettings {
    LoadSettings::of(&ServeSettings::default(), WeightReading::VerifiedChunks)
}

fn on_a_card(total_bytes: u64, shares_host_memory: bool) -> LoadSettings {
    LoadSettings {
        device: ServeDevice::Gpu,
        gpu: Some(GpuTraits {
            backend: "CUDA".to_string(),
            shares_host_memory,
            total_bytes,
        }),
        ..settings()
    }
}

fn chosen(settings: &LoadSettings, budget_bytes: u64) -> u32 {
    settings
        .sized_for(
            &header(),
            Companions::default(),
            ServedAs::Chat,
            budget_bytes,
        )
        .unwrap()
        .context_tokens
}

#[test]
fn a_model_is_tried_with_no_more_than_it_was_trained_for() {
    assert_eq!(contexts(2048, false), Vec::<u32>::new());
    assert_eq!(contexts(4096, false), Vec::<u32>::new());
    assert_eq!(contexts(6144, false), [6144]);
    assert_eq!(contexts(8192, false), [8192]);
    assert_eq!(
        contexts(40_960, false),
        [40_960, 32_768, 24_576, 16_384, 12_288, 8192]
    );
    assert_eq!(contexts(262_144, false)[0], 65_536);
    assert_eq!(contexts(262_144, true)[..2], [131_072, 98_304]);
    assert_eq!(contexts(128_000, true)[0], 128_000);
    assert_eq!(contexts(128_000, false)[0], 65_536);
}

/// RFW-1: the context grows with the machine, and what the load needs with
/// its store stays within three quarters of the budget.
#[test]
fn the_context_grows_with_the_budget_and_leaves_room_for_others() {
    let settings = settings();
    let header = header();
    let mut last = 0;
    for budget in [1, 2, 4, 8, 16, 32].map(|gib| gib * GIB) {
        let context = chosen(&settings, budget);
        assert!(context >= last, "{context} after {last}");
        last = context;
        if context > SHORT_CONTEXT {
            let load = settings
                .at(context)
                .chat_reservation(&header, Companions::default(), CachePrecision::Full)
                .unwrap();
            assert!(settings.peak_with_its_store(&load) <= three_quarters(budget));
        }
    }
    let trained_for = ModelShape::from_header(&header).unwrap().context_length;
    assert_eq!(last, trained_for.min(65_536));
    assert_eq!(chosen(&settings, 0), 4096);
}

#[test]
fn a_context_the_site_chose_stays_whatever_the_budget() {
    for chosen_by_the_site in [2048, 8192, 200_000] {
        let site = ServeSettings {
            context_tokens: chosen_by_the_site,
            ..ServeSettings::default()
        };
        let settings = LoadSettings::of(&site, WeightReading::VerifiedChunks);
        assert_eq!(chosen(&settings, 64 * GIB), chosen_by_the_site);
    }
    let site = ServeSettings {
        exact_limits: true,
        ..ServeSettings::default()
    };
    let settings = LoadSettings::of(&site, WeightReading::VerifiedChunks);
    assert_eq!(chosen(&settings, 64 * GIB), 4096);
}

/// The card bounds the context where it has memory of its own, however much
/// the machine has.
#[test]
fn a_card_is_not_filled() {
    assert_eq!(chosen(&on_a_card(0, false), 64 * GIB), 4096);
    let small = chosen(&on_a_card(3 * GIB, false), 64 * GIB);
    let large = chosen(&on_a_card(24 * GIB, false), 64 * GIB);
    assert!((4096..large).contains(&small), "{small} {large}");
    assert_eq!(chosen(&on_a_card(0, true), 64 * GIB), large);
    let without_a_card = LoadSettings {
        gpu: None,
        ..on_a_card(0, false)
    };
    assert_eq!(chosen(&without_a_card, 64 * GIB), 4096);
}

/// RFW-3: beside models that cannot go, what is free decides.
#[test]
fn a_shorter_context_is_found_for_what_is_free() {
    let (settings, header) = (settings(), header());
    let whole = chosen(&settings, 32 * GIB);
    let within = |bytes| {
        settings
            .chat_context_in(&header, Companions::default(), ContextRoom::Free(bytes))
            .unwrap()
    };
    assert_eq!(within(32 * GIB), whole);
    assert!((4096..whole).contains(&within(3 * GIB)));
    assert_eq!(within(0), 4096);
}

/// RFW-5: what serves beside a chat model asks for little.
#[test]
fn a_model_that_only_completes_text_has_an_eighth() {
    let sized = |budget_bytes| {
        settings()
            .sized_for(
                &header(),
                Companions::default(),
                ServedAs::CompletionOnly,
                budget_bytes,
            )
            .unwrap()
            .context_tokens
    };
    assert_eq!(sized(4 * GIB), 4096);
    assert_eq!(sized(64 * GIB), 8192);
}
