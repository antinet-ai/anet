use super::*;

fn gauges() -> Gauges {
    Gauges {
        waiting: 2,
        in_flight: vec![("qwen3".to_string(), 1), ("bge".to_string(), 0)],
        loaded: vec!["qwen3".to_string(), "bge".to_string()],
        budget_bytes: 2 << 30,
        reserved_bytes: 1 << 30,
        threads: 4,
        uptime_seconds: 60,
        version: "0.9.0",
        profile: "personal",
    }
}

/// MET-1, MET-5, MET-7: every metric has its help and type lines, the
/// gauges read are on the page, and series come out in a stable order.
#[test]
fn the_page_has_every_metric_with_its_help_and_type() {
    let metrics = Metrics::default();
    let page = metrics.render(&gauges());
    for name in [
        "anet_build_info",
        "anet_uptime_seconds",
        "anet_requests_waiting",
        "anet_requests_in_flight",
        "anet_model_loaded",
        "anet_memory_budget_bytes",
        "anet_memory_reserved_bytes",
        "anet_threads",
        "anet_requests_total",
        "anet_request_duration_seconds",
        "anet_prompt_tokens_total",
        "anet_cached_prompt_tokens_total",
        "anet_completion_tokens_total",
        "anet_time_to_first_token_seconds",
        "anet_model_loads_total",
        "anet_model_unloads_total",
    ] {
        assert!(page.contains(&format!("# HELP {name} ")), "{name}");
        assert!(page.contains(&format!("# TYPE {name} ")), "{name}");
    }
    assert!(page.contains("anet_build_info{version=\"0.9.0\",profile=\"personal\"} 1\n"));
    assert!(page.contains("anet_requests_waiting 2\n"));
    let bge = page.find("anet_model_loaded{model=\"bge\"} 1").unwrap();
    let qwen = page.find("anet_model_loaded{model=\"qwen3\"} 1").unwrap();
    assert!(bge < qwen, "series are sorted");
    assert_eq!(
        page,
        metrics.render(&gauges()),
        "the page is the same twice"
    );
}

/// MET-3, MET-4, MET-6: what was counted shows by its labels.
#[test]
fn counts_show_under_their_labels() {
    let metrics = Metrics::default();
    metrics.observe_request("/v1/tasks/{task}/decisions", 200, Duration::from_millis(30));
    metrics.observe_request("/v1/tasks/{task}/decisions", 200, Duration::from_millis(70));
    metrics.observe_request(UNMATCHED_ROUTE, 404, Duration::from_millis(1));
    assert_eq!(metrics.answer_tokens("qwen3"), 0);
    metrics.model("qwen3").add_answered_prompt(100, 60);
    metrics.model("qwen3").add_answered_prompt(10, 0);
    for _ in 0..30 {
        metrics.model("qwen3").add_answer_token();
    }
    assert_eq!(metrics.answer_tokens("qwen3"), 30);
    assert_eq!(metrics.answer_tokens("never-asked"), 0);
    metrics.add_prompt_tokens("bge", 40);
    metrics.count_load("qwen3", "loaded");
    metrics.count_unload("qwen3", "idle");
    let page = metrics.render(&gauges());
    assert!(
        page.contains(
            "anet_requests_total{route=\"/v1/tasks/{task}/decisions\",status=\"200\"} 2\n"
        )
    );
    assert!(page.contains("anet_requests_total{route=\"unmatched\",status=\"404\"} 1\n"));
    assert!(page.contains("anet_prompt_tokens_total{model=\"qwen3\"} 110\n"));
    assert!(page.contains("anet_prompt_tokens_total{model=\"bge\"} 40\n"));
    assert!(page.contains("anet_cached_prompt_tokens_total{model=\"qwen3\"} 60\n"));
    assert!(page.contains("anet_completion_tokens_total{model=\"qwen3\"} 30\n"));
    assert!(page.contains("anet_model_loads_total{model=\"qwen3\",outcome=\"loaded\"} 1\n"));
    assert!(page.contains("anet_model_unloads_total{model=\"qwen3\",reason=\"idle\"} 1\n"));
    assert!(page.contains("anet_completion_tokens_total{model=\"bge\"} 0\n"));
    assert!(
        !page.contains("anet_time_to_first_token_seconds_count{model=\"bge\"}"),
        "a model that wrote no answer has no first-token series"
    );
}

/// MET-11: buckets are cumulative up to `+Inf`, with the sum and count.
#[test]
fn a_histogram_has_cumulative_buckets_a_sum_and_a_count() {
    let metrics = Metrics::default();
    let qwen = metrics.model("qwen3");
    qwen.observe_first_token(Duration::from_millis(40));
    qwen.observe_first_token(Duration::from_millis(300));
    qwen.observe_first_token(Duration::from_secs(500));
    let page = metrics.render(&gauges());
    let bucket = |bound: &str| {
        let line =
            format!("anet_time_to_first_token_seconds_bucket{{model=\"qwen3\",le=\"{bound}\"}} ");
        let start = page
            .find(&line)
            .unwrap_or_else(|| panic!("no {bound} bucket"))
            + line.len();
        page[start..]
            .lines()
            .next()
            .unwrap()
            .parse::<u64>()
            .unwrap()
    };
    assert_eq!(bucket("0.025"), 0);
    assert_eq!(bucket("0.05"), 1);
    assert_eq!(bucket("0.5"), 2);
    assert_eq!(bucket("120"), 2);
    assert_eq!(bucket("+Inf"), 3);
    assert!(page.contains("anet_time_to_first_token_seconds_sum{model=\"qwen3\"} 500.34\n"));
    assert!(page.contains("anet_time_to_first_token_seconds_count{model=\"qwen3\"} 3\n"));
}

/// MET-9: label values cannot break the format.
#[test]
fn label_values_are_escaped() {
    assert_eq!(escape_label("a\\b\"c\nd"), "a\\\\b\\\"c\\nd");
    let metrics = Metrics::default();
    metrics.add_prompt_tokens("odd\"name", 1);
    assert!(
        metrics
            .render(&gauges())
            .contains("anet_prompt_tokens_total{model=\"odd\\\"name\"} 1\n")
    );
}

/// MET-10: the page for 50 models and every route is written in under
/// 5 ms.
#[test]
fn a_large_page_is_written_quickly() {
    let metrics = Metrics::default();
    for model in 0..50 {
        let model = format!("model-{model}");
        let series = metrics.model(&model);
        series.add_answered_prompt(100, 10);
        series.add_answer_token();
        series.observe_first_token(Duration::from_millis(200));
        metrics.count_load(&model, "loaded");
    }
    for route in 0..60 {
        metrics.observe_request(
            &format!("/v1/route-{route}"),
            200,
            Duration::from_millis(15),
        );
    }
    let gauges = gauges();
    // The fastest of fifty writes is the writer's own cost: the test runs
    // beside other suites, whose model loads can take the CPU away from
    // any single write.
    let fastest = (0..50)
        .map(|_| {
            let started = std::time::Instant::now();
            let page = metrics.render(&gauges);
            let elapsed = started.elapsed();
            assert!(page.len() > 10_000);
            elapsed
        })
        .min()
        .unwrap();
    assert!(fastest < Duration::from_millis(5), "{fastest:?}");
}
