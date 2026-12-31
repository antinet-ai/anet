//! The service's metrics (specs/0150): counters and histograms filled on
//! the request path, written on demand in the Prometheus text format 0.0.4
//! (MET-1). A series is found or made under one short lock and then
//! updated; nothing is held across an await (MET-10).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

pub const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// MET-11: the upper bounds of the histograms' buckets, in seconds.
const BUCKETS: [f64; 14] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];

/// The route a request that matched none is counted under (MET-3).
pub const UNMATCHED_ROUTE: &str = "unmatched";

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Observations in fixed buckets, kept as counts so they only ever add.
/// The sum is kept in microseconds, which an atomic integer holds exactly.
#[derive(Default)]
struct Histogram {
    /// One count per bucket of `BUCKETS`, then the `+Inf` bucket.
    buckets: [AtomicU64; BUCKETS.len() + 1],
    sum_microseconds: AtomicU64,
    count: AtomicU64,
}

impl Histogram {
    fn observe(&self, elapsed: Duration) {
        let seconds = elapsed.as_secs_f64();
        let bucket = BUCKETS
            .iter()
            .position(|bound| seconds <= *bound)
            .unwrap_or(BUCKETS.len());
        self.buckets[bucket].fetch_add(1, Ordering::Relaxed);
        self.sum_microseconds.fetch_add(
            u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.count.fetch_add(1, Ordering::Relaxed);
    }
}

/// The values read when the page is served rather than kept (MET-5,
/// MET-7), so they can never drift from what `/v1/status` shows.
pub struct Gauges {
    pub waiting: u64,
    pub in_flight: Vec<(String, u32)>,
    pub loaded: Vec<String>,
    pub budget_bytes: u64,
    pub reserved_bytes: u64,
    pub threads: u32,
    pub uptime_seconds: u64,
    pub version: &'static str,
    pub profile: &'static str,
}

/// One route's series: its answers by HTTP status and their times, kept
/// under one entry so a request takes one lock to count (MET-10).
#[derive(Default)]
struct RouteSeries {
    answered_by_status: BTreeMap<u16, u64>,
    duration: Arc<Histogram>,
}

/// One model's series (MET-4). A request finds it under one short lock and
/// then only adds to its atomics, however many tokens its answer has.
#[derive(Default)]
pub struct ModelSeries {
    prompt_tokens: AtomicU64,
    cached_prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    first_token: Histogram,
}

impl ModelSeries {
    /// The prompt a chat answer read, counted when the answer ends.
    pub fn add_answered_prompt(&self, prompt: u32, cached: u32) {
        self.add_prompt_tokens(prompt);
        add_atomic(&self.cached_prompt_tokens, cached);
    }

    /// One token of an answer, counted as it is written and not when the
    /// answer ends, so that two readings a second apart differ by what was
    /// written in that second (specs/0199, TSC-35).
    pub fn add_answer_token(&self) {
        add_atomic(&self.completion_tokens, 1);
    }

    pub fn answer_tokens(&self) -> u64 {
        self.completion_tokens.load(Ordering::Relaxed)
    }

    /// The tokens an embeddings request or a rerank read.
    pub fn add_prompt_tokens(&self, prompt: u32) {
        add_atomic(&self.prompt_tokens, prompt);
    }

    /// The time from the service taking up a chat request to its first
    /// answer token.
    pub fn observe_first_token(&self, elapsed: Duration) {
        self.first_token.observe(elapsed);
    }
}

/// Picks one of a model's token counters, so the three are written alike.
type TokenCounter = fn(&ModelSeries) -> &AtomicU64;

fn add_atomic(counter: &AtomicU64, amount: u32) {
    counter.fetch_add(u64::from(amount), Ordering::Relaxed);
}

#[derive(Default)]
pub struct Metrics {
    routes: Mutex<BTreeMap<String, RouteSeries>>,
    models: Mutex<BTreeMap<String, Arc<ModelSeries>>>,
    loads: Mutex<BTreeMap<(String, &'static str), u64>>,
    unloads: Mutex<BTreeMap<(String, &'static str), u64>>,
}

fn add<K: Ord>(map: &Mutex<BTreeMap<K, u64>>, key: K, amount: u64) {
    let mut map = lock(map);
    let value = map.entry(key).or_insert(0);
    *value = value.saturating_add(amount);
}

impl Metrics {
    /// MET-3: `route` is the route's template, or `UNMATCHED_ROUTE`.
    pub fn observe_request(&self, route: &str, status: u16, elapsed: Duration) {
        let mut routes = lock(&self.routes);
        let series = routes.entry(route.to_string()).or_default();
        let answered = series.answered_by_status.entry(status).or_insert(0);
        *answered = answered.saturating_add(1);
        series.duration.observe(elapsed);
    }

    /// MET-4: the series of a model the store holds. A caller keeps it for
    /// the life of its answer, so the answer takes this one lock.
    pub fn model(&self, model: &str) -> Arc<ModelSeries> {
        let mut models = lock(&self.models);
        if let Some(found) = models.get(model) {
            return Arc::clone(found);
        }
        let made = Arc::new(ModelSeries::default());
        models.insert(model.to_string(), Arc::clone(&made));
        made
    }

    /// The answer tokens `model` has written since the service started;
    /// none for a model no answer was counted for. No series is made, so
    /// asking cannot make one (MET-8).
    pub fn answer_tokens(&self, model: &str) -> u64 {
        lock(&self.models)
            .get(model)
            .map_or(0, |series| series.answer_tokens())
    }

    /// MET-4: the tokens an embeddings request or a rerank read.
    pub fn add_prompt_tokens(&self, model: &str, prompt: u32) {
        self.model(model).add_prompt_tokens(prompt);
    }

    /// MET-6: `outcome` is `loaded` or `refused`.
    pub fn count_load(&self, model: &str, outcome: &'static str) {
        add(&self.loads, (model.to_string(), outcome), 1);
    }

    pub fn count_unload(&self, model: &str, reason: &'static str) {
        add(&self.unloads, (model.to_string(), reason), 1);
    }

    /// The page (MET-1, MET-5, MET-7, MET-9, MET-11).
    pub fn render(&self, gauges: &Gauges) -> String {
        let mut page = String::with_capacity(16 * 1024);
        let info = [("version", gauges.version), ("profile", gauges.profile)];
        header(
            &mut page,
            "anet_build_info",
            "gauge",
            "The engine's version and the site's profile",
        );
        sample(&mut page, "anet_build_info", &info, 1);
        header(
            &mut page,
            "anet_uptime_seconds",
            "gauge",
            "Seconds since the service started",
        );
        sample(&mut page, "anet_uptime_seconds", &[], gauges.uptime_seconds);
        header(
            &mut page,
            "anet_requests_waiting",
            "gauge",
            "Requests waiting for a model's turn",
        );
        sample(&mut page, "anet_requests_waiting", &[], gauges.waiting);
        header(
            &mut page,
            "anet_requests_in_flight",
            "gauge",
            "Requests a loaded model is computing",
        );
        let mut in_flight = gauges.in_flight.clone();
        in_flight.sort();
        for (model, count) in &in_flight {
            sample(
                &mut page,
                "anet_requests_in_flight",
                &[("model", model)],
                u64::from(*count),
            );
        }
        header(
            &mut page,
            "anet_model_loaded",
            "gauge",
            "1 for each loaded model",
        );
        let mut loaded = gauges.loaded.clone();
        loaded.sort();
        for model in &loaded {
            sample(&mut page, "anet_model_loaded", &[("model", model)], 1);
        }
        header(
            &mut page,
            "anet_memory_budget_bytes",
            "gauge",
            "The engine's memory budget",
        );
        sample(
            &mut page,
            "anet_memory_budget_bytes",
            &[],
            gauges.budget_bytes,
        );
        header(
            &mut page,
            "anet_memory_reserved_bytes",
            "gauge",
            "Memory reserved within the budget",
        );
        sample(
            &mut page,
            "anet_memory_reserved_bytes",
            &[],
            gauges.reserved_bytes,
        );
        header(
            &mut page,
            "anet_threads",
            "gauge",
            "Compute threads the engine may use",
        );
        sample(&mut page, "anet_threads", &[], u64::from(gauges.threads));

        self.write_routes(&mut page);
        self.write_models(&mut page);
        header(
            &mut page,
            "anet_model_loads_total",
            "counter",
            "Model loads, by model and outcome",
        );
        for ((model, outcome), count) in lock(&self.loads).iter() {
            sample(
                &mut page,
                "anet_model_loads_total",
                &[("model", model), ("outcome", outcome)],
                *count,
            );
        }
        header(
            &mut page,
            "anet_model_unloads_total",
            "counter",
            "Model unloads, by model and reason",
        );
        for ((model, reason), count) in lock(&self.unloads).iter() {
            sample(
                &mut page,
                "anet_model_unloads_total",
                &[("model", model), ("reason", reason)],
                *count,
            );
        }
        page
    }
}

impl Metrics {
    /// MET-3: requests by route and status, then their times by route.
    fn write_routes(&self, page: &mut String) {
        // Copied out so the page is written without holding the lock that
        // every request takes.
        let routes: Vec<(String, BTreeMap<u16, u64>, Arc<Histogram>)> = lock(&self.routes)
            .iter()
            .map(|(route, series)| {
                (
                    route.clone(),
                    series.answered_by_status.clone(),
                    Arc::clone(&series.duration),
                )
            })
            .collect();
        header(
            page,
            "anet_requests_total",
            "counter",
            "Requests answered, by route template and HTTP status",
        );
        for (route, answered_by_status, _) in &routes {
            for (status, count) in answered_by_status {
                let status = status.to_string();
                sample(
                    page,
                    "anet_requests_total",
                    &[("route", route), ("status", &status)],
                    *count,
                );
            }
        }
        header(
            page,
            "anet_request_duration_seconds",
            "histogram",
            "Time to answer a request, by route template",
        );
        for (route, _, duration) in &routes {
            write_histogram(
                page,
                "anet_request_duration_seconds",
                ("route", route),
                duration,
            );
        }
    }

    /// MET-4: tokens by model, then the first-token times of the models
    /// that wrote an answer.
    fn write_models(&self, page: &mut String) {
        let models: Vec<(String, Arc<ModelSeries>)> = lock(&self.models)
            .iter()
            .map(|(model, series)| (model.clone(), Arc::clone(series)))
            .collect();
        let counters: [(&str, &str, TokenCounter); 3] = [
            (
                "anet_prompt_tokens_total",
                "Prompt tokens read, by model",
                |series| &series.prompt_tokens,
            ),
            (
                "anet_cached_prompt_tokens_total",
                "Prompt tokens taken from the context instead of read, by model",
                |series| &series.cached_prompt_tokens,
            ),
            (
                "anet_completion_tokens_total",
                "Answer tokens written, by model",
                |series| &series.completion_tokens,
            ),
        ];
        for (name, help, counter) in counters {
            header(page, name, "counter", help);
            for (model, series) in &models {
                sample(
                    page,
                    name,
                    &[("model", model)],
                    counter(series).load(Ordering::Relaxed),
                );
            }
        }
        header(
            page,
            "anet_time_to_first_token_seconds",
            "histogram",
            "Time from taking up a chat request to its first answer token, by model",
        );
        for (model, series) in &models {
            // An embedding model or a reranker writes no answer, so it has
            // no first-token series.
            if series.first_token.count.load(Ordering::Relaxed) > 0 {
                write_histogram(
                    page,
                    "anet_time_to_first_token_seconds",
                    ("model", model),
                    &series.first_token,
                );
            }
        }
    }
}

fn header(page: &mut String, name: &str, kind: &str, help: &str) {
    // Writing to a String cannot fail.
    let _ = writeln!(page, "# HELP {name} {help}\n# TYPE {name} {kind}");
}

fn sample(page: &mut String, name: &str, labels: &[(&str, &str)], value: u64) {
    page.push_str(name);
    write_labels(page, labels);
    let _ = writeln!(page, " {value}");
}

fn write_labels(page: &mut String, labels: &[(&str, &str)]) {
    if labels.is_empty() {
        return;
    }
    page.push('{');
    for (position, (name, value)) in labels.iter().enumerate() {
        if position > 0 {
            page.push(',');
        }
        page.push_str(name);
        page.push_str("=\"");
        page.push_str(&escape_label(value));
        page.push('"');
    }
    page.push('}');
}

/// MET-9: a backslash, a double quote and a line feed are escaped.
fn escape_label(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            other => escaped.push(other),
        }
    }
    escaped
}

/// A histogram's `_bucket`, `_sum` and `_count` lines for one series
/// (MET-11), the buckets cumulative up to `+Inf`.
fn write_histogram(page: &mut String, name: &str, label: (&str, &str), histogram: &Histogram) {
    let bucket_name = format!("{name}_bucket");
    let mut cumulative = 0u64;
    for (index, count) in histogram.buckets.iter().enumerate() {
        cumulative = cumulative.saturating_add(count.load(Ordering::Relaxed));
        let bound = BUCKETS
            .get(index)
            .map_or_else(|| "+Inf".to_string(), ToString::to_string);
        sample(page, &bucket_name, &[label, ("le", &bound)], cumulative);
    }
    let sum = histogram.sum_microseconds.load(Ordering::Relaxed) as f64 / 1e6;
    page.push_str(name);
    page.push_str("_sum");
    write_labels(page, &[label]);
    let _ = writeln!(page, " {sum}");
    sample(
        page,
        &format!("{name}_count"),
        &[label],
        histogram.count.load(Ordering::Relaxed),
    );
}

#[cfg(test)]
#[path = "metrics_tests.rs"]
mod tests;
