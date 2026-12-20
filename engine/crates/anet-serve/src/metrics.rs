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

#[derive(Default)]
pub struct Metrics {
    requests: Mutex<BTreeMap<(String, u16), u64>>,
    request_seconds: Mutex<BTreeMap<String, Arc<Histogram>>>,
    prompt_tokens: Mutex<BTreeMap<String, u64>>,
    cached_prompt_tokens: Mutex<BTreeMap<String, u64>>,
    completion_tokens: Mutex<BTreeMap<String, u64>>,
    first_token_seconds: Mutex<BTreeMap<String, Arc<Histogram>>>,
    loads: Mutex<BTreeMap<(String, &'static str), u64>>,
    unloads: Mutex<BTreeMap<(String, &'static str), u64>>,
}

fn add<K: Ord>(map: &Mutex<BTreeMap<K, u64>>, key: K, amount: u64) {
    let mut map = lock(map);
    let value = map.entry(key).or_insert(0);
    *value = value.saturating_add(amount);
}

fn histogram(map: &Mutex<BTreeMap<String, Arc<Histogram>>>, key: &str) -> Arc<Histogram> {
    let mut map = lock(map);
    if let Some(found) = map.get(key) {
        return Arc::clone(found);
    }
    let made = Arc::new(Histogram::default());
    map.insert(key.to_string(), Arc::clone(&made));
    made
}

impl Metrics {
    /// MET-3: `route` is the route's template, or `UNMATCHED_ROUTE`.
    pub fn observe_request(&self, route: &str, status: u16, elapsed: Duration) {
        add(&self.requests, (route.to_string(), status), 1);
        histogram(&self.request_seconds, route).observe(elapsed);
    }

    /// MET-4: a finished chat answer's tokens.
    pub fn add_answer_tokens(&self, model: &str, prompt: u32, cached: u32, completion: u32) {
        add(&self.prompt_tokens, model.to_string(), u64::from(prompt));
        add(
            &self.cached_prompt_tokens,
            model.to_string(),
            u64::from(cached),
        );
        add(
            &self.completion_tokens,
            model.to_string(),
            u64::from(completion),
        );
    }

    /// MET-4: the tokens an embeddings request or a rerank read.
    pub fn add_prompt_tokens(&self, model: &str, prompt: u32) {
        add(&self.prompt_tokens, model.to_string(), u64::from(prompt));
    }

    /// MET-4: the time from the service taking up a chat request to its
    /// first answer token.
    pub fn observe_first_token(&self, model: &str, elapsed: Duration) {
        histogram(&self.first_token_seconds, model).observe(elapsed);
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

        header(
            &mut page,
            "anet_requests_total",
            "counter",
            "Requests answered, by route template and HTTP status",
        );
        for ((route, status), count) in lock(&self.requests).iter() {
            let status = status.to_string();
            sample(
                &mut page,
                "anet_requests_total",
                &[("route", route), ("status", &status)],
                *count,
            );
        }
        histograms(
            &mut page,
            "anet_request_duration_seconds",
            "Time to answer a request, by route template",
            "route",
            &self.request_seconds,
        );
        counters(
            &mut page,
            "anet_prompt_tokens_total",
            "Prompt tokens read, by model",
            &self.prompt_tokens,
        );
        counters(
            &mut page,
            "anet_cached_prompt_tokens_total",
            "Prompt tokens taken from the context instead of read, by model",
            &self.cached_prompt_tokens,
        );
        counters(
            &mut page,
            "anet_completion_tokens_total",
            "Answer tokens written, by model",
            &self.completion_tokens,
        );
        histograms(
            &mut page,
            "anet_time_to_first_token_seconds",
            "Time from taking up a chat request to its first answer token, by model",
            "model",
            &self.first_token_seconds,
        );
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

fn counters(page: &mut String, name: &str, help: &str, map: &Mutex<BTreeMap<String, u64>>) {
    header(page, name, "counter", help);
    for (model, count) in lock(map).iter() {
        sample(page, name, &[("model", model)], *count);
    }
}

fn histograms(
    page: &mut String,
    name: &str,
    help: &str,
    label: &str,
    map: &Mutex<BTreeMap<String, Arc<Histogram>>>,
) {
    header(page, name, "histogram", help);
    let series: Vec<(String, Arc<Histogram>)> = lock(map)
        .iter()
        .map(|(key, histogram)| (key.clone(), Arc::clone(histogram)))
        .collect();
    let bucket_name = format!("{name}_bucket");
    for (key, histogram) in &series {
        let mut cumulative = 0u64;
        for (index, count) in histogram.buckets.iter().enumerate() {
            cumulative = cumulative.saturating_add(count.load(Ordering::Relaxed));
            let bound = BUCKETS
                .get(index)
                .map_or_else(|| "+Inf".to_string(), ToString::to_string);
            sample(
                page,
                &bucket_name,
                &[(label, key), ("le", &bound)],
                cumulative,
            );
        }
        let sum = histogram.sum_microseconds.load(Ordering::Relaxed) as f64 / 1e6;
        page.push_str(name);
        page.push_str("_sum");
        write_labels(page, &[(label, key)]);
        let _ = writeln!(page, " {sum}");
        sample(
            page,
            &format!("{name}_count"),
            &[(label, key)],
            histogram.count.load(Ordering::Relaxed),
        );
    }
}

#[cfg(test)]
#[path = "metrics_tests.rs"]
mod tests;
