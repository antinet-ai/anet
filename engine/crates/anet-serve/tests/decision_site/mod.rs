//! The decision suite's site (specs/0023): the records stream, the
//! runtime and sensor bundles, the settings, and the signals its cases are
//! cut from. Shared by `decisions.rs` and `python_sdk_decisions.rs`, each its
//! own process, since the decision runtime loads once per process.
// Each test binary uses part of it, as with `common`.
#![allow(dead_code)]

use crate::common::{Running, config, import_bundle, site_directory};
use anet_decide::{Platform, write_runtime_bundle};
use anet_records::DecisionRecords;
use anet_sensors::{PatternTask, TASK_NAME, WINDOW_LENGTH};
use anet_serve::{ServeConfig, TaskRegistration};
use anet_test_support::SignedModelSite as Site;
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole, Settings};
use chrono::{DateTime, TimeZone, Utc};
use std::path::PathBuf;
use std::sync::Arc;

pub const OPENVINO_DIR_VARIABLE: &str = "ANET_TEST_OPENVINO_DIR";
pub const SENSOR_MODEL_DIR_VARIABLE: &str = "ANET_TEST_SENSOR_MODEL_DIR";
pub const BUNDLE_FILES: [&str; 3] = ["model.xml", "model.bin", "provenance.json"];
pub const MODEL_ALLOWANCE: u64 = 256 << 20;
pub const REFERENCE_SAMPLES: usize = 2048;
pub const THRESHOLD: f64 = 0.5;
pub const EXPLANATION_MODEL: &str = "test-model";

pub fn directory_from(variable: &str, what: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(variable).unwrap_or_else(|| panic!("Set {variable} to {what}")))
}

/// xorshift64* with Box-Muller, as the sensor tests use.
pub struct Noise(pub u64);

impl Noise {
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (bits >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let first = self.uniform().max(f64::MIN_POSITIVE);
        let second = self.uniform();
        (-2.0 * first.ln()).sqrt() * (std::f64::consts::TAU * second).cos()
    }
}

pub fn signal(noise: &mut Noise, count: usize, start: usize) -> Vec<f32> {
    (start..start + count)
        .map(|index| {
            let phase = std::f64::consts::TAU * index as f64 / 64.0;
            (10.0 + 3.0 * phase.sin() + 0.2 * noise.normal()) as f32
        })
        .collect()
}

pub fn at(minute: u32) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 11, 6, 10, minute, 0).unwrap()
}

/// The reference series, a window that continues it and a window whose
/// last 40 samples carry a burst of ±6.
pub struct Signals {
    pub reference: Vec<f32>,
    pub normal: Vec<f32>,
    pub burst: Vec<f32>,
}

pub fn signals() -> Signals {
    let mut noise = Noise(0x9E37_79B9_7F4A_7C15);
    let reference = signal(&mut noise, REFERENCE_SAMPLES, 0);
    let normal = signal(&mut noise, WINDOW_LENGTH, REFERENCE_SAMPLES);
    let mut burst = signal(&mut noise, WINDOW_LENGTH, REFERENCE_SAMPLES + WINDOW_LENGTH);
    for sample in &mut burst[WINDOW_LENGTH - 40..] {
        *sample += if noise.uniform() < 0.5 { -6.0 } else { 6.0 };
    }
    Signals {
        reference,
        normal,
        burst,
    }
}

/// Every sensor name the service tests send, each with the same reference.
pub const TEST_SENSORS: [&str; 7] = [
    "TIC-101",
    "MARKER-SENSOR-5e2d",
    "rust-sdk-sensor",
    "python-sdk-sensor",
    "node-sdk-sensor",
    "dotnet-sdk-sensor",
    "cpp-sdk-sensor",
];

pub fn task_config(reference: &[f32]) -> serde_json::Value {
    let floors: Vec<serde_json::Value> = TEST_SENSORS
        .iter()
        .map(|sensor| serde_json::json!({ "sensor": sensor, "reference": reference, "scale": 1.0 }))
        .collect();
    serde_json::json!({
        "floors": floors,
        "bands": { "medium": 2.0, "high": 5.0 },
        "modes": { "forecast": true, "time": true, "frequency": false }
    })
}

pub fn task_settings(reference: &[f32], threshold: f64) -> serde_json::Value {
    serde_json::json!({
        "threshold": threshold,
        "model_allowance_bytes": MODEL_ALLOWANCE,
        "config": task_config(reference)
    })
}

pub fn case(sensor: &str, minute: u32, samples: &[f32]) -> serde_json::Value {
    serde_json::json!({
        "case": {
            "sensor": sensor,
            "next_sample_time": at(minute).to_rfc3339(),
            "samples": samples
        }
    })
}

/// A site with the records stream, the runtime and sensor bundles, and
/// the settings `configure` leaves (VEN-3).
pub struct DecisionSite {
    pub site: Site,
    pub records_directory: PathBuf,
}

impl DecisionSite {
    pub fn prepare(configure: impl FnOnce(&mut Settings)) -> Self {
        let site = Site::prepare(|fixture| {
            let mut settings = fixture.control.settings();
            configure(&mut settings);
            fixture
                .control
                .set_settings(&fixture.configure_admin, settings)
                .unwrap();
        });
        let records_directory = site_directory(&site, "records");
        {
            let opened = site.open();
            DecisionRecords::create(
                &records_directory,
                Site::site_key(),
                30,
                Arc::clone(&opened.access),
            )
            .unwrap();
        }
        let runtime_source = site.workspace.path().join("runtime-source");
        write_runtime_bundle(
            &directory_from(OPENVINO_DIR_VARIABLE, "the unpacked OpenVINO archive"),
            Platform::host().unwrap(),
            anet_decide::DeviceSet::CPU_ONLY,
            &runtime_source,
        )
        .unwrap();
        import_bundle(
            &site,
            &runtime_source,
            &BundleSpec {
                role: ModelRole::inference_runtime(),
                kind: BundleKind::Base,
                version: 1,
                base_bundle: None,
                entry: "runtime.json".to_string(),
            },
        );
        let model_source = site_directory(&site, "sensor-source");
        let export = directory_from(SENSOR_MODEL_DIR_VARIABLE, "the exported sensor model");
        for name in BUNDLE_FILES {
            std::fs::copy(export.join(name), model_source.join(name)).unwrap();
        }
        import_bundle(
            &site,
            &model_source,
            &BundleSpec {
                role: ModelRole::new(TASK_NAME).unwrap(),
                kind: BundleKind::Base,
                version: 1,
                base_bundle: None,
                entry: "model.xml".to_string(),
            },
        );
        Self {
            site,
            records_directory,
        }
    }

    pub fn config(&self) -> ServeConfig {
        let mut config = config(&self.site, 16 << 30);
        config.records_directory = Some(self.records_directory.clone());
        config.tasks = vec![TaskRegistration::of::<PatternTask>()];
        config
    }
}

/// Changes the site's settings as the ConfigureAdmin, over the socket.
pub async fn put_settings(running: &Running, change: impl FnOnce(&mut serde_json::Value)) {
    let mut admin = running.connect().await;
    admin.login("configure-admin").await;
    let (status, mut settings) = admin.request("GET", "/v1/settings", None).await;
    assert_eq!(status, 200, "{settings}");
    change(&mut settings);
    let (status, body) = admin.request("PUT", "/v1/settings", Some(settings)).await;
    assert_eq!(status, 200, "{body}");
}
