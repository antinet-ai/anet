//! specs/0126, MOE-17, MOE-18 and MOE-20 in worker mode on Linux: a worker
//! that reads the model's sealed copy holds none of it, and the service
//! lets go of its own once the worker says so. The service is this test
//! process, so its open files are checked here, in a binary of one test,
//! where no other test holds a sealed copy. Needs `TEST_MODEL`; with
//! `ANET_TEST_WORKER_CGROUP` the worker also runs under its cap.

mod common;

#[cfg(target_os = "linux")]
mod linux {
    use super::common::{self, Running, events_named};
    use anet_serve::WorkerConfig;
    use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
    use std::path::PathBuf;

    /// The name `anet-trust` gives every sealed copy it makes.
    const SEALED_COPY: &str = "memfd:anet-bundle-file";

    fn sealed_copies_open(process_id: u32) -> usize {
        std::fs::read_dir(format!("/proc/{process_id}/fd"))
            .unwrap()
            .filter_map(|entry| std::fs::read_link(entry.unwrap().path()).ok())
            .filter(|target| target.to_string_lossy().contains(SEALED_COPY))
            .count()
    }

    #[tokio::test]
    async fn a_worker_that_reads_the_copy_leaves_no_copy_open() {
        let site = Site::prepare(|_| {});
        let mut config = common::config(&site, 16 << 30);
        config.worker = Some(WorkerConfig {
            executable: PathBuf::from(env!("CARGO_BIN_EXE_anet-worker")),
            cgroup_directory: std::env::var_os("ANET_TEST_WORKER_CGROUP").map(PathBuf::from),
        });
        let running = Running::start(config).await;
        let (status, body) = running
            .connect()
            .await
            .request(
                "POST",
                "/v1/chat/completions",
                Some(serde_json::json!({
                    "model": MODEL_NAME,
                    "messages": [{ "role": "user", "content": "Say hello." }],
                    "max_tokens": 4,
                    "temperature": 0,
                    "chat_template_kwargs": { "enable_thinking": false }
                })),
            )
            .await;
        assert_eq!(status, 200, "{body}");
        if !common::build_repacks_the_test_model() {
            // Nothing is repacked, so the worker maps the copy and the
            // service keeps it (MOE-17, WRK-5); the read path is not here.
            println!("this build repacks none of the test model's weights");
            running.stop().await;
            return;
        }

        let started = events_named(&site, &running.log, "worker_started");
        let worker = u32::try_from(started[0]["fields"]["process"].as_u64().unwrap()).unwrap();
        let maps = std::fs::read_to_string(format!("/proc/{worker}/maps")).unwrap();
        assert!(
            !maps.contains(SEALED_COPY),
            "the worker still maps a sealed copy"
        );
        assert_eq!(
            sealed_copies_open(worker),
            0,
            "the worker holds a sealed copy"
        );
        assert_eq!(
            sealed_copies_open(std::process::id()),
            0,
            "the service still holds the sealed copy of a model its worker read"
        );
        let loaded = events_named(&site, &running.log, "model_loaded");
        assert_eq!(
            loaded[0]["fields"]["model_file_mapped"], false,
            "{loaded:?}"
        );
        running.stop().await;
    }
}
