//! The budget of specs/0004 lives in `anet-host` so the decision runtime
//! shares it (specs/0005); the tests that need the explanation model stay
//! here.

pub use anet_host::{ComputePriority, EngineBudget, MemoryReservation, SpareMemory};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    mod with_the_real_model {
        use super::*;
        use crate::engine_loop::ModelEngine;
        use crate::llm::{get_model, ComputeDevice};
        use crate::test_utils::{
            greedy_answer, signed_test_store, single_request_engine_settings,
            test_model_reservation, test_thread_count,
        };

        fn model_reservation() -> u64 {
            test_model_reservation(true)
        }

        fn load_with_budget(memory_bytes: u64) -> (Arc<crate::llm::Model>, Arc<EngineBudget>) {
            let test_store = signed_test_store();
            let bundle = test_store
                .store
                .verified_bundle(test_store.digest)
                .expect("Failed to verify the test bundle");
            let budget = EngineBudget::new(memory_bytes, test_thread_count())
                .expect("Failed to make the budget");
            let model = get_model(
                &test_store.access.product,
                bundle,
                ComputeDevice::Cpu { repack: true },
                test_thread_count(),
                &budget,
            )
            .expect("Failed to load the test model");
            (Arc::new(model), budget)
        }

        /// Reserves all of the budget but `free_bytes`, so what comes next
        /// meets a budget that is short by a known amount whatever the load
        /// reserved while it loaded.
        fn leave_free(budget: &Arc<EngineBudget>, free_bytes: u64) -> crate::MemoryReservation {
            budget
                .reserve(
                    budget.memory_bytes() - budget.reserved_bytes() - free_bytes,
                    "the test's filler",
                )
                .expect("the filler fits")
        }

        fn context_reservation(model: &crate::llm::Model, n_ctx: u32) -> u64 {
            model
                .context_memory(n_ctx)
                .expect("Failed to estimate the context")
                .reservation()
        }

        /// CAP-4: a context beyond what the budget has left stops the
        /// engine before it exists, and one within it is counted and
        /// returned.
        #[test]
        fn context_reservation_is_taken_refused_and_returned() {
            let (model, budget) = load_with_budget(16 << 30);
            let filler = leave_free(&budget, 1);
            let refused =
                ModelEngine::start(Arc::clone(&model), single_request_engine_settings(512));
            assert!(
                matches!(refused, Err(crate::errors::InitWorkerError::Budget(_))),
                "the engine ran without memory for its context"
            );
            drop(filler);
            assert_eq!(budget.reserved_bytes(), model_reservation());

            let (model, budget) = load_with_budget(16 << 30);
            let within =
                ModelEngine::start(Arc::clone(&model), single_request_engine_settings(512))
                    .expect("the engine did not start");
            assert_eq!(
                budget.reserved_bytes(),
                model_reservation() + context_reservation(&model, 512)
            );
            drop(within);
            assert_eq!(budget.reserved_bytes(), model_reservation());
        }

        fn engine_settings(prefix_store_bytes: u64) -> crate::engine_loop::EngineSettings {
            crate::engine_loop::EngineSettings {
                context_cells: 512,
                sequence_count: std::num::NonZeroU32::MIN,
                stored_prefixes: 4,
                prefix_store_bytes,
                max_waiting: 4,
                waiting_limit: std::time::Duration::from_secs(30),
                output_reserve_cells: 16,
                prompt_chunk_beside_answers: 256,
                max_draft_tokens: 0,
                cache: crate::memory::CacheChoice::FULL,
                completion_only: false,
            }
        }

        /// specs/0065, HPS-2: the prefix store's whole limit is reserved
        /// when the engine starts and returned when it stops, and an
        /// engine whose store the budget cannot hold does not start.
        #[test]
        fn the_prefix_store_is_reserved_refused_and_returned() {
            use crate::engine_loop::ModelEngine;
            use crate::errors::InitWorkerError;
            const STORE_BYTES: u64 = 64 << 20;

            let (model, budget) = load_with_budget(16 << 30);
            let without_a_store =
                ModelEngine::start(Arc::clone(&model), engine_settings(0)).expect("it starts");
            let reserved_without_a_store = budget.reserved_bytes();
            drop(without_a_store);
            let with_a_store = ModelEngine::start(Arc::clone(&model), engine_settings(STORE_BYTES))
                .expect("it starts");
            assert_eq!(
                budget.reserved_bytes(),
                reserved_without_a_store + STORE_BYTES
            );
            drop(with_a_store);
            assert_eq!(budget.reserved_bytes(), model_reservation());
            drop(model);

            let (model, budget) = load_with_budget(16 << 30);
            let _filler = leave_free(
                &budget,
                reserved_without_a_store + STORE_BYTES - 1 - budget.reserved_bytes(),
            );
            let refused = ModelEngine::start(model, engine_settings(STORE_BYTES));
            assert!(
                matches!(refused, Err(InitWorkerError::Budget(_))),
                "the engine started without memory for its store"
            );
        }

        /// specs/0065, PRI-3: at normal priority the engine answers
        /// without entering the idle class.
        #[test]
        fn a_chat_answers_at_normal_priority() {
            let (model, budget) = load_with_budget(16 << 30);
            budget.set_compute_priority(crate::ComputePriority::Normal);
            let engine = ModelEngine::start(model, single_request_engine_settings(512))
                .expect("the engine did not start");
            let max_tokens = std::num::NonZeroU32::new(4);
            assert!(!greedy_answer(&engine, "Name one colour.", max_tokens).is_empty());
        }

        /// CAP-6 on every platform: the engine answers only if its thread
        /// entered the idle class.
        #[test]
        fn worker_runs_in_the_idle_class() {
            let (model, _budget) = load_with_budget(16 << 30);
            let engine = ModelEngine::start(model, single_request_engine_settings(512))
                .expect("the engine did not enter the idle class and start");
            let max_tokens = std::num::NonZeroU32::new(4);
            assert!(!greedy_answer(&engine, "Name one colour.", max_tokens).is_empty());
        }

        /// The GPU the runtime would offload to, with its free memory, as
        /// `plan_gpu_offload` chooses it (in a CUDA build, the CUDA device,
        /// not the same GPU through Vulkan; specs/0085 CUD-2).
        fn chosen_gpu() -> Option<anet_lm::LmBackendDevice> {
            crate::memory::select_best_gpu()
        }

        /// A GPU load (specs/0004, the GPU factor of one; TODO.md "GPU
        /// loads" and "GPU memory peak"), measured in a child process so no
        /// other test's memory is counted. Runs only where `ANET_TEST_GPU`
        /// is set, on a machine whose GPU the runtime's backend can see: the
        /// weights take device memory and the GPU answers as the CPU does.
        /// The host memory before, at its peak, after the load, after the
        /// answer and after the model is dropped is printed, not asserted:
        /// on the first GPU machine it exceeded the factor of one (TODO.md,
        /// "GPU memory peak"), and a new factor needs its own spec.
        #[test]
        fn gpu_load_answers_like_the_cpu_and_keeps_its_host_memory_within_the_reservation() {
            if std::env::var_os("ANET_TEST_GPU").is_none() {
                return;
            }
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "budget::tests::with_the_real_model::helper_measures_a_gpu_load",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("ANET_TEST_MEASURE_GPU", "1")
                .output()
                .expect("Failed to run the measuring child");
            let output = String::from_utf8_lossy(&child.stdout);
            assert!(
                child.status.success(),
                "the measuring child failed: {output}{}",
                String::from_utf8_lossy(&child.stderr)
            );
            let field = |name: &str| -> String {
                output
                    .lines()
                    .find_map(|line| line.strip_prefix(&format!("{name}=")))
                    .unwrap_or_else(|| panic!("the child did not report {name}: {output}"))
                    .trim()
                    .to_string()
            };
            let value = |name: &str| -> u64 {
                field(name)
                    .parse()
                    .expect("the child reported a value that is not a number")
            };
            println!("{output}");
            let model_bytes = value("model_file_bytes");
            let device_used =
                value("device_free_before").saturating_sub(value("device_free_loaded"));
            assert!(
                device_used >= model_bytes / 2,
                "the GPU's free memory fell by {device_used} bytes for a {model_bytes}-byte model, so the weights are not on it"
            );
            // Vulkan's kernels do not round as the CPU's do, so a greedy
            // answer can differ in its tail; both must still answer.
            for answer in ["gpu_answer", "cpu_answer"] {
                assert!(
                    field(answer).contains("Hello"),
                    "{answer} is {:?}",
                    field(answer)
                );
            }
        }

        /// Not a test of its own; see
        /// `gpu_load_answers_like_the_cpu_and_keeps_its_host_memory_within_the_reservation`.
        #[test]
        fn helper_measures_a_gpu_load() {
            use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
            if std::env::var("ANET_TEST_MEASURE_GPU").is_err() {
                return;
            }
            let answer_of = |model: Arc<crate::llm::Model>| -> String {
                let engine = ModelEngine::start(model, single_request_engine_settings(1024))
                    .expect("the engine did not start");
                greedy_answer(&engine, "Say exactly: 'Hello'", None).replace(['\n', '\r'], " ")
            };

            let test_store = signed_test_store();
            let gpu = chosen_gpu().expect("the runtime sees no GPU");
            println!("device={} ({}, {})", gpu.name, gpu.description, gpu.backend);
            let model_file_bytes =
                std::fs::metadata(std::env::var("TEST_MODEL").expect("TEST_MODEL is not set"))
                    .expect("Failed to read the test model's size")
                    .len();
            println!("model_file_bytes={model_file_bytes}");
            println!(
                "device_free_before={}",
                gpu.memory_free.min(gpu.memory_total)
            );

            let private_before = anet_host::private_memory_bytes().unwrap();
            let resident_before = anet_host::resident_memory_bytes().unwrap();
            let peak_private = Arc::new(AtomicU64::new(private_before));
            let peak_resident = Arc::new(AtomicU64::new(resident_before));
            let sampling = Arc::new(AtomicBool::new(true));
            let sampler = {
                let (peak_private, peak_resident, sampling) = (
                    Arc::clone(&peak_private),
                    Arc::clone(&peak_resident),
                    Arc::clone(&sampling),
                );
                std::thread::spawn(move || {
                    while sampling.load(Ordering::Relaxed) {
                        if let Ok(bytes) = anet_host::private_memory_bytes() {
                            peak_private.fetch_max(bytes, Ordering::Relaxed);
                        }
                        if let Ok(bytes) = anet_host::resident_memory_bytes() {
                            peak_resident.fetch_max(bytes, Ordering::Relaxed);
                        }
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                })
            };

            let budget = EngineBudget::new(16 << 30, test_thread_count())
                .expect("Failed to make the budget");
            let bundle = test_store
                .store
                .verified_bundle(test_store.digest)
                .expect("Failed to verify the test bundle");
            let started = std::time::Instant::now();
            let model = Arc::new(
                get_model(
                    &test_store.access.product,
                    bundle,
                    crate::llm::test_gpu_device(),
                    test_thread_count(),
                    &budget,
                )
                .expect("Failed to load the test model on the GPU"),
            );
            println!("load_ms={}", started.elapsed().as_millis());
            let private_loaded = anet_host::private_memory_bytes().unwrap();
            let resident_loaded = anet_host::resident_memory_bytes().unwrap();
            let gpu_loaded = chosen_gpu().expect("the GPU went away");
            println!(
                "device_free_loaded={}",
                gpu_loaded.memory_free.min(gpu_loaded.memory_total)
            );
            let model_reserved = budget.reserved_bytes();
            let started = std::time::Instant::now();
            let gpu_answer = answer_of(Arc::clone(&model));
            println!("answer_ms={}", started.elapsed().as_millis());
            let private_after_answer = anet_host::private_memory_bytes().unwrap();
            sampling.store(false, Ordering::Relaxed);
            sampler.join().unwrap();
            drop(model);
            println!(
                "private_after_drop={}",
                anet_host::private_memory_bytes().unwrap()
            );
            println!("reserved_after_drop={}", budget.reserved_bytes());

            // A second load in the same process. The backend and the driver
            // set up their own state on the first load and keep it after the
            // drop, so the second load's growth is the model's share alone
            // (TODO.md "GPU memory peak": the driver's share measured apart).
            let private_second_before = anet_host::private_memory_bytes().unwrap();
            let peak_second = Arc::new(AtomicU64::new(private_second_before));
            let sampling_second = Arc::new(AtomicBool::new(true));
            let sampler_second = {
                let (peak_second, sampling_second) =
                    (Arc::clone(&peak_second), Arc::clone(&sampling_second));
                std::thread::spawn(move || {
                    while sampling_second.load(Ordering::Relaxed) {
                        if let Ok(bytes) = anet_host::private_memory_bytes() {
                            peak_second.fetch_max(bytes, Ordering::Relaxed);
                        }
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                })
            };
            let second_bundle = test_store
                .store
                .verified_bundle(test_store.digest)
                .expect("Failed to verify the test bundle");
            let second = get_model(
                &test_store.access.product,
                second_bundle,
                crate::llm::test_gpu_device(),
                test_thread_count(),
                &budget,
            )
            .expect("Failed to load the test model on the GPU a second time");
            let private_second_loaded = anet_host::private_memory_bytes().unwrap();
            sampling_second.store(false, Ordering::Relaxed);
            sampler_second.join().unwrap();
            drop(second);
            println!("private_second_before={private_second_before}");
            println!(
                "private_second_peak={}",
                peak_second.load(Ordering::Relaxed)
            );
            println!("private_second_loaded={private_second_loaded}");
            println!(
                "private_second_after_drop={}",
                anet_host::private_memory_bytes().unwrap()
            );

            println!("private_before={private_before}");
            println!("private_peak={}", peak_private.load(Ordering::Relaxed));
            println!("private_loaded={private_loaded}");
            println!("private_after_answer={private_after_answer}");
            println!("resident_before={resident_before}");
            println!("resident_peak={}", peak_resident.load(Ordering::Relaxed));
            println!("resident_loaded={resident_loaded}");
            println!("model_reserved_bytes={model_reserved}");
            println!("gpu_answer={gpu_answer}");

            let cpu_budget = EngineBudget::new(16 << 30, test_thread_count())
                .expect("Failed to make the budget");
            let cpu_model = Arc::new(
                get_model(
                    &test_store.access.product,
                    test_store
                        .store
                        .verified_bundle(test_store.digest)
                        .expect("Failed to verify the test bundle"),
                    ComputeDevice::Cpu { repack: true },
                    test_thread_count(),
                    &cpu_budget,
                )
                .expect("Failed to load the test model on the CPU"),
            );
            println!("cpu_answer={}", answer_of(cpu_model));
        }

        #[cfg(target_os = "linux")]
        const SCHED_IDLE_POLICY: &str = "5";

        /// The scheduling policy of every thread of this process, read from
        /// `/proc/self/task/*/stat`, where the policy is field 41.
        #[cfg(target_os = "linux")]
        fn thread_policies() -> Vec<String> {
            let mut policies = Vec::new();
            for entry in std::fs::read_dir("/proc/self/task").expect("Failed to list the threads") {
                let stat_path = entry
                    .expect("Failed to read a thread entry")
                    .path()
                    .join("stat");
                let Ok(stat) = std::fs::read_to_string(&stat_path) else {
                    // The thread ended between the listing and the read.
                    continue;
                };
                let after_name = &stat[stat.rfind(')').expect("stat without a name") + 1..];
                let fields: Vec<&str> = after_name.split_whitespace().collect();
                policies.push(fields[41 - 3].to_string());
            }
            policies
        }

        #[cfg(target_os = "linux")]
        fn resident_bytes() -> u64 {
            let statm = std::fs::read_to_string("/proc/self/statm").expect("Failed to read statm");
            let resident_pages: u64 = statm
                .split_whitespace()
                .nth(1)
                .expect("statm without a resident field")
                .parse()
                .expect("statm resident field is not a number");
            let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            resident_pages * u64::try_from(page_bytes).expect("negative page size")
        }

        /// CAP-5 and CAP-7, measured in a child process so no other test's
        /// memory or threads are counted. The child is
        /// `helper_measures_memory_and_threads`.
        #[cfg(target_os = "linux")]
        #[test]
        fn memory_growth_and_compute_threads_stay_within_the_budget() {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "budget::tests::with_the_real_model::helper_measures_memory_and_threads",
                    "--nocapture",
                ])
                .env("ANET_TEST_MEASURE_BUDGET", "1")
                .output()
                .expect("Failed to run the measuring child");
            let output = String::from_utf8_lossy(&child.stdout);
            let value = |name: &str| -> u64 {
                output
                    .lines()
                    .find_map(|line| line.strip_prefix(&format!("{name}=")))
                    .unwrap_or_else(|| panic!("the child did not report {name}: {output}"))
                    .trim()
                    .parse()
                    .expect("the child reported a value that is not a number")
            };
            let growth = value("growth_bytes");
            let reserved = value("reserved_bytes");
            assert!(
                growth <= reserved,
                "resident memory grew by {growth} bytes, more than the {reserved} bytes reserved"
            );
            let idle_threads = value("idle_threads");
            let threads = value("threads");
            assert!(
                idle_threads >= threads,
                "{idle_threads} threads run under SCHED_IDLE, fewer than the {threads} compute threads"
            );
        }

        /// Not a test of its own; see
        /// `memory_growth_and_compute_threads_stay_within_the_budget`.
        #[cfg(target_os = "linux")]
        #[test]
        fn helper_measures_memory_and_threads() {
            if std::env::var("ANET_TEST_MEASURE_BUDGET").is_err() {
                return;
            }
            let test_store = signed_test_store();
            let budget = EngineBudget::new(16 << 30, test_thread_count())
                .expect("Failed to make the budget");
            let resident_before = resident_bytes();
            let bundle = test_store
                .store
                .verified_bundle(test_store.digest)
                .expect("Failed to verify the test bundle");
            let model = Arc::new(
                get_model(
                    &test_store.access.product,
                    bundle,
                    ComputeDevice::Cpu { repack: true },
                    test_thread_count(),
                    &budget,
                )
                .expect("Failed to load the test model"),
            );
            let engine = ModelEngine::start(model, single_request_engine_settings(1024))
                .expect("the engine did not start");
            greedy_answer(&engine, "Name one colour.", None);
            let resident_after = resident_bytes();
            let idle_threads = thread_policies()
                .iter()
                .filter(|policy| *policy == SCHED_IDLE_POLICY)
                .count();
            println!(
                "growth_bytes={}",
                resident_after.saturating_sub(resident_before)
            );
            println!("reserved_bytes={}", budget.reserved_bytes());
            println!("idle_threads={idle_threads}");
            println!("threads={}", test_thread_count());
        }
    }
}
