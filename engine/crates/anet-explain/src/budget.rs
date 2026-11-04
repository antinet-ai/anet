//! The budget of specs/0004 lives in `anet-host` so the decision runtime
//! shares it (specs/0005); the tests that need the explanation model stay
//! here.

pub(crate) use anet_host::enter_idle_class;
pub use anet_host::{EngineBudget, MemoryReservation};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    mod with_the_real_model {
        use super::*;
        use crate::chat::ChatBuilder;
        use crate::llm::{get_model, ComputeDevice};
        use crate::memory::{estimate_context_bytes, ModelArchitecture};
        use crate::test_utils::{signed_test_store, test_model_path, test_thread_count};

        fn model_reservation() -> u64 {
            2 * std::fs::metadata(test_model_path())
                .expect("Failed to read the test model's size")
                .len()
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
                ComputeDevice::Cpu,
                test_thread_count(),
                &budget,
            )
            .expect("Failed to load the test model");
            (Arc::new(model), budget)
        }

        fn context_reservation(model: &crate::llm::Model, n_ctx: u32) -> u64 {
            let architecture = ModelArchitecture {
                n_layers: model.language_model.n_layer(),
                n_embd: model.language_model.n_embd() as u32,
                n_head: model.language_model.n_head(),
                n_head_kv: model.language_model.n_head_kv(),
            };
            estimate_context_bytes(
                &architecture,
                n_ctx,
                n_ctx.min(512),
                model.language_model.n_vocab() as u32,
            )
            .expect("Failed to estimate the context")
        }

        /// CAP-4: a context beyond what the budget has left stops the
        /// worker before it exists, and one within it is counted and
        /// returned.
        #[test]
        fn context_reservation_is_taken_refused_and_returned() {
            let (model, budget) = load_with_budget(model_reservation() + 1);
            let refused = ChatBuilder::new(Arc::clone(&model))
                .with_context_size(512)
                .build();
            assert!(
                refused.get_stats().is_err(),
                "the worker ran without memory for its context"
            );
            assert_eq!(budget.reserved_bytes(), model_reservation());
            drop(refused);

            let (model, budget) = load_with_budget(16 << 30);
            let within = ChatBuilder::new(Arc::clone(&model))
                .with_context_size(512)
                .build();
            within.get_stats().expect("the worker did not start");
            assert_eq!(
                budget.reserved_bytes(),
                model_reservation() + context_reservation(&model, 512)
            );
            drop(within);
            assert_eq!(budget.reserved_bytes(), model_reservation());
        }

        /// CAP-6 on every platform: a chat answers only if its worker
        /// entered the idle class.
        #[test]
        fn worker_runs_in_the_idle_class() {
            let (model, _budget) = load_with_budget(16 << 30);
            let chat = ChatBuilder::new(model).with_context_size(512).build();
            chat.get_stats()
                .expect("the worker did not enter the idle class and start");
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
                    ComputeDevice::Cpu,
                    test_thread_count(),
                    &budget,
                )
                .expect("Failed to load the test model"),
            );
            let chat = ChatBuilder::new(model).with_context_size(1024).build();
            let mut stream = chat.ask("Name one colour.");
            while stream.next_token().is_some() {}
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
