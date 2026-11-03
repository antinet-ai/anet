//! The memory and CPU the vendor's product lets the engine use (specs/0004).
//! Every model and every context takes its memory from one shared budget,
//! and the chat worker runs in the idle scheduling class so the vendor's
//! software is never slowed by inference.

use crate::errors::BudgetError;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex, PoisonError};

#[derive(Debug)]
pub struct EngineBudget {
    memory_bytes: u64,
    threads: NonZeroU32,
    reserved_bytes: Mutex<u64>,
}

impl EngineBudget {
    /// The thread count must leave at least one core to the vendor's
    /// software (CAP-1).
    pub fn new(memory_bytes: u64, threads: NonZeroU32) -> Result<Arc<Self>, BudgetError> {
        if memory_bytes == 0 {
            return Err(BudgetError::ZeroMemory);
        }
        let cores = std::thread::available_parallelism()
            .map_err(BudgetError::CoreCountUnavailable)?
            .get();
        if usize::try_from(threads.get()).map_or(true, |threads| threads >= cores) {
            return Err(BudgetError::ThreadsLeaveNoCoreFree {
                threads: threads.get(),
                cores,
            });
        }
        Ok(Arc::new(Self {
            memory_bytes,
            threads,
            reserved_bytes: Mutex::new(0),
        }))
    }

    pub fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    pub fn threads(&self) -> NonZeroU32 {
        self.threads
    }

    pub fn reserved_bytes(&self) -> u64 {
        *self
            .reserved_bytes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn check_threads(&self, requested: NonZeroU32) -> Result<(), BudgetError> {
        if requested > self.threads {
            return Err(BudgetError::ThreadsExceeded {
                requested: requested.get(),
                allowed: self.threads.get(),
            });
        }
        Ok(())
    }

    /// The only way to take memory from the budget. The bytes come back
    /// when the returned guard is dropped.
    pub(crate) fn reserve(
        self: &Arc<Self>,
        bytes: u64,
        purpose: &'static str,
    ) -> Result<MemoryReservation, BudgetError> {
        // The guarded value is only ever added to and subtracted from, so a
        // thread that panicked while holding the lock left it consistent.
        let mut reserved = self
            .reserved_bytes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let after = reserved
            .checked_add(bytes)
            .ok_or(BudgetError::MemoryExceeded {
                purpose,
                requested: bytes,
                reserved: *reserved,
                limit: self.memory_bytes,
            })?;
        if after > self.memory_bytes {
            return Err(BudgetError::MemoryExceeded {
                purpose,
                requested: bytes,
                reserved: *reserved,
                limit: self.memory_bytes,
            });
        }
        *reserved = after;
        Ok(MemoryReservation {
            budget: Arc::clone(self),
            bytes,
        })
    }
}

#[derive(Debug)]
pub struct MemoryReservation {
    budget: Arc<EngineBudget>,
    bytes: u64,
}

impl MemoryReservation {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        let mut reserved = self
            .budget
            .reserved_bytes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *reserved -= self.bytes;
    }
}

/// Puts the calling thread in the idle scheduling class (CAP-6). ggml
/// creates its compute threads from the thread that computes the graph with
/// inherited scheduling, so on Linux and Android they land in the same
/// class (CAP-7).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn enter_idle_class() -> std::io::Result<()> {
    let parameters = libc::sched_param { sched_priority: 0 };
    // A pid of 0 names the calling thread.
    if unsafe { libc::sched_setscheduler(0, libc::SCHED_IDLE, &parameters) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
pub(crate) fn enter_idle_class() -> std::io::Result<()> {
    let errno =
        unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_BACKGROUND, 0) };
    if errno != 0 {
        return Err(std::io::Error::from_raw_os_error(errno));
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) fn enter_idle_class() -> std::io::Result<()> {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN,
    };
    if unsafe { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
)))]
pub(crate) fn enter_idle_class() -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "the engine has no idle scheduling class for {}, so it refuses to run inference there",
            std::env::consts::OS
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cores() -> u32 {
        u32::try_from(std::thread::available_parallelism().unwrap().get()).unwrap()
    }

    fn threads(count: u32) -> NonZeroU32 {
        NonZeroU32::new(count).unwrap()
    }

    /// CAP-1
    #[test]
    fn budget_must_leave_a_core_free_and_allow_some_memory() {
        let cores = cores();
        assert!(cores >= 2, "these tests need at least two cores");
        assert!(matches!(
            EngineBudget::new(1, threads(cores)),
            Err(BudgetError::ThreadsLeaveNoCoreFree { .. })
        ));
        assert!(matches!(
            EngineBudget::new(1, threads(cores + 1)),
            Err(BudgetError::ThreadsLeaveNoCoreFree { .. })
        ));
        assert!(matches!(
            EngineBudget::new(0, threads(1)),
            Err(BudgetError::ZeroMemory)
        ));
        let budget = EngineBudget::new(1, threads(cores - 1)).unwrap();
        assert_eq!(budget.threads().get(), cores - 1);
        assert_eq!(budget.memory_bytes(), 1);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    /// CAP-2
    #[test]
    fn more_threads_than_the_budget_are_refused() {
        let budget = EngineBudget::new(1, threads(1)).unwrap();
        budget.check_threads(threads(1)).unwrap();
        assert!(matches!(
            budget.check_threads(threads(2)),
            Err(BudgetError::ThreadsExceeded {
                requested: 2,
                allowed: 1
            })
        ));
    }

    /// CAP-3 and CAP-4 accounting: reservations add up, refuse past the
    /// limit with the three sizes, and come back when dropped.
    #[test]
    fn reservations_are_counted_refused_and_returned() {
        let budget = EngineBudget::new(100, threads(1)).unwrap();
        let first = budget.reserve(60, "first").unwrap();
        assert_eq!(budget.reserved_bytes(), 60);
        let refused = budget.reserve(41, "second");
        assert!(matches!(
            refused,
            Err(BudgetError::MemoryExceeded {
                purpose: "second",
                requested: 41,
                reserved: 60,
                limit: 100
            })
        ));
        let second = budget.reserve(40, "second").unwrap();
        assert_eq!(budget.reserved_bytes(), 100);
        drop(first);
        assert_eq!(budget.reserved_bytes(), 40);
        drop(second);
        assert_eq!(budget.reserved_bytes(), 0);
        assert!(matches!(
            budget.reserve(u64::MAX, "overflow"),
            Err(BudgetError::MemoryExceeded { .. })
        ));
    }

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
            let model = get_model(bundle, ComputeDevice::Cpu, test_thread_count(), &budget)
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
                get_model(bundle, ComputeDevice::Cpu, test_thread_count(), &budget)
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
