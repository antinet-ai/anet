//! What the host machine gives the engine, shared by every runtime: the
//! memory and thread budget the vendor's product sets (specs/0004), the idle
//! scheduling class inference workers run in, the CPU floor check
//! (specs/0001), the process's private memory (specs/0013), what a disk has
//! free, and the exact
//! identity of a process with a watch on its exit (specs/0028).

pub mod budget;
pub mod completions;
pub mod cores;
pub mod cpu;
pub mod disk;
pub mod errors;
pub mod installed;
pub mod memory;
pub mod process;

pub use budget::{
    ComputePriority, EngineBudget, MemoryReservation, PassingReservation, SpareMemory,
    enter_idle_class,
};
pub use completions::CompletionShare;
pub use cores::{cpu_inference_thread_cap, physical_cores};
pub use cpu::ensure_supported_cpu;
pub use disk::free_disk_bytes;
pub use errors::{BudgetError, CoreCountError, UnsupportedCpuError};
pub use installed::installed_memory_bytes;
#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
pub use memory::private_memory_bytes_of;
pub use memory::{private_memory_bytes, resident_memory_bytes};
pub use process::{ProcessIdentity, ProcessWatch, ProcessWatchError};
