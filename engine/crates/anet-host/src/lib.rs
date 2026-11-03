//! What the host machine gives the engine, shared by every runtime: the
//! memory and thread budget the vendor's product sets (specs/0004), the idle
//! scheduling class inference workers run in, and the CPU floor check
//! (specs/0001).

pub mod budget;
pub mod cpu;
pub mod errors;

pub use budget::{EngineBudget, MemoryReservation, enter_idle_class};
pub use cpu::ensure_supported_cpu;
pub use errors::{BudgetError, UnsupportedCpuError};
