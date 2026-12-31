#[derive(Debug, thiserror::Error)]
pub enum BudgetError {
    #[error(
        "The engine budget asks for {threads} threads, but of the cores it may run on ({cores}) it uses at most {most}: one core stays free for other software wherever there is more than one"
    )]
    TooManyThreads { threads: u32, cores: u32, most: u32 },
    #[error("The engine budget must allow at least one byte of memory")]
    ZeroMemory,
    #[error("Could not read the number of CPU cores: {0}")]
    CoreCountUnavailable(#[source] std::io::Error),
    #[error("Requested {requested} threads, but the engine budget allows {allowed}")]
    ThreadsExceeded { requested: u32, allowed: u32 },
    #[error(
        "{purpose} needs {requested} bytes, but {reserved} of the engine's {limit} byte memory budget are already reserved"
    )]
    MemoryExceeded {
        purpose: &'static str,
        requested: u64,
        reserved: u64,
        limit: u64,
    },
    #[error(
        "A reservation of {held} bytes cannot be changed to {asked} bytes, since it only shrinks"
    )]
    ReservationCannotGrow { held: u64, asked: u64 },
    #[error("A reservation of one budget cannot be counted on an account of another")]
    AccountOfAnotherBudget,
}

#[derive(Debug, thiserror::Error)]
#[error(
    "this CPU lacks {}, which the engine is built for. {}",
    .missing.join(", "),
    .minimum
)]
pub struct UnsupportedCpuError {
    pub missing: Vec<&'static str>,
    /// The smallest supported CPU of this build's architecture, in words.
    pub minimum: &'static str,
}

/// The physical core count of specs/0194 OCS-5 could not be used.
#[derive(Debug, thiserror::Error)]
pub enum CoreCountError {
    #[error("Could not read the machine's physical core count: {0}")]
    Unreadable(#[source] std::io::Error),
    #[error("The operating system reports no physical cores")]
    NoCores,
}
