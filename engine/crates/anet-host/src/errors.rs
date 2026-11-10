#[derive(Debug, thiserror::Error)]
pub enum BudgetError {
    #[error(
        "The engine budget asks for {threads} threads, but this machine has {cores} cores and at least one must stay free for the vendor's software"
    )]
    ThreadsLeaveNoCoreFree { threads: u32, cores: usize },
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
}

#[derive(Debug, thiserror::Error)]
#[error(
    "this CPU lacks {}, which the engine is built for. The minimum supported machine is a 64-bit x86 CPU with AVX2, such as an Intel N97, N100 or N150, or a Core processor of 6th generation or later",
    .missing.join(", ")
)]
pub struct UnsupportedCpuError {
    pub missing: Vec<&'static str>,
}
