//! What a load reserves for what was measured (specs/0191, MSR-5), each
//! with the margin of specs/0022, MEM-6.

use super::layout::ContextLayout;
use super::shape::ModelShape;
use crate::errors::MemoryError;
use crate::measure::MeasuredContext;

/// The margin on top of each reservation: what the allocator rounds up and
/// what grows a little while a model is used, in hundredths.
pub const MARGIN_PERCENT: u64 = 3;

/// The bytes plus the margin, rounded up.
pub fn with_margin(bytes: u64) -> u64 {
    bytes + bytes.div_ceil(100) * MARGIN_PERCENT
}

/// The micro-batch the chat runtime uses for a context.
pub fn runtime_ubatch(n_ctx: u32) -> u32 {
    n_ctx.min(512)
}

/// The weights of a model on the processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelMemory {
    /// Every tensor of the files once.
    pub weights: u64,
    /// What a load that reads the files into the runtime's buffers holds of
    /// them: each tensor once, rearranged where a kernel wants it so.
    pub in_buffers: u64,
    /// The rearranged part of `in_buffers`.
    pub repacked: u64,
    /// The largest tensor, which a load reads into a buffer of its own
    /// before it is rearranged (specs/0163, WHO-2).
    pub largest_tensor: u64,
    /// What the runtime holds for the model beside its buffers.
    pub beside_buffers: u64,
}

impl ModelMemory {
    /// Whether a load reads the files and lets them go. One that rearranges
    /// nothing maps them (specs/0163, WHO-1 and WHO-3).
    pub fn reads_the_files(&self) -> bool {
        self.repacked > 0
    }

    /// What a loaded model keeps, whichever way it was loaded.
    pub fn held(&self) -> u64 {
        let weights = if self.reads_the_files() {
            self.in_buffers
        } else {
            self.weights
        };
        weights.saturating_add(self.beside_buffers)
    }

    /// What a loaded model on the processor keeps reserved.
    pub fn kept_reservation(&self) -> u64 {
        with_margin(self.held())
    }
}

/// What a context takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextMemory {
    /// The key-value cache.
    pub kv: u64,
    /// The recurrent states, those kept to take tokens back included.
    pub recurrent: u64,
    /// The buffers a step is computed in.
    pub compute: u64,
    /// The scores and vectors a step hands over.
    pub output: u64,
    /// What the runtime holds beside these buffers: to compute in, and its
    /// plan of the graphs.
    pub beside_buffers: u64,
    /// The part of all this that lies in the memory of a card.
    pub on_card: u64,
}

impl From<&MeasuredContext> for ContextMemory {
    fn from(measured: &MeasuredContext) -> Self {
        Self {
            kv: measured.cache.total(),
            recurrent: measured.state.total(),
            compute: measured.compute.total(),
            output: measured.output,
            beside_buffers: measured.work.saturating_add(measured.beside_buffers),
            on_card: measured.on_card(),
        }
    }
}

impl ContextMemory {
    pub fn total(&self) -> u64 {
        [
            self.recurrent,
            self.compute,
            self.output,
            self.beside_buffers,
        ]
        .into_iter()
        .fold(self.kv, u64::saturating_add)
    }

    pub fn reservation(&self) -> u64 {
        with_margin(self.total())
    }

    /// Every cache, recurrent states included.
    pub fn cache(&self) -> u64 {
        self.kv.saturating_add(self.recurrent)
    }
}

/// What a context of the model made as `layout` says takes.
pub fn context_memory(
    shape: &ModelShape,
    layout: &ContextLayout,
) -> Result<ContextMemory, MemoryError> {
    let mut memories = shape.context_memories(std::slice::from_ref(layout))?;
    Ok(memories.remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn margin_is_three_percent_rounded_up() {
        assert_eq!(with_margin(100), 103);
        assert_eq!(with_margin(101), 107);
        assert_eq!(with_margin(0), 0);
    }

    /// specs/0163 WHO-2, WHO-3: a load that rearranges weights keeps what is
    /// in its buffers, and one that does not keeps the mapped file.
    #[test]
    fn the_kept_reservation_counts_each_weight_once() {
        let rearranging = ModelMemory {
            weights: 1_000 * MIB,
            in_buffers: 1_100 * MIB,
            repacked: 700 * MIB,
            largest_tensor: 40 * MIB,
            beside_buffers: 50 * MIB,
        };
        assert_eq!(rearranging.kept_reservation(), with_margin(1_150 * MIB));
        let mapped = ModelMemory {
            repacked: 0,
            ..rearranging
        };
        assert_eq!(mapped.kept_reservation(), with_margin(1_050 * MIB));
    }
}
