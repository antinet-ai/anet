//! How many prompt tokens one step may read (specs/0063, SCH-5): a fixed
//! limit until enough of the model's own steps have been timed, then the
//! number of tokens that takes about as long at the current depth as a
//! chunk of the starting limit takes in an empty context.

const TIMED_STEPS_BEFORE_FITTING: usize = 8;
const SMALLEST_CHUNK: u32 = 16;

#[derive(Debug, Clone, Copy)]
struct TimedChunk {
    /// The context position in the middle of the chunk.
    depth: f64,
    seconds_per_token: f64,
}

#[derive(Debug, Clone)]
pub struct PromptChunkSizer {
    starting_limit: u32,
    largest_chunk: u32,
    timed_chunks: Vec<TimedChunk>,
}

impl PromptChunkSizer {
    pub fn new(starting_limit: u32, largest_chunk: u32) -> Self {
        Self {
            starting_limit: starting_limit.max(1),
            largest_chunk: largest_chunk.max(1),
            timed_chunks: Vec::new(),
        }
    }

    /// Records a step that read `tokens` prompt tokens starting at context
    /// position `first_position` and nothing else.
    pub fn record(&mut self, first_position: u32, tokens: u32, seconds: f64) {
        if tokens == 0 || seconds <= 0.0 {
            return;
        }
        self.timed_chunks.push(TimedChunk {
            depth: f64::from(first_position) + f64::from(tokens) / 2.0,
            seconds_per_token: seconds / f64::from(tokens),
        });
    }

    /// The most prompt tokens a step starting at `depth` may read. The
    /// time aimed at is that of a starting-limit chunk in an empty context
    /// on the fitted line, not the time of any one step: a step that read
    /// a short prompt says nothing about how long a full chunk takes.
    pub fn limit_at(&self, depth: u32) -> u32 {
        let starting_limit = self.starting_limit.min(self.largest_chunk);
        if self.timed_chunks.len() < TIMED_STEPS_BEFORE_FITTING {
            return starting_limit;
        }
        let (Some(cost_in_an_empty_context), Some(cost_here)) = (
            self.fitted_seconds_per_token(0.0),
            self.fitted_seconds_per_token(f64::from(depth)),
        ) else {
            return starting_limit;
        };
        let tokens = (f64::from(starting_limit) * cost_in_an_empty_context / cost_here).floor();
        let smallest = f64::from(SMALLEST_CHUNK.min(self.largest_chunk));
        tokens.clamp(smallest, f64::from(starting_limit)) as u32
    }

    /// The cost of one token at `depth`, from the least-squares line
    /// through the timed chunks. `None` when the line gives no positive
    /// cost there.
    fn fitted_seconds_per_token(&self, depth: f64) -> Option<f64> {
        let count = self.timed_chunks.len() as f64;
        let mean_depth = self
            .timed_chunks
            .iter()
            .map(|chunk| chunk.depth)
            .sum::<f64>()
            / count;
        let mean_cost = self
            .timed_chunks
            .iter()
            .map(|chunk| chunk.seconds_per_token)
            .sum::<f64>()
            / count;
        let depth_spread = self
            .timed_chunks
            .iter()
            .map(|chunk| (chunk.depth - mean_depth).powi(2))
            .sum::<f64>();
        let slope = if depth_spread > 0.0 {
            self.timed_chunks
                .iter()
                .map(|chunk| (chunk.depth - mean_depth) * (chunk.seconds_per_token - mean_cost))
                .sum::<f64>()
                / depth_spread
        } else {
            0.0
        };
        let cost = mean_cost + slope * (depth - mean_depth);
        (cost > 0.0).then_some(cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_starting_limit_holds_until_eight_steps_are_timed() {
        let mut sizer = PromptChunkSizer::new(256, 4096);
        for step in 0..7 {
            sizer.record(step * 256, 256, 1.0);
            assert_eq!(sizer.limit_at(2000), 256);
        }
    }

    #[test]
    fn chunks_shrink_with_depth_so_each_takes_about_the_first_chunks_time() {
        let mut sizer = PromptChunkSizer::new(256, 4096);
        let seconds_per_token_at = |depth: f64| 0.002 + 0.000_002 * depth;
        for step in 0u32..8 {
            let first_position = step * 256;
            let middle = f64::from(first_position) + 128.0;
            sizer.record(first_position, 256, 256.0 * seconds_per_token_at(middle));
        }
        let first_chunk_seconds = 256.0 * seconds_per_token_at(128.0);

        let mut chunk_seconds = Vec::new();
        for depth in [0u32, 1024, 2048, 3072, 4096] {
            let limit = sizer.limit_at(depth);
            chunk_seconds.push(f64::from(limit) * seconds_per_token_at(f64::from(depth)));
        }
        for seconds in &chunk_seconds {
            let ratio = seconds / first_chunk_seconds;
            assert!((0.8..=1.2).contains(&ratio), "{chunk_seconds:?}");
        }
        assert!(sizer.limit_at(4096) < sizer.limit_at(0));
    }

    #[test]
    fn a_short_first_step_does_not_shrink_later_chunks() {
        let mut sizer = PromptChunkSizer::new(256, 4096);
        sizer.record(0, 12, 12.0 * 0.002);
        for step in 0u32..8 {
            sizer.record(12 + step * 256, 256, 256.0 * 0.002);
        }
        assert_eq!(sizer.limit_at(0), 256);
        assert_eq!(sizer.limit_at(3000), 256);
    }

    #[test]
    fn the_limit_stays_within_its_bounds() {
        let mut capped = PromptChunkSizer::new(256, 100);
        assert_eq!(capped.limit_at(0), 100);
        for step in 0u32..8 {
            capped.record(step * 256, 256, 1.0);
        }
        assert_eq!(capped.limit_at(0), 100);

        let mut steep = PromptChunkSizer::new(256, 4096);
        for step in 0u32..8 {
            let depth = f64::from(step * 256) + 128.0;
            steep.record(step * 256, 256, 256.0 * (0.000_01 + 0.001 * depth));
        }
        assert_eq!(steep.limit_at(4000), SMALLEST_CHUNK);
        assert_eq!(steep.limit_at(0), 256);
    }
}
