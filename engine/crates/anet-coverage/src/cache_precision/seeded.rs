//! Numbers drawn from a seed, the same on every machine and in every
//! release, since the items of the measurement are fixed by their seed.

pub(super) struct SeededNumbers {
    state: u64,
}

impl SeededNumbers {
    pub(super) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next number of the SplitMix64 sequence.
    pub(super) fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    /// A number below `limit`, which is not zero.
    pub(super) fn below(&mut self, limit: usize) -> usize {
        let limit = limit as u128;
        ((u128::from(self.next()) * limit) >> 64) as usize
    }

    pub(super) fn between(&mut self, lowest: u32, highest: u32) -> u32 {
        lowest + self.below((highest - lowest + 1) as usize) as u32
    }

    pub(super) fn shuffle<T>(&mut self, items: &mut [T]) {
        for last in (1..items.len()).rev() {
            items.swap(last, self.below(last + 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sequence_is_the_published_one_and_stays_in_range() {
        let mut numbers = SeededNumbers::new(1_234_567);
        assert_eq!(numbers.next(), 6_457_827_717_110_365_317);
        assert_eq!(numbers.next(), 3_203_168_211_198_807_973);
        let mut seen = [false; 5];
        for _ in 0..200 {
            seen[numbers.below(5)] = true;
            assert!((10..=12).contains(&numbers.between(10, 12)));
        }
        assert!(seen.iter().all(|was_drawn| *was_drawn));
        let mut items: Vec<u32> = (0..50).collect();
        numbers.shuffle(&mut items);
        assert_ne!(items, (0..50).collect::<Vec<_>>());
        items.sort_unstable();
        assert_eq!(items, (0..50).collect::<Vec<_>>());
    }
}
