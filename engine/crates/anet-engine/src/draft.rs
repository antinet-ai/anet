//! Draft tokens without a draft model (specs/0063, SPD-1): where an
//! answer repeats something its own context already holds, the tokens that
//! followed there are proposed as the next tokens, and the model verifies
//! them all in one step.

/// The fewest trailing tokens that must be found earlier in the context
/// before what followed them is proposed.
const SHORTEST_MATCH: usize = 3;
/// Matches longer than this are not told apart.
const LONGEST_MATCH: usize = 16;

/// The tokens that followed the longest earlier occurrence of the end of
/// `context`, at most `most_tokens` of them; among equally long
/// occurrences, the most recent. Empty when the last `SHORTEST_MATCH`
/// tokens occur nowhere earlier.
pub fn propose_draft<T: PartialEq + Copy>(context: &[T], most_tokens: usize) -> Vec<T> {
    if most_tokens == 0 || context.len() <= SHORTEST_MATCH {
        return Vec::new();
    }
    let last = context.len() - 1;
    let mut best_match = 0usize;
    let mut best_end = 0usize;
    // `end` is the index of an earlier token that equals the last one.
    for end in (SHORTEST_MATCH - 1..last).rev() {
        if context[end] != context[last] {
            continue;
        }
        let mut matched = 1;
        while matched < LONGEST_MATCH
            && matched <= end
            && context[end - matched] == context[last - matched]
        {
            matched += 1;
        }
        // Scanning from the most recent backwards, only a strictly longer
        // match replaces the one found so far.
        if matched > best_match {
            best_match = matched;
            best_end = end;
            if matched == LONGEST_MATCH {
                break;
            }
        }
    }
    if best_match < SHORTEST_MATCH {
        return Vec::new();
    }
    let first_following = best_end + 1;
    let following = &context[first_following..last + 1];
    following.iter().take(most_tokens).copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_followed_the_longest_earlier_occurrence_is_proposed() {
        let context: Vec<char> = "the pump P-12 was inspected. Repeat: the pump"
            .chars()
            .collect();
        let draft: String = propose_draft(&context, 6).into_iter().collect();
        assert_eq!(draft, " P-12 ");
    }

    #[test]
    fn the_most_recent_of_equally_long_occurrences_wins() {
        let context = [1, 2, 3, 10, 0, 1, 2, 3, 20, 0, 1, 2, 3];
        assert_eq!(propose_draft(&context, 2), vec![20, 0]);
    }

    #[test]
    fn a_longer_occurrence_wins_over_a_more_recent_shorter_one() {
        let context = [9, 1, 2, 3, 10, 0, 7, 1, 2, 3, 20, 0, 9, 1, 2, 3];
        assert_eq!(propose_draft(&context, 1), vec![10]);
    }

    #[test]
    fn nothing_is_proposed_without_an_earlier_occurrence_of_three_tokens() {
        assert!(propose_draft(&[1, 2, 3, 4, 5, 6], 4).is_empty());
        assert!(propose_draft(&[1, 2, 9, 1, 2], 4).is_empty());
        assert!(propose_draft(&[1, 2, 3], 4).is_empty());
        assert!(propose_draft(&[1, 2, 3, 0, 1, 2, 3], 0).is_empty());
    }

    #[test]
    fn a_draft_stops_at_the_end_of_the_context() {
        let context = [1, 2, 3, 4, 1, 2, 3];
        assert_eq!(propose_draft(&context, 8), vec![4, 1, 2, 3]);
    }
}
