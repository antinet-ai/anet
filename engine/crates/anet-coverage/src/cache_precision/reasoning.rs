//! Generated problems that take several steps to solve (specs/0173,
//! Measurement B, task 3): a running count, and the shortest plan of jobs
//! that wait for one another.

use super::items::{Document, Expected, Names, Question};
use super::seeded::SeededNumbers;

const ANSWER_ON_THE_LAST_LINE: &str =
    "Work it out, then end with a last line of the form `Answer: <number>`.";
const FEWEST_JOBS: usize = 3;

/// One problem of `steps` steps, which stands for itself as a document.
pub(super) fn problem(item: usize, steps: usize, numbers: &mut SeededNumbers) -> Document {
    let question = if item.is_multiple_of(2) {
        running_count(steps, numbers)
    } else {
        shortest_plan(steps.max(FEWEST_JOBS), numbers)
    };
    Document {
        text: String::new(),
        questions: vec![question],
    }
}

fn running_count(steps: usize, numbers: &mut SeededNumbers) -> Question {
    let mut count = i64::from(numbers.between(200, 900));
    let mut text = format!("A store starts the week with {count} boxes.");
    for _ in 0..steps {
        let sentence = match numbers.below(4) {
            0 => {
                let (pallets, boxes) = (numbers.between(3, 19), numbers.between(12, 48));
                count += i64::from(pallets) * i64::from(boxes);
                format!(" {pallets} pallets of {boxes} boxes each arrive.")
            }
            1 => {
                let sold = i64::from(numbers.between(1, 9)) * count / 20;
                count -= sold;
                format!(" {sold} boxes are sold.")
            }
            2 => {
                let parts = i64::from(numbers.between(3, 7));
                let sent = count / parts;
                count -= sent;
                format!(
                    " The store sends away one box of every {parts} it has, counted in whole groups of {parts}."
                )
            }
            _ => {
                let (shops, boxes) = (numbers.between(2, 6), numbers.between(3, 17));
                let returned = i64::from(shops) * i64::from(boxes);
                count += returned;
                format!(" {shops} shops give back {boxes} boxes each.")
            }
        };
        text.push_str(&sentence);
    }
    Question {
        text: format!("{text} How many boxes does the store have now? {ANSWER_ON_THE_LAST_LINE}"),
        expected: Expected::LastNumber(count),
    }
}

fn shortest_plan(jobs: usize, numbers: &mut SeededNumbers) -> Question {
    let mut names = Names::new();
    let mut ends: Vec<(String, u32)> = Vec::with_capacity(jobs);
    let mut text = String::from(
        "Jobs may run at the same time, but a job starts only when every job it waits for has ended.",
    );
    for _ in 0..jobs {
        let name = names.next(numbers);
        let minutes = numbers.between(4, 58);
        let mut waits_for: Vec<usize> = (0..ends.len()).collect();
        numbers.shuffle(&mut waits_for);
        waits_for.truncate(numbers.below(3));
        let start = waits_for
            .iter()
            .map(|job| ends[*job].1)
            .max()
            .unwrap_or_default();
        text.push_str(&format!(" {name} takes {minutes} minutes"));
        if waits_for.is_empty() {
            text.push_str(" and waits for nothing.");
        } else {
            let waited: Vec<&str> = waits_for.iter().map(|job| ends[*job].0.as_str()).collect();
            text.push_str(&format!(" and waits for {}.", waited.join(" and ")));
        }
        ends.push((name, start + minutes));
    }
    let whole_plan = ends.iter().map(|(_, end)| *end).max().unwrap_or_default();
    Question {
        text: format!(
            "{text} After how many minutes can all jobs have ended at the earliest? {ANSWER_ON_THE_LAST_LINE}"
        ),
        expected: Expected::LastNumber(i64::from(whole_plan)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_problem_is_the_same_for_the_same_seed_and_its_answer_follows() {
        for item in 0..40 {
            let problem_of = |seed| problem(item, 6, &mut SeededNumbers::new(seed));
            let (first, second) = (problem_of(5), problem_of(5));
            assert_eq!(first.questions[0].text, second.questions[0].text);
            assert_ne!(first.questions[0].text, problem_of(6).questions[0].text);
            let Expected::LastNumber(answer) = first.questions[0].expected else {
                panic!("a problem has a number for an answer");
            };
            assert!(answer > 0);
        }
    }

    #[test]
    fn a_plan_without_waiting_lasts_as_long_as_its_longest_job() {
        let question = (0..200)
            .map(|seed| shortest_plan(3, &mut SeededNumbers::new(seed)))
            .find(|question| question.text.matches("waits for nothing").count() == 3)
            .expect("some plan has no waiting");
        let longest = question
            .text
            .split_whitespace()
            .filter_map(|word| word.parse::<i64>().ok())
            .max();
        assert_eq!(question.expected, Expected::LastNumber(longest.unwrap()));
    }
}
