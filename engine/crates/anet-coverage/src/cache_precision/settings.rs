//! How a task's settings are chosen from trials at full precision alone
//! (specs/0173, Measurement B, "Settings"): first whether the model thinks,
//! then the difficulty, then the longest answer. Every choice follows from
//! the trials, so none is left to a person.

use super::items::Task;
use super::tasks::{DocumentResult, TaskResult, VALID_SHARE};
use anet_explain::memory::ModelShape;
use serde::{Deserialize, Serialize};

/// At most one trial answer in this many may be cut.
const ANSWERS_FOR_ONE_CUT: usize = 20;

/// Whether a model thinks before it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Thinking {
    /// As its template sets it by itself.
    Template,
    /// Switched off through the template.
    Off,
    /// Its thinking block is closed as soon as it opens.
    ClosedBlock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct TaskSettings {
    /// False leads beside each fact, or steps of a problem.
    pub(super) difficulty: usize,
    pub(super) longest_answer: u32,
    pub(super) thinking: Thinking,
}

/// The settings the trials lead to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct TaskPlan {
    pub(super) task: Task,
    pub(super) thinking: Thinking,
    pub(super) longest_answer: u32,
    /// Those at which full precision showed enough and not too much, the
    /// nearest to 60% right first. The next is used where the whole test
    /// falls outside the range at the one before it. Empty where the model
    /// does not count for the task.
    pub(super) difficulties: Vec<usize>,
}

impl TaskPlan {
    pub(super) fn settings(&self) -> impl Iterator<Item = TaskSettings> {
        self.difficulties.iter().map(|difficulty| TaskSettings {
            difficulty: *difficulty,
            longest_answer: self.longest_answer,
            thinking: self.thinking,
        })
    }
}

/// What the trials of a task ask for next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Next {
    Trial(TaskSettings),
    Settled(TaskPlan),
}

/// The difficulties a trial may have, from easy to hard, and the place of
/// the first one tried.
pub(super) fn difficulties(task: Task) -> (&'static [usize], usize) {
    match task {
        Task::Retrieval => (&[0, 1, 2, 3, 4, 6, 8], 1),
        Task::Code => (&[1], 0),
        Task::Reasoning => (&[2, 4, 6, 8, 12, 16, 24, 32], 3),
    }
}

pub(super) fn answer_lengths(task: Task) -> &'static [u32] {
    match task {
        Task::Retrieval | Task::Code => &[128, 256, 512, 1_024, 2_048],
        Task::Reasoning => &[1_024, 2_048, 4_096, 6_144],
    }
}

pub(super) fn longest_allowed(task: Task) -> u32 {
    answer_lengths(task)[answer_lengths(task).len() - 1]
}

/// The ways of thinking that are tried in turn until one shows a loss.
pub(super) fn ways_of_thinking(
    task: Task,
    shape: &ModelShape,
    chat_template: &str,
) -> &'static [Thinking] {
    if task == Task::Reasoning || shape.architecture == "gpt-oss" {
        &[Thinking::Template]
    } else if chat_template.contains("enable_thinking") {
        &[Thinking::Off]
    } else {
        &[Thinking::ClosedBlock, Thinking::Template]
    }
}

/// How many of all answers were right.
#[derive(Clone, Copy)]
struct Share {
    right: usize,
    all: usize,
}

impl Share {
    fn of(documents: &[DocumentResult]) -> Self {
        let answers = || documents.iter().flat_map(|document| &document.full);
        Self {
            right: answers().filter(|is_right| **is_right).count(),
            all: answers().count(),
        }
    }

    fn value(self) -> f64 {
        self.right as f64 / self.all as f64
    }

    /// The distance from 60%, in whole numbers so that a tie is a tie.
    fn distance(self) -> usize {
        (5 * self.right).abs_diff(3 * self.all)
    }
}

enum Search {
    Try(usize),
    /// The difficulties inside the range, the best first.
    Ended(Vec<usize>),
}

fn search(task: Task, share_at: impl Fn(usize) -> Option<Share>) -> Search {
    let (list, first) = difficulties(task);
    let mut tried: Vec<(usize, Share)> = Vec::new();
    let mut place = first;
    loop {
        let difficulty = list[place];
        let Some(share) = share_at(difficulty) else {
            return Search::Try(difficulty);
        };
        tried.push((difficulty, share));
        let is_inside = VALID_SHARE.contains(&share.value());
        let next = if 5 * share.right > 3 * share.all {
            Some(place + 1).filter(|place| *place < list.len())
        } else if share.distance() == 0 {
            None
        } else {
            place.checked_sub(1)
        };
        if is_inside
            && let Some(neighbour) = next.map(|place| list[place])
            && !tried.iter().any(|(earlier, _)| *earlier == neighbour)
        {
            let Some(share) = share_at(neighbour) else {
                return Search::Try(neighbour);
            };
            tried.push((neighbour, share));
        }
        match next {
            Some(next)
                if !is_inside && !tried.iter().any(|(earlier, _)| *earlier == list[next]) =>
            {
                place = next;
            }
            _ => break,
        }
    }
    tried.retain(|(_, share)| VALID_SHARE.contains(&share.value()));
    tried.sort_by_key(|(difficulty, share)| (share.distance(), *difficulty));
    Search::Ended(
        tried
            .into_iter()
            .map(|(difficulty, _)| difficulty)
            .collect(),
    )
}

/// The shortest length that cuts few enough of the answers a trial gave
/// with the longest one allowed.
fn longest_answer(task: Task, trial: &TaskResult) -> u32 {
    let lengths: Vec<u32> = trial
        .documents
        .iter()
        .flat_map(|document| document.full_tokens.iter().copied())
        .collect();
    answer_lengths(task)
        .iter()
        .copied()
        .find(|longest| {
            let cut = lengths.iter().filter(|tokens| *tokens > longest).count();
            cut * ANSWERS_FOR_ONE_CUT <= lengths.len()
        })
        .unwrap_or(longest_allowed(task))
}

/// What the finished trials of `task` lead to.
pub(super) fn next(task: Task, ways: &[Thinking], trials: &[&TaskResult]) -> Next {
    let mut last = Thinking::Template;
    for thinking in ways {
        last = *thinking;
        let settings = |difficulty| TaskSettings {
            difficulty,
            longest_answer: longest_allowed(task),
            thinking: *thinking,
        };
        let trial_at = |difficulty| {
            trials.iter().find(|trial| {
                trial.task == task
                    && trial.settings == settings(difficulty)
                    && trial.is_valid.is_some()
            })
        };
        let ended = match search(task, |difficulty| {
            trial_at(difficulty).map(|trial| Share::of(&trial.documents))
        }) {
            Search::Try(difficulty) => return Next::Trial(settings(difficulty)),
            Search::Ended(difficulties) => difficulties,
        };
        if let Some(trial) = ended.first().and_then(|best| trial_at(*best)) {
            return Next::Settled(TaskPlan {
                task,
                thinking: *thinking,
                longest_answer: longest_answer(task, trial),
                difficulties: ended,
            });
        }
    }
    Next::Settled(TaskPlan {
        task,
        thinking: last,
        longest_answer: longest_allowed(task),
        difficulties: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRIAL_ANSWERS: usize = 100;

    fn trial(task: Task, thinking: Thinking, difficulty: usize, right: usize) -> TaskResult {
        let settings = TaskSettings {
            difficulty,
            longest_answer: longest_allowed(task),
            thinking,
        };
        let mut result = TaskResult::new(task, settings);
        result.is_valid = Some(VALID_SHARE.contains(&(right as f64 / TRIAL_ANSWERS as f64)));
        result.documents = vec![DocumentResult {
            tokens: 1,
            full: (0..TRIAL_ANSWERS).map(|item| item < right).collect(),
            full_tokens: (0..TRIAL_ANSWERS)
                .map(|item| if item < 6 { 300 } else { 40 })
                .collect(),
            full_unreadable: 0,
            eight_bit: None,
            eight_bit_unreadable: 0,
        }];
        result
    }

    /// Runs the trials that are asked for on a model that answers so many
    /// of a hundred right at each difficulty.
    fn settle(
        task: Task,
        ways: &[Thinking],
        right_at: impl Fn(Thinking, usize) -> usize,
    ) -> (Vec<usize>, TaskPlan) {
        let mut trials: Vec<TaskResult> = Vec::new();
        loop {
            match next(task, ways, &trials.iter().collect::<Vec<_>>()) {
                Next::Trial(TaskSettings {
                    difficulty,
                    thinking,
                    ..
                }) => {
                    assert!(trials.len() < 20, "the search does not end");
                    trials.push(trial(
                        task,
                        thinking,
                        difficulty,
                        right_at(thinking, difficulty),
                    ));
                }
                Next::Settled(plan) => {
                    let tried = trials
                        .iter()
                        .map(|trial| trial.settings.difficulty)
                        .collect();
                    return (tried, plan);
                }
            }
        }
    }

    fn of_shares(task: Task, shares: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
        let (tried, plan) = settle(task, &[Thinking::Off], |_, difficulty| {
            shares
                .iter()
                .find(|(at, _)| *at == difficulty)
                .unwrap_or_else(|| panic!("difficulty {difficulty} was tried"))
                .1
        });
        (tried, plan.difficulties)
    }

    #[test]
    fn the_difficulty_nearest_to_sixty_of_a_hundred_is_found_one_place_at_a_time() {
        let retrieval = Task::Retrieval;
        assert_eq!(
            of_shares(retrieval, &[(1, 80), (2, 55)]),
            (vec![1, 2], vec![2, 1])
        );
        // A place between the first and a jump over the range is not missed.
        assert_eq!(
            of_shares(retrieval, &[(1, 98), (2, 97), (3, 50), (4, 12)]),
            (vec![1, 2, 3], vec![3])
        );
        assert_eq!(
            of_shares(retrieval, &[(1, 70), (2, 50)]),
            (vec![1, 2], vec![1, 2])
        );
        assert_eq!(
            of_shares(retrieval, &[(1, 7), (0, 13)]),
            (vec![1, 0], vec![])
        );
        assert_eq!(
            of_shares(retrieval, &[(1, 98), (2, 10)]),
            (vec![1, 2], vec![])
        );
        assert_eq!(of_shares(retrieval, &[(1, 60)]), (vec![1], vec![1]));
        assert_eq!(
            of_shares(
                retrieval,
                &[(1, 99), (2, 99), (3, 99), (4, 99), (6, 99), (8, 99)]
            )
            .1,
            Vec::<usize>::new()
        );
        assert_eq!(
            of_shares(Task::Reasoning, &[(8, 40), (6, 75)]),
            (vec![8, 6], vec![6, 8])
        );
        assert_eq!(of_shares(Task::Code, &[(1, 30)]), (vec![1], vec![1]));
        assert_eq!(of_shares(Task::Code, &[(1, 10)]), (vec![1], vec![]));
    }

    #[test]
    fn a_model_thinks_only_where_it_shows_no_loss_without() {
        let ways = [Thinking::ClosedBlock, Thinking::Template];
        let right_at = |thinking, _| match thinking {
            Thinking::Template => 60,
            _ => 5,
        };
        let (tried, plan) = settle(Task::Retrieval, &ways, right_at);
        assert_eq!(tried, [1, 0, 1]);
        assert_eq!(plan.thinking, Thinking::Template);
        let (_, plan) = settle(Task::Retrieval, &ways, |_, _| 60);
        assert_eq!(plan.thinking, Thinking::ClosedBlock);
    }

    #[test]
    fn the_longest_answer_cuts_no_more_than_one_in_twenty() {
        // Six answers in a hundred take 300 tokens.
        let (_, plan) = settle(Task::Code, &[Thinking::Off], |_, _| 60);
        assert_eq!(plan.longest_answer, 512);
        let mut trial = trial(Task::Code, Thinking::Off, 1, 60);
        trial.documents[0].full_tokens[5] = 40;
        assert_eq!(longest_answer(Task::Code, &trial), 128);
        trial.documents[0].full_tokens.fill(9_000);
        assert_eq!(longest_answer(Task::Code, &trial), 2_048);
    }
}
