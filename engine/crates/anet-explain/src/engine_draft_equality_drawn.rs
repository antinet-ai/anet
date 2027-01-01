//! Answers drawn with a seed by the engine's own sampler, with and without
//! drafts, on a small pair (specs/0174, DRM-62).

use anet_lm::token::data::LmTokenData;

use super::choice::cumulative;
use super::*;
use crate::prompt_tokens::PromptTokens;
use crate::small_models::model_an_ordinary_drafter_fits;

const SEEDS: std::ops::RangeInclusive<u32> = 1..=8;
const LONGEST_ANSWER: usize = 200;
const EQUAL_CANDIDATES: i32 = 1 << 20;
/// What [`drawn_number`] leaves open.
const RESOLUTION: f64 = 1.0 / EQUAL_CANDIDATES as f64;

struct DrawnAnswer {
    prompt: Vec<i32>,
    text: String,
    tokens: Vec<LmToken>,
    /// The scores each token was drawn from.
    scores: Vec<Vec<f32>>,
    /// How many tokens each step after the prompt read.
    widths: Vec<usize>,
}

/// Draws an answer, and draws each of its tokens again with a fresh sampler
/// from the scores of the same step: the engine's sampler draws once for
/// each token, however many drafts were judged for it.
fn draw_an_answer(engine: &mut Stepped<'_>, model: &Model, seed: u32) -> DrawnAnswer {
    let sampler_config = SamplerConfig::at_temperature(TEMPERATURE as f32).with_seed(seed);
    let mut again = sampler_config
        .to_token_selector(
            model,
            ThinkingGate::Closed,
            AnswerPlace {
                room_tokens: LONGEST_ANSWER as u32,
                context_tokens: LONGEST_ANSWER as u32,
                prompt: &PromptTokens::default(),
            },
        )
        .expect("the sampler is built");
    let drawn = CompletionRequest {
        sampler_config,
        max_response_tokens: NonZeroU32::new(LONGEST_ANSWER as u32),
        ..request("a question")
    };
    let mut output = engine.submit_request(FIRST, drawn);
    let prompt = engine.thread.active[&FIRST].tokens_so_far().to_vec();
    let mut tokens = Vec::new();
    let mut scores = Vec::new();
    let mut widths = Vec::new();
    let mut last = engine.thread.stats;
    while engine.thread.step() {
        let stats = engine.thread.stats;
        let accepted = stats.accepted_draft_tokens - last.accepted_draft_tokens;
        let drawn_here = 1 + usize::try_from(accepted).expect("few drafts");
        let context = &engine.thread.context;
        let rows = context.rows_of_last_step();
        if stats.decode_turns > last.decode_turns {
            widths.push(rows.len());
        }
        last = stats;
        for row in rows.into_iter().take(drawn_here) {
            let selected = context
                .select_token(&mut again, row)
                .expect("a token is drawn");
            tokens.push(selected.token);
            scores.push(context.logits(row).to_vec());
        }
        // The last step takes the request away.
        if let Some(active) = engine.thread.active.get(&FIRST) {
            let answered = &active.tokens_so_far()[prompt.len()..];
            assert_eq!(tokens.len(), answered.len() + 1);
            for (token, answered) in tokens.iter().zip(answered) {
                assert_eq!(token.0, *answered, "it was not drawn once for each token");
            }
        }
    }
    // An answer at its length draws nothing after its last draft.
    tokens.truncate(LONGEST_ANSWER);
    scores.truncate(LONGEST_ANSWER);
    DrawnAnswer {
        prompt,
        text: whole_answer(&mut output).expect("the request was answered"),
        tokens,
        scores,
        widths,
    }
}

struct DrawnTwice {
    seed: u32,
    without: DrawnAnswer,
    with: DrawnAnswer,
}

impl DrawnTwice {
    /// The first position at which the two answers have another token.
    fn parted(&self) -> Option<usize> {
        let mut pairs = self.without.tokens.iter().zip(&self.with.tokens);
        pairs.position(|(without, with)| without != with)
    }

    /// The largest difference in the scores of the tokens they share, and of
    /// the first at which they part.
    fn largest_difference(&self) -> f32 {
        let last = self.parted().unwrap_or(LONGEST_ANSWER);
        let rows = self.without.scores.iter().zip(&self.with.scores);
        rows.take(last + 1)
            .map(|(without, with)| largest_difference(without, with))
            .fold(0.0, f32::max)
    }
}

/// The same answers without any draft and beside a drafter, by seed.
/// `prepare` is given the context of each engine first.
fn with_and_without_drafts(prepare: impl Fn(&mut SharedStepContext<'_>)) -> Vec<DrawnTwice> {
    let alone = model_an_ordinary_drafter_fits(Agreement::Seldom);
    let beside = model_beside_ordinary_drafter(Agreement::Seldom);
    let mut undrafted = Stepped::with_settings(&alone, &settings_of(0));
    let mut drafted = Stepped::with_settings(&beside, &settings_of(settings(1).max_draft_tokens));
    prepare(&mut undrafted.thread.context);
    prepare(&mut drafted.thread.context);
    let answers: Vec<DrawnTwice> = SEEDS
        .map(|seed| DrawnTwice {
            seed,
            without: draw_an_answer(&mut undrafted, &alone, seed),
            with: draw_an_answer(&mut drafted, &beside, seed),
        })
        .collect();
    assert_the_drafter_took_part(drafted.thread.stats.from_the_drafter);
    assert_eq!(undrafted.thread.stats.drafted_tokens, 0);
    let lengths = answers.iter().map(|answer| answer.without.tokens.len());
    assert!(lengths.max() > Some(100), "every answer was short");
    let first = &answers[0].without.text;
    let texts_differ = answers.iter().any(|answer| answer.without.text != *first);
    assert!(texts_differ, "every seed drew the same answer");
    answers
}

/// The number the sampler of `seed` draws for `position`, to
/// [`RESOLUTION`]: among equal candidates it chooses the one whose share
/// holds the number.
fn drawn_number(seed: u32, position: usize) -> f64 {
    let sampler = LmSampler::dist(seed);
    let choose_among = |count: i32| {
        let equal = (0..count).map(|index| LmTokenData::new(LmToken(index), 0.0, 0.0));
        let mut candidates = LmTokenDataArray::from_iter(equal, false);
        candidates.apply_sampler(&sampler);
        candidates.selected_token().expect("one is chosen").0
    };
    for _ in 0..position {
        choose_among(2);
    }
    (f64::from(choose_among(EQUAL_CANDIDATES)) + 0.5) * RESOLUTION
}

/// The numbers between 0 and 1 for which `token` is drawn.
fn share_of(token: LmToken, scores: &[f32]) -> std::ops::RangeInclusive<f64> {
    let sums = cumulative(scores, TEMPERATURE);
    let index = token.0 as usize;
    let from = if index == 0 { 0.0 } else { sums[index - 1] };
    from..=sums[index]
}

/// The largest differences between two readings of the same answers without
/// any draft or cut, one token at a time and in steps as wide as those with
/// drafts: in the scores, and in the cumulative probability.
fn differences_of_the_control(answers: &[DrawnTwice]) -> (f32, f64) {
    let model = model_an_ordinary_drafter_fits(Agreement::Seldom);
    let mut context = SharedStepContext::new(&model, CONTEXT_CELLS, NonZeroU32::MIN)
        .expect("the context of the control");
    let choosing = Choosing::Drawn {
        temperature: TEMPERATURE,
        seed: 0,
    };
    let (mut in_scores, mut in_probability) = (0.0f32, 0.0f64);
    for DrawnTwice { without, with, .. } in answers {
        let mut one_by_one = Vec::new();
        read_back(
            &mut context,
            &without.prompt,
            &without.tokens,
            &[1],
            |_, row| one_by_one.push(row.to_vec()),
        );
        read_back(
            &mut context,
            &without.prompt,
            &without.tokens,
            &with.widths,
            |position, row| {
                let alone = &one_by_one[position];
                in_scores = in_scores.max(largest_difference(alone, row));
                in_probability = in_probability.max(choosing.probability_difference(alone, row));
            },
        );
    }
    (in_scores, in_probability)
}

/// The runtime computes one token at a time here, so nothing about the
/// arithmetic depends on the drafts and the least trace of one shows.
#[test]
fn a_drawn_answer_is_the_same_to_the_last_bit_with_and_without_drafts() {
    for answer in with_and_without_drafts(|context| context.compute_one_token_at_a_time()) {
        let seed = answer.seed;
        assert_eq!(answer.with.scores, answer.without.scores, "seed {seed}");
        assert_eq!(answer.with.tokens, answer.without.tokens, "seed {seed}");
        assert_eq!(answer.with.text, answer.without.text, "seed {seed}");
    }
}

/// A step that reads several tokens rounds otherwise than one that reads a
/// single token, and the border between two tokens' shares may then move
/// over the number drawn. Two texts may part there and nowhere else.
#[test]
fn drawn_texts_part_only_where_rounding_moves_a_border_over_the_draw() {
    let answers = with_and_without_drafts(|_| {});
    let (in_scores, in_probability) = differences_of_the_control(&answers);
    println!("control: scores {in_scores:e}, cumulative probability {in_probability:e}");
    for answer in &answers {
        let seed = answer.seed;
        let largest = answer.largest_difference();
        println!(
            "seed {seed}: parted at {:?}, scores {largest:e}",
            answer.parted()
        );
        assert!(largest <= 2.0 * in_scores, "seed {seed}: not rounding");
        let Some(position) = answer.parted() else {
            assert_eq!(answer.with.text, answer.without.text, "seed {seed}");
            continue;
        };
        let number = drawn_number(seed, position);
        let of_both = [&answer.without, &answer.with].map(|answer| answer.tokens[position]);
        println!("  the number drawn: {number:.7}");
        for (name, answer) in [("without", &answer.without), ("with", &answer.with)] {
            let scores = &answer.scores[position];
            for token in of_both {
                println!(
                    "  {name} drafts: token {token}, score {:.7}, drawn within {:.7?}",
                    scores[token.0 as usize],
                    share_of(token, scores)
                );
            }
            let mut ranked: Vec<(usize, &f32)> = scores.iter().enumerate().collect();
            ranked.sort_by(|one, other| other.1.total_cmp(one.1));
            println!("  {name} drafts, the best: {:.7?}", &ranked[..5]);
            let share = share_of(answer.tokens[position], scores);
            let distance = (share.start() - number).max(number - share.end());
            assert!(
                distance <= RESOLUTION,
                "seed {seed}: not the number's token"
            );
        }
        let share = share_of(of_both[0], &answer.without.scores[position]);
        let to_the_border = if of_both[1] > of_both[0] {
            share.end() - number
        } else {
            number - share.start()
        };
        println!("  the number lies {to_the_border:e} from the border");
        assert!(
            to_the_border <= in_probability + RESOLUTION,
            "seed {seed}: no tie"
        );
    }
}
