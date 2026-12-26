//! Writes an answer for the equality test and keeps every row of scores it
//! was chosen from.

use super::*;

/// What an answer was chosen from, one row of scores for each of its
/// tokens, the token that ended it included.
struct Recording {
    choosing: Choosing,
    /// The answer to follow, whatever is chosen from the scores.
    followed: Option<Vec<LmToken>>,
    chosen: Vec<LmToken>,
    scores: Vec<Vec<f32>>,
}

/// Puts the test's own choice, or the followed answer's token, in the place
/// of the engine's, and keeps the scores the engine had.
struct Recorder(Rc<RefCell<Recording>>);

impl TokenConstraint for Recorder {
    fn accepts(&mut self, token: LmToken) -> Result<bool, TokenSelectionError> {
        Ok(self.accepted_run(&[token])? == 1)
    }

    fn accepted_run(&mut self, tokens: &[LmToken]) -> Result<usize, TokenSelectionError> {
        // The engine reads a draft to its end and cuts what was refused, so
        // every draft stands here.
        Ok(tokens.len())
    }

    fn mask(&mut self, candidates: &mut LmTokenDataArray) -> Result<(), TokenSelectionError> {
        let mut recording = self.0.borrow_mut();
        let position = recording.chosen.len();
        let scores: Vec<f32> = candidates.data.iter().map(|one| one.logit()).collect();
        let token = match &recording.followed {
            Some(followed) => followed[position],
            None => recording.choosing.choose(&scores, position),
        };
        recording.scores.push(scores);
        for candidate in &mut candidates.data {
            if candidate.id() != token {
                candidate.set_logit(f32::NEG_INFINITY);
            }
        }
        Ok(())
    }

    fn advance(&mut self, token: LmToken) -> Result<(), TokenSelectionError> {
        self.0.borrow_mut().chosen.push(token);
        Ok(())
    }
}

pub(super) struct Written {
    /// The tokens of the prompt.
    pub(super) prompt: Vec<i32>,
    pub(super) chosen: Vec<LmToken>,
    pub(super) scores: Vec<Vec<f32>>,
    pub(super) steps: Vec<Step>,
    /// Whether the drafter failed for the answer, seen after each step.
    pub(super) drafter_failed: bool,
}

impl Written {
    /// How many tokens each step read for the answer, drafts included.
    pub(super) fn widths(&self) -> Vec<usize> {
        self.steps.iter().map(|step| step.width).collect()
    }

    pub(super) fn refused_drafts(&self) -> u64 {
        self.steps.iter().map(|step| step.refused_drafts).sum()
    }

    pub(super) fn drafts_of_the_drafter(&self) -> DraftedTokens {
        drafts_of(&self.steps)
    }
}

pub(super) struct Step {
    /// The tokens of the text before the step.
    pub(super) text_length: usize,
    width: usize,
    refused_drafts: u64,
    from_the_drafter: DraftedTokens,
}

pub(super) fn drafts_of<'a>(steps: impl IntoIterator<Item = &'a Step>) -> DraftedTokens {
    let mut sum = DraftedTokens::default();
    for step in steps {
        sum.add(step.from_the_drafter);
    }
    sum
}

pub(super) fn settings_of(max_draft_tokens: u32) -> EngineSettings {
    EngineSettings {
        context_cells: CONTEXT_CELLS,
        max_draft_tokens,
        ..settings(1)
    }
}

fn submit(engine: &mut Stepped<'_>, prompt: &Prompt, tokens: u32) -> Output {
    let text = match prompt {
        Prompt::Question(question) => {
            let request = CompletionRequest {
                max_response_tokens: NonZeroU32::new(tokens),
                ..request(question)
            };
            return engine.submit_request(FIRST, request);
        }
        Prompt::TextToContinue(text) => text.clone(),
    };
    let (started_tx, _started) = tokio::sync::oneshot::channel();
    let (output_tx, output) = tokio::sync::mpsc::unbounded_channel();
    engine
        .thread
        .handle(Command::CompleteText(Box::new(TextCommand {
            id: FIRST,
            request: TextCompletionRequest {
                owner: OWNER.to_string(),
                prompt: TextPrompt::Raw { text },
                sampler_config: SamplerPresets::greedy(),
                max_response_tokens: tokens,
                fresh_context: true,
            },
            started_tx,
            output_tx,
        })));
    output
}

pub(super) fn write(
    engine: &mut Stepped<'_>,
    prompt: &Prompt,
    tokens: u32,
    choosing: Choosing,
    followed: Option<&[LmToken]>,
) -> Written {
    let recording = Rc::new(RefCell::new(Recording {
        choosing,
        followed: followed.map(<[LmToken]>::to_vec),
        chosen: Vec::new(),
        scores: Vec::new(),
    }));
    let mut output = submit(engine, prompt, tokens);
    let active = engine.thread.active.get_mut(&FIRST).expect("it runs");
    active.token_selector = TokenSelector::constrained(
        LmSampler::greedy(),
        Box::new(Recorder(Rc::clone(&recording))),
        GrammarScope::WholeAnswer,
        GrammarOrder::MaskFirst,
        ThinkingGate::Closed,
        None,
    );
    let prompt = active.tokens_so_far().to_vec();
    let mut last = engine.thread.stats;
    let mut text_length = prompt.len();
    let mut steps = Vec::new();
    let mut drafter_failed = false;
    while engine.thread.step() {
        drafter_failed |= engine.thread.context.drafter_failed_for(0);
        let stats = engine.thread.stats;
        if stats.decode_turns > last.decode_turns {
            let drafted = stats.drafted_tokens - last.drafted_tokens;
            let accepted = stats.accepted_draft_tokens - last.accepted_draft_tokens;
            let [now, before] = [stats, last].map(|stats| stats.from_the_drafter);
            steps.push(Step {
                text_length,
                width: 1 + usize::try_from(drafted).expect("a draft"),
                refused_drafts: drafted - accepted,
                from_the_drafter: DraftedTokens {
                    drafted: now.drafted - before.drafted,
                    accepted: now.accepted - before.accepted,
                },
            });
        }
        last = stats;
        text_length = match engine.thread.active.get(&FIRST) {
            Some(active) => active.tokens_so_far().len(),
            None => text_length,
        };
    }
    whole_answer(&mut output).expect("the request was answered");
    let recording = recording.replace(Recording {
        choosing,
        followed: None,
        chosen: Vec::new(),
        scores: Vec::new(),
    });
    Written {
        prompt,
        chosen: recording.chosen,
        scores: recording.scores,
        steps,
        drafter_failed,
    }
}
