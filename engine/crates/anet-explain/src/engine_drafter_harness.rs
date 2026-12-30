//! An engine thread driven step by step on a small model, beside a drafter
//! that does what a test tells it to.

use std::cell::RefCell;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use anet_engine::RequestClass;
use anet_lm::batch::LmBatch;

use super::*;
use crate::chat::{CompletionRequest, CompletionStart};
use crate::drafter_guard::{DraftRequest, Drafter};
use crate::engine_loop::{Command, EngineSettings};
use crate::errors::RequestError;
use crate::llm::{Model, WriteOutput};
use crate::sampler_config::SamplerConfig;

pub(super) const OWNER: &str = "application-one";
pub(super) const FIRST: RequestId = RequestId(1);
pub(super) const SECOND: RequestId = RequestId(2);
pub(super) const ANSWER_TOKENS: u32 = 24;
pub(super) const CONTEXT_CELLS: u32 = 2048;
const LONGEST_DRAFT: u32 = 4;
const MOST_STEPS: usize = 400;

#[derive(Default)]
pub(super) struct Script {
    pub(super) fails_to_read: bool,
    pub(super) fails_to_draft: bool,
    /// What it proposes for each sequence.
    pub(super) proposals: Vec<Vec<i32>>,
    /// Tokens by position. It proposes those that follow the request's
    /// position, where this holds any.
    pub(super) known_text: Vec<i32>,
    /// The tokens of each step that ran right after a drafting pass.
    pub(super) read_after_a_pass: Vec<Vec<i32>>,
    pub(super) has_just_drafted: bool,
    /// The sequences of each pass that read, and of each that drafted.
    pub(super) read_for: Vec<Vec<u32>>,
    pub(super) drafted_for: Vec<Vec<u32>>,
    /// The last position it holds of each sequence.
    pub(super) last_positions: HashMap<u32, i32>,
    /// Reads refused because the position before them was never read.
    pub(super) gaps: u32,
}

struct ScriptedDrafter(Rc<RefCell<Script>>);

fn failure() -> SharedStepError {
    SharedStepError::Drafter("the test wants it to fail".to_string())
}

/// The sequence and the position of each token of `batch`.
fn positions_of(batch: &LmBatch<'_>) -> Vec<(u32, i32)> {
    // SAFETY: the batch is alive, holds `n_tokens` tokens, and each of them
    // belongs to one sequence.
    unsafe {
        let raw = &*batch.as_ptr();
        (0..batch.n_tokens().unsigned_abs() as usize)
            .map(|index| {
                let sequence = **raw.seq_id.add(index);
                (sequence.unsigned_abs(), *raw.pos.add(index))
            })
            .collect()
    }
}

fn tokens_of(batch: &LmBatch<'_>) -> Vec<i32> {
    // SAFETY: the batch is alive and holds `n_tokens` tokens.
    unsafe {
        let raw = &*batch.as_ptr();
        let count = batch.n_tokens().unsigned_abs() as usize;
        std::slice::from_raw_parts(raw.token, count).to_vec()
    }
}

impl Drafter for ScriptedDrafter {
    fn read_target_step(
        &mut self,
        batch: &LmBatch<'_>,
        sequences: &[u32],
    ) -> Result<(), SharedStepError> {
        let mut script = self.0.borrow_mut();
        script.read_for.push(sequences.to_vec());
        if std::mem::take(&mut script.has_just_drafted) {
            script.read_after_a_pass.push(tokens_of(batch));
        }
        if script.fails_to_read {
            return Err(failure());
        }
        for (sequence, position) in positions_of(batch) {
            if !sequences.contains(&sequence) {
                continue;
            }
            // The runtime refuses such a batch too.
            if let Some(last) = script.last_positions.insert(sequence, position) {
                if position != last + 1 {
                    script.gaps += 1;
                    return Err(failure());
                }
            }
        }
        Ok(())
    }

    fn reserved_bytes(&self) -> u64 {
        0
    }

    fn longest_draft(&self) -> u32 {
        LONGEST_DRAFT
    }

    fn draft(&mut self, requests: &[DraftRequest<'_>]) -> Result<Vec<Vec<i32>>, SharedStepError> {
        let mut script = self.0.borrow_mut();
        script
            .drafted_for
            .push(requests.iter().map(|request| request.sequence).collect());
        if script.fails_to_draft {
            return Err(failure());
        }
        script.has_just_drafted = true;
        Ok(requests
            .iter()
            .map(|request| {
                if !script.known_text.is_empty() {
                    let next = request.next_position as usize + 1;
                    let following = script.known_text.iter().skip(next);
                    return following.take(LONGEST_DRAFT as usize).copied().collect();
                }
                script
                    .proposals
                    .get(request.sequence as usize)
                    .cloned()
                    .unwrap_or_default()
            })
            .collect())
    }

    fn remove_from(&mut self, sequence: u32, from_position: u32) -> Result<(), SharedStepError> {
        let mut script = self.0.borrow_mut();
        if from_position == 0 {
            script.last_positions.remove(&sequence);
        } else if let Some(last) = script.last_positions.get_mut(&sequence) {
            *last = (*last).min(from_position.cast_signed() - 1);
        }
        Ok(())
    }

    fn share_prefix(
        &mut self,
        _from: u32,
        _to: u32,
        _end_position: u32,
    ) -> Result<(), SharedStepError> {
        Ok(())
    }
}

pub(super) fn settings(sequence_count: u32) -> EngineSettings {
    EngineSettings {
        context_cells: CONTEXT_CELLS,
        sequence_count: NonZeroU32::new(sequence_count).expect("non-zero"),
        stored_prefixes: 2,
        prefix_store_bytes: 64 << 20,
        max_waiting: 8,
        waiting_limit: Duration::from_secs(30),
        output_reserve_cells: 16,
        prompt_chunk_beside_answers: 256,
        max_draft_tokens: 4,
        cache: crate::memory::CacheChoice::FULL,
        completion_only: false,
    }
}

pub(super) fn request(user_message: &str) -> CompletionRequest {
    CompletionRequest {
        system_prompt: None,
        history: Vec::new(),
        user_message: user_message.to_string(),
        tools: None,
        media: Vec::new(),
        sampler_config: SamplerConfig::greedy(),
        max_response_tokens: NonZeroU32::new(ANSWER_TOKENS),
        template_variables: None,
        fresh_context: true,
        refuse_without_room_for: None,
        owner: OWNER.to_string(),
    }
}

pub(super) struct Stepped<'model> {
    pub(super) thread: EngineThread<'model>,
    command_queue: std::sync::mpsc::Receiver<Command>,
}

pub(super) type Output = tokio::sync::mpsc::UnboundedReceiver<WriteOutput>;

impl<'model> Stepped<'model> {
    pub(super) fn new(model: &'model Arc<Model>, sequence_count: u32) -> Self {
        Self::with_settings(model, &settings(sequence_count))
    }

    pub(super) fn with_settings(model: &'model Arc<Model>, settings: &EngineSettings) -> Self {
        let (commands, command_queue) = std::sync::mpsc::channel();
        let mut thread =
            EngineThread::new(model, settings, commands, None).expect("the engine thread");
        thread.context.take_steps_to_last(1.0);
        Self {
            thread,
            command_queue,
        }
    }

    pub(super) fn with_drafter(mut self, script: &Rc<RefCell<Script>>) -> Self {
        self.thread
            .context
            .replace_drafter(Box::new(ScriptedDrafter(Rc::clone(script))));
        self
    }

    pub(super) fn submit(&mut self, id: RequestId, user_message: &str) -> Output {
        self.submit_request(id, request(user_message))
    }

    pub(super) fn submit_request(&mut self, id: RequestId, request: CompletionRequest) -> Output {
        self.submit_request_and(id, request, |_| {})
    }

    /// As [`Self::submit_request`], with what the caller hears when the
    /// prompt is read or the request refused.
    pub(super) fn submit_and_hear_the_start(
        &mut self,
        id: RequestId,
        request: CompletionRequest,
    ) -> (Output, Result<CompletionStart, RequestError>) {
        let (started_tx, started) = tokio::sync::oneshot::channel();
        let (output_tx, output) = tokio::sync::mpsc::unbounded_channel();
        self.thread.handle(Command::Complete {
            id,
            request: Box::new(request),
            class: RequestClass::Standard,
            grammar_is_ready: false,
            started_tx,
            output_tx,
        });
        while self.thread.step() {}
        (output, started.blocking_recv().expect("the start is told"))
    }

    /// Submits `request` and calls `meanwhile` while its grammar, if it has
    /// one, is compiled.
    pub(super) fn submit_request_and(
        &mut self,
        id: RequestId,
        request: CompletionRequest,
        meanwhile: impl FnOnce(&mut EngineThread<'model>),
    ) -> Output {
        let (started_tx, _started) = tokio::sync::oneshot::channel();
        let (output_tx, output) = tokio::sync::mpsc::unbounded_channel();
        self.thread.handle(Command::Complete {
            id,
            request: Box::new(request),
            class: RequestClass::Standard,
            grammar_is_ready: false,
            started_tx,
            output_tx,
        });
        if self.thread.waits_for_its_grammar(id) {
            meanwhile(&mut self.thread);
            // The thread that compiles it sends the request back.
            let compiled = self.command_queue.recv().expect("the grammar is compiled");
            self.thread.handle(compiled);
        }
        output
    }

    pub(super) fn step_until_idle(&mut self) {
        for _ in 0..MOST_STEPS {
            if !self.thread.step() {
                return;
            }
        }
        panic!("the engine still had work after {MOST_STEPS} steps");
    }

    pub(super) fn answer(&mut self, user_message: &str) -> String {
        let mut output = self.submit(FIRST, user_message);
        self.step_until_idle();
        whole_answer(&mut output).expect("the request was answered")
    }
}

/// The whole answer, or why there is none.
pub(super) fn whole_answer(output: &mut Output) -> Result<String, String> {
    let mut end = Err("the request never ended".to_string());
    while let Ok(written) = output.try_recv() {
        match written {
            WriteOutput::Done(text) => end = Ok(text),
            WriteOutput::Failed(failure) => end = Err(failure.to_string()),
            _ => {}
        }
    }
    end
}
