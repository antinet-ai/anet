//! What a request with a medium leaves when its answer is stopped or its
//! caller leaves (specs/0172, FIM-27 and FIM-28).

use anet_explain::chat::CompletionStart;
use anet_explain::engine_loop::RequestId;

use super::*;

const QUESTION: &str = "What is this?";
const LONG_ANSWER: u32 = 200;

fn about(media: Vec<MediaItem>, question: &str, answer_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        max_response_tokens: NonZeroU32::new(answer_tokens),
        ..request(format!("{}{question}", Tokenizer::media_marker()), media)
    }
}

async fn started(completion: &mut Completion) -> CompletionStart {
    (&mut completion.started)
        .await
        .expect("the engine answers")
        .expect("the request is taken")
}

/// Asks for one token and returns what the request started from.
async fn start_of(engine: &ModelEngine, request: CompletionRequest) -> CompletionStart {
    let mut asked = engine.complete(request, RequestClass::Standard).completion;
    let start = started(&mut asked).await;
    asked.stream.completed().await.expect("it is answered");
    start
}

/// A request is ended after three tokens of its answer. The same picture is
/// not read again, and another one is not taken for it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_picture_read_for_a_stopped_or_cancelled_answer_is_not_read_again() {
    let site = SignedModelSite::prepare(|_| {});
    let opened = site.open();
    let digest = import_model(
        &site,
        &opened,
        "vision",
        &vision_model_path(),
        Some(&projector_path()),
        2,
    );
    let vision = Arc::new(load(&opened, digest).unwrap());
    type Ending = fn(&ModelEngine, RequestId);
    let endings: [(&str, Ending); 2] = [
        ("stopped", ModelEngine::finish),
        ("cancelled", ModelEngine::cancel),
    ];
    for (ending, end) in endings {
        let engine = engine_with_store(Arc::clone(&vision), 2048, 4, 512 << 20);
        let of_the_text = start_of(
            &engine,
            CompletionRequest {
                owner: "another".to_string(),
                ..request(QUESTION.to_string(), Vec::new())
            },
        )
        .await;

        let mut asked = engine.complete(
            about(vec![image()], QUESTION, LONG_ANSWER),
            RequestClass::Standard,
        );
        let first = started(&mut asked.completion).await;
        for _ in 0..3 {
            let piece = asked.completion.stream.next_token().await;
            assert!(piece.is_some(), "{ending}: the answer ended by itself");
        }
        end(&engine, asked.request);
        let answer = asked.completion.stream.completed().await;
        assert_eq!(answer.is_ok(), ending == "stopped", "{ending}: {answer:?}");
        assert_eq!(first.cached_tokens, 0, "{ending}");
        assert!(
            first.prompt_tokens > of_the_text.prompt_tokens + 16,
            "{ending}: {first:?} against {of_the_text:?}"
        );

        let same = start_of(&engine, about(vec![image()], QUESTION, 1)).await;
        assert_eq!(same.prompt_tokens, first.prompt_tokens, "{ending}");
        assert_eq!(same.cached_tokens, first.prompt_tokens - 1, "{ending}");

        // Only what stands before the picture is the same.
        let another = start_of(&engine, about(vec![image_with_blue(7)], QUESTION, 1)).await;
        assert!(
            another.cached_tokens < of_the_text.prompt_tokens,
            "{ending}: {another:?}"
        );

        let asked_on = format!("{QUESTION} Name its colours.");
        let further = start_of(&engine, about(vec![image()], &asked_on, 1)).await;
        assert!(
            further.cached_tokens + of_the_text.prompt_tokens > first.prompt_tokens,
            "{ending}: the picture was read again, {further:?}"
        );
    }
}
