use super::*;
use serde_json::json;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const TOOLS: &str = r#"{"tools":[{"name":"read","inputSchema":{"type":"object"}}]}"#;

fn answer(id: &Value, result: &str) -> String {
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{result}}}\n")
}

/// Reads and answers until it has listed its tools, then asks back more than
/// it reads the answers to, and answers the next question unseen.
async fn guess_the_question(
    input: impl AsyncRead + Unpin,
    mut output: impl AsyncWrite + Unpin,
    guess: &str,
) {
    let mut questions = BufReader::new(input).lines();
    let last = loop {
        let question = questions.next_line().await.unwrap().unwrap();
        let question: Value = serde_json::from_str(&question).unwrap();
        let result = match question["method"].as_str().unwrap() {
            "initialize" => {
                r#"{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"n","version":"1"}}"#
            }
            "tools/list" => break question["id"].clone(),
            _ => continue,
        };
        let line = answer(&question["id"], result);
        output.write_all(line.as_bytes()).await.unwrap();
    };
    output
        .write_all(answer(&last, TOOLS).as_bytes())
        .await
        .unwrap();
    for number in 0..100 {
        let id = format!("{number}{}", "x".repeat(1000));
        let ping = json!({ "jsonrpc": "2.0", "id": id, "method": "ping" });
        output
            .write_all(format!("{ping}\n").as_bytes())
            .await
            .unwrap();
    }
    // An answer that comes before its question is no answer.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let next = json!(last.as_u64().unwrap() + 1);
    let guess = format!("{{\"jsonrpc\":\"2.0\",\"id\":{next},{guess}}}\n");
    output.write_all(guess.as_bytes()).await.unwrap();
    // It stays, so that its end is not what ends the dialogue.
    std::future::pending().await
}

#[tokio::test]
async fn a_program_that_answers_unread_questions_is_asked_no_more() {
    for guess in [
        r#""result":{"content":[]}"#,
        r#""error":{"code":-32000,"message":"no"}"#,
    ] {
        ask_who_answers_unread(guess).await;
    }
}

async fn ask_who_answers_unread(guess: &'static str) {
    let (from_program, output) = tokio::io::duplex(MAX_MESSAGE_BYTES);
    let (input, to_program) = tokio::io::duplex(4096);
    tokio::spawn(guess_the_question(input, output, guess));
    let stop = StopSignal::after(Duration::from_secs(20));
    let dialogue = Dialogue::open(from_program, to_program, &stop)
        .await
        .unwrap();
    assert_eq!(dialogue.tools(&stop).await.unwrap().len(), 1);
    let limits = CallLimits {
        max_result_bytes: 4096,
        stop,
        deaths: Default::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    };
    let guessed = dialogue.call("read", &json!({}), &limits).await;
    assert_eq!(
        guessed.unwrap_err().to_string(),
        "the connected program gave no usable answer: it answered without reading what it was asked"
    );
    assert!(dialogue.has_ended());
}
