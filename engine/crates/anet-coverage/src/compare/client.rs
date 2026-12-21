//! One streamed chat request to an engine, or one JSON request answered
//! whole, timed on this process's clock (specs/0064, CMP-1 and CMP-3).

use super::CompareError;
use super::target::Target;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct ChatCall {
    pub model: String,
    pub user_text: String,
    pub output_token_limit: u32,
    pub answer_schema: Option<serde_json::Value>,
    /// The engine's own request fields that switch its thinking off,
    /// added to every request (specs/0077, EFM-14).
    pub no_thinking_fields: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone)]
pub struct CallResult {
    pub status: u16,
    pub seconds_to_first_token: Option<f64>,
    pub seconds_from_first_to_last_token: Option<f64>,
    /// From the engine's own usage report; `None` where it sent none.
    pub output_tokens: Option<u64>,
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub text: String,
    /// Why the engine ended the answer, such as `stop` or `length`.
    pub finish_reason: Option<String>,
    /// The body of an answer that was not 200.
    pub refusal: Option<String>,
    pub stream_end: StreamEnd,
}

/// How a 200 answer's event stream ended: engines that speak the OpenAI
/// stream close a complete answer with `data: [DONE]`, and anet leaves it out
/// of an answer that failed after it started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamEnd {
    EndMarker,
    CutBeforeEndMarker,
    /// The answer was not 200, so its body was no stream.
    NotAStream,
}

impl ChatCall {
    fn body(&self) -> serde_json::Value {
        let mut body = serde_json::json!({
            "model": self.model,
            "messages": [{ "role": "user", "content": self.user_text }],
            "max_tokens": self.output_token_limit,
            "temperature": 0,
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        if let Some(schema) = &self.answer_schema {
            body["response_format"] = serde_json::json!({
                "type": "json_schema",
                "json_schema": { "name": "answer", "strict": true, "schema": schema }
            });
        }
        for (field, value) in &self.no_thinking_fields {
            body[field] = value.clone();
        }
        body
    }
}

/// What the stream has shown so far.
#[derive(Default)]
struct StreamReading {
    unfinished_line: Vec<u8>,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    output_tokens: Option<u64>,
    prompt_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    text: String,
    finish_reason: Option<String>,
    end_marker_seen: bool,
}

impl StreamReading {
    fn take(&mut self, bytes: &[u8], arrived_at: Instant) -> Result<(), CompareError> {
        self.unfinished_line.extend_from_slice(bytes);
        while let Some(end) = self.unfinished_line.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = self.unfinished_line.drain(..=end).collect();
            self.take_line(&line, arrived_at)?;
        }
        Ok(())
    }

    fn take_line(&mut self, line: &[u8], arrived_at: Instant) -> Result<(), CompareError> {
        let line = String::from_utf8_lossy(line);
        let Some(data) = line.trim().strip_prefix("data:") else {
            return Ok(());
        };
        let data = data.trim();
        if data == "[DONE]" {
            self.end_marker_seen = true;
            return Ok(());
        }
        let event: serde_json::Value = serde_json::from_str(data)
            .map_err(|error| CompareError::StreamEvent(format!("{error}: {data}")))?;
        let delta = &event["choices"][0]["delta"];
        let mut token_arrived = false;
        if let Some(content) = delta["content"].as_str() {
            token_arrived |= !content.is_empty();
            self.text.push_str(content);
        }
        for reasoning_field in ["reasoning_content", "reasoning"] {
            if let Some(reasoning) = delta[reasoning_field].as_str() {
                token_arrived |= !reasoning.is_empty();
            }
        }
        if let Some(reason) = event["choices"][0]["finish_reason"].as_str() {
            self.finish_reason = Some(reason.to_string());
        }
        if token_arrived {
            self.first_token_at.get_or_insert(arrived_at);
            self.last_token_at = Some(arrived_at);
        }
        let usage = &event["usage"];
        if usage.is_object() {
            self.output_tokens = usage["completion_tokens"].as_u64();
            self.prompt_tokens = usage["prompt_tokens"].as_u64();
            self.cached_tokens = usage["prompt_tokens_details"]["cached_tokens"].as_u64();
        }
        Ok(())
    }
}

pub async fn call(target: &Target, chat_call: &ChatCall) -> Result<CallResult, CompareError> {
    let stream = target.connect().await.map_err(CompareError::Connect)?;
    let (mut sender, connection) = http1::handshake(TokioIo::new(stream))
        .await
        .map_err(CompareError::Http)?;
    let connection_task = tokio::spawn(connection);
    let request = hyper::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("host", "localhost")
        .header("content-type", "application/json")
        .header("accept", "text/event-stream")
        .body(Full::new(Bytes::from(serde_json::to_vec(
            &chat_call.body(),
        )?)))
        .map_err(|error| CompareError::Request(error.to_string()))?;

    sender.ready().await.map_err(CompareError::Http)?;
    let sent_at = Instant::now();
    let response = sender
        .send_request(request)
        .await
        .map_err(CompareError::Http)?;
    let status = response.status().as_u16();
    let mut body = response.into_body();
    let mut reading = StreamReading::default();
    let mut refusal = Vec::new();
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(CompareError::Http)?;
        let arrived_at = Instant::now();
        let Some(data) = frame.data_ref() else {
            continue;
        };
        if status == 200 {
            reading.take(data, arrived_at)?;
        } else {
            refusal.extend_from_slice(data);
        }
    }
    connection_task.abort();
    let stream_end = if status != 200 {
        StreamEnd::NotAStream
    } else if reading.end_marker_seen {
        StreamEnd::EndMarker
    } else {
        StreamEnd::CutBeforeEndMarker
    };

    Ok(CallResult {
        status,
        seconds_to_first_token: reading
            .first_token_at
            .map(|at| at.duration_since(sent_at).as_secs_f64()),
        seconds_from_first_to_last_token: reading
            .first_token_at
            .zip(reading.last_token_at)
            .map(|(first, last)| last.duration_since(first).as_secs_f64()),
        output_tokens: reading.output_tokens,
        prompt_tokens: reading.prompt_tokens,
        cached_tokens: reading.cached_tokens,
        text: reading.text,
        finish_reason: reading.finish_reason,
        refusal: (status != 200).then(|| String::from_utf8_lossy(&refusal).into_owned()),
        stream_end,
    })
}

/// A JSON request answered whole, as a rerank is.
pub struct PostedJson {
    pub status: u16,
    pub body: Bytes,
    /// From sending the request to the answer's last byte.
    pub seconds: f64,
}

pub async fn post_json(
    target: &Target,
    path: &str,
    body: &serde_json::Value,
) -> Result<PostedJson, CompareError> {
    let stream = target.connect().await.map_err(CompareError::Connect)?;
    let (mut sender, connection) = http1::handshake(TokioIo::new(stream))
        .await
        .map_err(CompareError::Http)?;
    let connection_task = tokio::spawn(connection);
    let request = hyper::Request::builder()
        .method("POST")
        .uri(path)
        .header("host", "localhost")
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(serde_json::to_vec(body)?)))
        .map_err(|error| CompareError::Request(error.to_string()))?;
    sender.ready().await.map_err(CompareError::Http)?;
    let sent_at = Instant::now();
    let response = sender
        .send_request(request)
        .await
        .map_err(CompareError::Http)?;
    let status = response.status().as_u16();
    let body = response
        .into_body()
        .collect()
        .await
        .map_err(CompareError::Http)?
        .to_bytes();
    let seconds = sent_at.elapsed().as_secs_f64();
    connection_task.abort();
    Ok(PostedJson {
        status,
        body,
        seconds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_split_across_frames_are_read_once_each() {
        let mut reading = StreamReading::default();
        let start = Instant::now();
        reading
            .take(b"data: {\"choices\":[{\"delta\":{\"content\":\"He", start)
            .expect("a partial event waits");
        assert!(reading.first_token_at.is_none());
        reading
            .take(
                b"llo\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n",
                start,
            )
            .expect("the event is read");
        reading
            .take(
                b"data: {\"choices\":[],\"usage\":{\"completion_tokens\":7,\"prompt_tokens\":3}}\ndata: [DONE]\n",
                start,
            )
            .expect("the usage is read");
        assert_eq!(reading.text, "Hello");
        assert_eq!(reading.first_token_at, Some(start));
        assert_eq!(reading.output_tokens, Some(7));
        assert_eq!(reading.prompt_tokens, Some(3));
        assert_eq!(reading.cached_tokens, None);
    }

    #[test]
    fn thinking_text_counts_as_a_token_arriving_but_not_as_answer_text() {
        let mut reading = StreamReading::default();
        let start = Instant::now();
        reading
            .take(
                b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hm\"}}]}\n",
                start,
            )
            .expect("the event is read");
        assert_eq!(reading.first_token_at, Some(start));
        assert!(reading.text.is_empty());
    }

    #[test]
    fn the_reason_the_answer_ended_is_kept() {
        let mut reading = StreamReading::default();
        reading
            .take(
                b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n",
                Instant::now(),
            )
            .expect("the event is read");
        assert_eq!(reading.finish_reason.as_deref(), Some("length"));
    }

    /// An engine that sends two tokens with a 200 and closes the connection
    /// before `data: [DONE]`.
    async fn engine_that_cuts_its_stream() -> crate::compare::target::Target {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("Failed to bind a loopback port");
        let target = crate::compare::target::Target::Loopback(
            listener.local_addr().expect("Failed to read the address"),
        );
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("Failed to accept");
            let mut request = Vec::new();
            while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                let mut chunk = [0_u8; 4096];
                let count = stream.read(&mut chunk).await.expect("Failed to read");
                assert!(count > 0, "the request ended early");
                request.extend_from_slice(&chunk[..count]);
            }
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n\
                      data: {\"choices\":[{\"delta\":{\"content\":\"A \"}}]}\n\n\
                      data: {\"choices\":[{\"delta\":{\"content\":\"pump\"}}]}\n\n",
                )
                .await
                .expect("Failed to write");
        });
        target
    }

    #[tokio::test]
    async fn a_stream_cut_before_its_end_marker_counts_as_failed() {
        let target = engine_that_cuts_its_stream().await;
        let chat_call = ChatCall {
            model: "m".to_string(),
            user_text: "Name a machine.".to_string(),
            output_token_limit: 8,
            answer_schema: None,
            no_thinking_fields: serde_json::Map::new(),
        };
        let result = call(&target, &chat_call).await.expect("the call is read");
        assert_eq!(result.text, "A pump");
        assert_eq!(result.stream_end, StreamEnd::CutBeforeEndMarker);
        let failure =
            crate::compare::workloads::failure_of(&result).expect("a cut stream is a failure");
        assert!(failure.contains("before its end marker"), "{failure}");
    }

    #[test]
    fn an_event_that_is_not_json_is_an_error() {
        let mut reading = StreamReading::default();
        let failed = reading.take(b"data: {not json\n", Instant::now());
        assert!(matches!(failed, Err(CompareError::StreamEvent(_))));
    }
}

#[cfg(test)]
mod body_tests {
    use super::ChatCall;

    /// specs/0077 EFM-14: each engine's own no-thinking field reaches the
    /// request beside the prompt.
    #[test]
    fn the_engines_no_thinking_fields_are_sent() {
        let mut fields = serde_json::Map::new();
        fields.insert("reasoning_effort".to_string(), "none".into());
        let call = ChatCall {
            model: "m".to_string(),
            user_text: "Say hello. /no_think".to_string(),
            output_token_limit: 4,
            answer_schema: None,
            no_thinking_fields: fields,
        };
        let body = call.body();
        assert_eq!(body["reasoning_effort"], "none");
        assert_eq!(body["messages"][0]["content"], "Say hello. /no_think");
    }
}
