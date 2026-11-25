//! What the anet service and a typed-decision runner say to each other over their private channel
//! (specs/0047, TSV-6). The service greets, hands over each verified file in its own packet, asks
//! for the load, then sends one decision at a time; the runner answers each in order.

use anet_typed_decision::RawDecision;
use anet_worker_channel::framing::{PacketLimits, WireFile};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Version 2 (specs/0048) names the runtime in the load and reports the peak memory; version 3
/// (specs/0111, GDR-4) names the device.
pub const RUNNER_PROTOCOL_VERSION: u32 = 3;

/// Where the runner loads its model (specs/0111, GDR-4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RunnerDevice {
    Cpu,
    /// A CUDA device by its index, with the runtime bundle's NVIDIA libraries.
    Cuda {
        index: u32,
    },
}

/// The most one packet may hold either way: a request body is bounded by the service first, and
/// a reply carries scores for at most 256 questions of at most 255 options.
pub const RUNNER_PACKET_LIMITS: PacketLimits = PacketLimits {
    max_bytes: 16 << 20,
    max_parts: 1,
};

/// The codes a runner refuses a request with: the request is at fault, not the model.
pub const TOO_MANY_OPTIONS: &str = "TOO_MANY_OPTIONS";
pub const INVALID_REQUEST: &str = "INVALID_REQUEST";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ToRunner {
    Hello {
        version: u32,
    },
    /// One verified file of the bundle, under the name the graph and the loader know it by.
    File {
        name: String,
        file: WireFile,
    },
    /// Load ONNX Runtime from the handed runtime library, then the model from the files handed
    /// over: the graph, its tokenizer and its decision configuration, on the device named, with
    /// this many CPU threads.
    Load {
        runtime: String,
        graph: String,
        tokenizer: String,
        decision: String,
        threads: u32,
        device: RunnerDevice,
        /// The runtime bundle's NVIDIA libraries in the order to load them; empty for the CPU.
        cuda_libraries: Vec<String>,
    },
    /// Score every question about the state; `questions` is the engine's question JSON.
    Decide {
        state: Value,
        questions: Value,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum FromRunner {
    Hello {
        version: u32,
    },
    /// `peak_resident_bytes` is the most memory the runner has held so far (specs/0048, TRF-6).
    Loaded {
        device: String,
        precision: String,
        engine: String,
        peak_resident_bytes: u64,
    },
    Decided {
        raw: RawDecision,
        peak_resident_bytes: u64,
    },
    /// The request cannot be answered by this model (`TOO_MANY_OPTIONS`, `INVALID_REQUEST`).
    Refused {
        code: String,
        message: String,
    },
    /// The model failed; the runner may not be usable any more.
    Failed {
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn messages_round_trip_and_refuse_unknown_fields() {
        let messages = [
            ToRunner::Hello { version: 1 },
            ToRunner::File {
                name: "model.onnx".into(),
                file: WireFile::Descriptor { index: 0 },
            },
            ToRunner::Load {
                runtime: "libonnxruntime.so.1.28.0".into(),
                graph: "model.onnx".into(),
                tokenizer: "tokenizer.json".into(),
                decision: "decision.json".into(),
                threads: 3,
                device: RunnerDevice::Cpu,
                cuda_libraries: Vec::new(),
            },
            ToRunner::Load {
                runtime: "libonnxruntime.so.1.28.0".into(),
                graph: "model.onnx".into(),
                tokenizer: "tokenizer.json".into(),
                decision: "decision.json".into(),
                threads: 3,
                device: RunnerDevice::Cuda { index: 0 },
                cuda_libraries: vec!["libcudart.so.13".into(), "libcublas.so.13".into()],
            },
            ToRunner::Decide {
                state: json!("hello"),
                questions: json!({"q": {"type": "noul"}}),
            },
        ];
        for message in messages {
            let text = serde_json::to_string(&message).unwrap();
            assert_eq!(serde_json::from_str::<ToRunner>(&text).unwrap(), message);
        }
        for unknown in [
            json!({"type": "hello", "version": 1, "extra": true}),
            json!({"type": "load", "runtime": "r", "graph": "g", "tokenizer": "t", "decision": "d", "threads": 1, "device": "gpu"}),
            json!({"type": "shutdown"}),
        ] {
            assert!(serde_json::from_value::<ToRunner>(unknown).is_err());
        }
        assert!(
            serde_json::from_value::<FromRunner>(
                json!({"type": "failed", "message": "x", "code": 1})
            )
            .is_err()
        );
    }
}
