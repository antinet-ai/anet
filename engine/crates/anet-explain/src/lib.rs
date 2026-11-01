pub mod chat;
pub mod errors;
pub mod llm;
pub mod memory;
pub mod sampler_config;
pub mod template;
pub mod tokenizer;

pub fn send_llamacpp_logs_to_tracing() {
    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(true));
}

#[cfg(test)]
pub mod test_utils {
    use crate::llm::{get_model, ComputeDevice, Model};
    use std::sync::{Arc, Once};

    static INIT: Once = Once::new();

    /// Initialize tracing for tests
    pub fn init_test_tracing() {
        INIT.call_once(|| {
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::TRACE)
                .with_timer(tracing_subscriber::fmt::time::uptime())
                .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
                .try_init()
                .ok();
        });
    }

    /// Get path to test model from TEST_MODEL env var or default to "model.gguf"
    pub fn test_model_path() -> String {
        std::env::var("TEST_MODEL").unwrap_or_else(|_| "model.gguf".to_string())
    }

    /// Load the test model on the CPU, using every core
    pub fn load_test_model() -> Arc<Model> {
        let path = test_model_path();
        let n_threads = std::thread::available_parallelism()
            .ok()
            .and_then(|cores| std::num::NonZeroU32::try_from(cores).ok())
            .expect("Failed to read the CPU core count for tests");
        Arc::new(
            get_model(&path, ComputeDevice::Cpu, n_threads)
                .unwrap_or_else(|e| panic!("Failed to load test model from {}: {:?}", path, e)),
        )
    }
}
