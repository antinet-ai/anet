//! Reranking (specs/0149, RRK-15): documents scored against a query by a
//! reranker on the service, best first.

use serde::{Deserialize, Serialize};

/// One rerank call. Only the query and the documents are needed: with no
/// model named the site's one reranker answers, long documents are cut to
/// fit and say so, and the answer leaves the documents' text out. Read from
/// JSON (as the C interface does), a field it does not name is refused rather
/// than dropped.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RerankRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub query: String,
    pub documents: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_n: Option<u32>,
    #[serde(default)]
    pub return_documents: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens_per_doc: Option<u32>,
    #[serde(default = "cut_long_documents")]
    pub truncate: bool,
}

fn cut_long_documents() -> bool {
    true
}

impl RerankRequest {
    pub fn new(query: impl Into<String>, documents: Vec<String>) -> Self {
        Self {
            model: None,
            query: query.into(),
            documents,
            top_n: None,
            return_documents: false,
            max_tokens_per_doc: None,
            truncate: true,
        }
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Keep only the best `count` results.
    pub fn top_n(mut self, count: u32) -> Self {
        self.top_n = Some(count);
        self
    }

    /// Put each document's text in its result.
    pub fn return_documents(mut self) -> Self {
        self.return_documents = true;
        self
    }

    /// Cut each document to at most `tokens` tokens.
    pub fn max_tokens_per_doc(mut self, tokens: u32) -> Self {
        self.max_tokens_per_doc = Some(tokens);
        self
    }

    /// Refuse a document that does not fit instead of cutting it.
    pub fn refuse_long_documents(mut self) -> Self {
        self.truncate = false;
        self
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RerankDocument {
    pub text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RerankResult {
    /// The document's place in the request.
    pub index: u32,
    /// How well the document answers the query, from 0 to 1.
    pub relevance_score: f32,
    /// The document was cut from its end to fit the model.
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankDocument>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RerankUsage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
    pub truncated_documents: u32,
}

/// The results, best first.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Reranked {
    pub model: String,
    pub results: Vec<RerankResult>,
    pub usage: RerankUsage,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RRK-15: the request sends only what the caller set, and the answer
    /// reads as the service writes it.
    #[test]
    fn a_request_sends_what_was_set_and_reads_the_answer() {
        let plain =
            serde_json::to_value(RerankRequest::new("seal", vec!["a".to_string()])).unwrap();
        assert_eq!(
            plain,
            serde_json::json!({
                "query": "seal",
                "documents": ["a"],
                "return_documents": false,
                "truncate": true,
            })
        );
        let full = serde_json::to_value(
            RerankRequest::new("seal", vec!["a".to_string()])
                .model("bge")
                .top_n(3)
                .return_documents()
                .max_tokens_per_doc(128)
                .refuse_long_documents(),
        )
        .unwrap();
        assert_eq!(full["model"], "bge");
        assert_eq!(full["top_n"], 3);
        assert_eq!(full["return_documents"], true);
        assert_eq!(full["max_tokens_per_doc"], 128);
        assert_eq!(full["truncate"], false);

        let answer: Reranked = serde_json::from_value(serde_json::json!({
            "object": "list",
            "model": "bge",
            "results": [
                {"index": 1, "relevance_score": 0.9, "truncated": false, "document": {"text": "b"}},
                {"index": 0, "relevance_score": 0.1, "truncated": true}
            ],
            "usage": {"prompt_tokens": 20, "total_tokens": 20, "truncated_documents": 1}
        }))
        .unwrap();
        assert_eq!(answer.results[0].index, 1);
        assert_eq!(answer.results[0].document.as_ref().unwrap().text, "b");
        assert!(answer.results[1].truncated && answer.results[1].document.is_none());
        assert_eq!(answer.usage.truncated_documents, 1);
    }
}
