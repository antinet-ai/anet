use super::*;

fn body(value: serde_json::Value) -> RerankBody {
    serde_json::from_value(value).unwrap()
}

fn refused(value: serde_json::Value) -> String {
    match bound_rerank(body(value)) {
        Err(ServeError::Bound { field, reason }) => format!("{field}: {reason}"),
        other => panic!("expected a bound, got {other:?}"),
    }
}

fn ranked(scores: &[f32]) -> Vec<RankedDocument> {
    scores
        .iter()
        .map(|score| RankedDocument {
            score: *score,
            tokens: 10,
            truncated: false,
        })
        .collect()
}

/// RRK-3, RRK-19: the least a caller sends is a query and its documents;
/// the model may be left out, cutting is on, documents stay out of the
/// answer, and a document may come as an object with its text.
#[test]
fn a_query_and_documents_are_enough() {
    let bounded = bound_rerank(body(serde_json::json!({
        "query": "pump seal",
        "documents": ["the seal", {"text": "the bearing"}],
    })))
    .unwrap();
    assert_eq!(bounded.model, None);
    assert_eq!(bounded.request.documents, vec!["the seal", "the bearing"]);
    assert!(bounded.request.truncate);
    assert_eq!(bounded.request.max_tokens_per_doc, None);
    assert_eq!(bounded.top_n, None);
    assert!(!bounded.return_documents);
}

/// RRK-9: every bound names its field, and a document by its place.
#[test]
fn every_bound_names_its_field() {
    let documents = serde_json::json!(["a"]);
    assert_eq!(
        refused(serde_json::json!({"documents": documents})),
        "query: is required"
    );
    assert_eq!(
        refused(serde_json::json!({"query": "", "documents": documents})),
        "query: is empty"
    );
    assert_eq!(
        refused(serde_json::json!({"query": 4, "documents": documents})),
        "query: is a string"
    );
    assert_eq!(
        refused(serde_json::json!({"query": "q"})),
        "documents: is required"
    );
    assert_eq!(
        refused(serde_json::json!({"query": "q", "documents": []})),
        "documents: holds no document"
    );
    assert_eq!(
        refused(serde_json::json!({"query": "q", "documents": ["a", ""]})),
        "documents: document 1 is empty"
    );
    assert_eq!(
        refused(serde_json::json!({"query": "q", "documents": ["a", 7]})),
        "documents: document 1 is not a string"
    );
    assert_eq!(
        refused(serde_json::json!({"query": "q", "documents": [{"title": "a"}]})),
        "documents: document 0 is an object without a text string"
    );
    assert_eq!(
        refused(serde_json::json!({"query": "q", "documents": ["a\u{0}"]})),
        "documents: document 0 holds a NUL character"
    );
    let too_many = vec!["d"; MAX_RERANK_DOCUMENTS + 1];
    assert_eq!(
        refused(serde_json::json!({"query": "q", "documents": too_many})),
        format!("documents: at most {MAX_RERANK_DOCUMENTS} documents are allowed")
    );
    assert_eq!(
        refused(serde_json::json!({"query": "q", "documents": documents, "top_n": 0})),
        "top_n: is a whole number of at least 1"
    );
    assert_eq!(
        refused(
            serde_json::json!({"query": "q", "documents": documents, "max_tokens_per_doc": -3})
        ),
        "max_tokens_per_doc: is a whole number of at least 1"
    );
}

/// RRK-4: best first, equal scores in the order sent, cut to `top_n`, and
/// the text only when asked for.
#[test]
fn results_are_best_first_with_ties_in_request_order() {
    let documents: Vec<String> = ["a", "b", "c", "d"].map(String::from).to_vec();
    let results = ranked_results(
        documents.clone(),
        &ranked(&[0.2, 0.9, 0.5, 0.9]),
        None,
        false,
    )
    .unwrap();
    let order: Vec<u32> = results.iter().map(|result| result.index).collect();
    assert_eq!(order, vec![1, 3, 2, 0]);
    assert!(results.iter().all(|result| result.document.is_none()));

    let top = ranked_results(
        documents.clone(),
        &ranked(&[0.2, 0.9, 0.5, 0.9]),
        Some(2),
        true,
    )
    .unwrap();
    assert_eq!(top.len(), 2);
    assert_eq!(
        top[0].document,
        Some(RerankDocumentText {
            text: "b".to_string()
        })
    );

    let more_than_sent = ranked_results(
        documents.clone(),
        &ranked(&[0.1, 0.2, 0.3, 0.4]),
        Some(10),
        false,
    )
    .unwrap();
    assert_eq!(more_than_sent.len(), 4);

    assert!(ranked_results(documents, &ranked(&[0.1]), None, false).is_err());
}

/// RRK-4: the answer is the shape rerank clients read.
#[test]
fn the_answer_has_the_common_rerank_shape() {
    let response = RerankResponse {
        object: "list",
        model: "reranker".to_string(),
        results: vec![RerankResult {
            index: 2,
            relevance_score: 0.75,
            truncated: true,
            document: None,
        }],
        usage: RerankUsage {
            prompt_tokens: 40,
            total_tokens: 40,
            truncated_documents: 1,
        },
    };
    assert_eq!(
        serde_json::to_value(&response).unwrap(),
        serde_json::json!({
            "object": "list",
            "model": "reranker",
            "results": [{"index": 2, "relevance_score": 0.75, "truncated": true}],
            "usage": {"prompt_tokens": 40, "total_tokens": 40, "truncated_documents": 1},
        })
    );
}
