//! `POST /v1/rerank` and `POST /rerank` on a signed reranker over the
//! service's socket (specs/0149): the role read at import, the answer's
//! order and shape, cutting long documents, access, the site's one
//! reranker, and every SDK. Needs `TEST_MODEL` (the chat model the fixture
//! imports), `ANET_TEST_RERANK_MODEL` (a reranker's GGUF file) and
//! `ANET_TEST_EMBEDDING_MODEL` (an embedding model's GGUF file).

mod common;

use common::rerank_site::{RERANK_MODEL, rerank_body, rerank_model_path, site_with_reranker};
use common::sdk::{Sdk, run_sdk};
use common::{Connection, Running, config, events_named};

const QUERY: &str = "boiler feed pump";
const RELATED: &str = "the pump that feeds the boiler";

/// About nine tokens a sentence, against the 8,192 a reranker is served with
/// at most.
fn longer_than_any_context() -> String {
    "The pump that feeds the boiler was inspected. ".repeat(1_800)
}

fn documents() -> serde_json::Value {
    serde_json::json!([
        "night shift rota",
        RELATED,
        "lube oil filter change",
        RELATED
    ])
}

async fn reranked(
    client: &mut Connection,
    path: &str,
    body: serde_json::Value,
) -> serde_json::Value {
    let (status, answer) = client.request("POST", path, Some(body)).await;
    assert_eq!(status, 200, "{answer}");
    answer
}

async fn refused(client: &mut Connection, body: serde_json::Value) -> String {
    let (status, answer) = client.request("POST", "/v1/rerank", Some(body)).await;
    assert_eq!(status, 400, "{answer}");
    answer["error"]["message"].as_str().unwrap().to_string()
}

fn results(answer: &serde_json::Value) -> &Vec<serde_json::Value> {
    answer["results"].as_array().unwrap()
}

fn score(result: &serde_json::Value) -> f64 {
    result["relevance_score"].as_f64().unwrap()
}

/// RRK-4: best first, equal scores in the order sent, each score from 0 to 1.
fn assert_best_first(answer: &serde_json::Value) {
    for pair in results(answer).windows(2) {
        let (first, second) = (&pair[0], &pair[1]);
        assert!(score(first) >= score(second), "{answer}");
        if score(first) == score(second) {
            assert!(
                first["index"].as_u64() < second["index"].as_u64(),
                "{answer}"
            );
        }
    }
    assert!(
        results(answer)
            .iter()
            .all(|result| (0.0..=1.0).contains(&score(result))),
        "{answer}"
    );
}

/// RRK-3, RRK-4, RRK-7, RRK-9: both paths, the order, `top_n`, the texts
/// asked for, the usage, the shapes retrieval tools send, and long
/// documents cut and counted, or refused when the caller says so.
#[tokio::test]
async fn the_route_ranks_cuts_and_refuses() {
    let site = site_with_reranker();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;

    let answer = reranked(&mut client, "/v1/rerank", rerank_body(QUERY, documents())).await;
    assert_eq!(answer["object"], "list");
    assert_eq!(answer["model"], RERANK_MODEL);
    assert_eq!(results(&answer).len(), 4);
    assert_best_first(&answer);
    let best = results(&answer)[0]["index"].as_u64().unwrap();
    assert!(
        best == 1 || best == 3,
        "the related document first: {answer}"
    );
    assert!(score(&results(&answer)[0]) > 0.5, "{answer}");
    assert!(score(&results(&answer)[3]) < 0.5, "{answer}");
    assert!(
        results(&answer)
            .iter()
            .all(|result| result.get("document").is_none() && result["truncated"] == false),
        "{answer}"
    );
    let tokens = answer["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(tokens > 4, "{answer}");
    assert_eq!(answer["usage"]["total_tokens"], tokens);
    assert_eq!(answer["usage"]["truncated_documents"], 0);

    let other_path = reranked(&mut client, "/rerank", rerank_body(QUERY, documents())).await;
    assert_eq!(
        other_path["results"], answer["results"],
        "both paths answer alike"
    );

    // The shape tools send: documents as objects with their text, the
    // texts asked back, fields this route does not read ignored.
    let objects: Vec<serde_json::Value> = documents()
        .as_array()
        .unwrap()
        .iter()
        .map(|text| serde_json::json!({ "text": text }))
        .collect();
    let mut tool_body = rerank_body(QUERY, serde_json::json!(objects));
    tool_body["top_n"] = serde_json::json!(2);
    tool_body["return_documents"] = serde_json::json!(true);
    tool_body["rank_fields"] = serde_json::json!(["text"]);
    let top = reranked(&mut client, "/v1/rerank", tool_body).await;
    assert_eq!(results(&top).len(), 2);
    for (kept, full) in results(&top).iter().zip(results(&answer)) {
        assert_eq!(kept["index"], full["index"]);
        assert_eq!(kept["relevance_score"], full["relevance_score"]);
        let index = kept["index"].as_u64().unwrap() as usize;
        assert_eq!(kept["document"]["text"], documents()[index], "{top}");
    }
    let mut more_than_sent = rerank_body(QUERY, documents());
    more_than_sent["top_n"] = serde_json::json!(10);
    let all = reranked(&mut client, "/v1/rerank", more_than_sent).await;
    assert_eq!(all["results"], answer["results"]);

    // RRK-7: a document too long for the context is cut from its end, on
    // that result only, and counted.
    let long_document = longer_than_any_context();
    let long = reranked(
        &mut client,
        "/v1/rerank",
        rerank_body(
            QUERY,
            serde_json::json!(["night shift rota", long_document]),
        ),
    )
    .await;
    assert_best_first(&long);
    for result in results(&long) {
        assert_eq!(result["truncated"], result["index"] == 1, "{long}");
    }
    assert_eq!(long["usage"]["truncated_documents"], 1);

    let mut kept_whole = rerank_body(
        QUERY,
        serde_json::json!(["night shift rota", long_document]),
    );
    kept_whole["truncate"] = serde_json::json!(false);
    let refusal = refused(&mut client, kept_whole).await;
    assert!(refusal.contains("document 1"), "{refusal}");
    assert!(refusal.contains("tokens and room for"), "{refusal}");

    // `max_tokens_per_doc` cuts shorter than the context.
    let mut short = rerank_body(QUERY, documents());
    short["max_tokens_per_doc"] = serde_json::json!(2);
    let cut = reranked(&mut client, "/v1/rerank", short).await;
    assert!(
        cut["usage"]["prompt_tokens"].as_u64().unwrap() < tokens,
        "{cut}"
    );
    let cut_count = results(&cut)
        .iter()
        .filter(|result| result["truncated"] == true)
        .count() as u64;
    assert!(cut_count >= 3, "{cut}");
    assert_eq!(cut["usage"]["truncated_documents"], cut_count);

    // The query is never cut: one with no room left for a document is
    // refused with its length and the limit.
    let long_query = "boiler feed pump ".repeat(3000);
    let refusal = refused(&mut client, rerank_body(&long_query, documents())).await;
    assert!(refusal.contains("query"), "{refusal}");
    assert!(refusal.contains("at most 8192"), "{refusal}");

    let refusals = events_named(&site, &running.log, "request_refused");
    let fields: Vec<&str> = refusals
        .iter()
        .map(|event| event["fields"]["field"].as_str().unwrap())
        .collect();
    assert_eq!(fields, vec!["documents", "query"], "{refusals:?}");
    running.stop().await;
}

/// RRK-8, RRK-13: a caller without `Embed` is refused before any model is
/// loaded or any text tokenized, and the refusal is recorded; the roles
/// that embed rerank with nothing more granted.
#[tokio::test]
async fn a_caller_without_embed_is_refused_before_the_engine() {
    let site = site_with_reranker();
    let running = Running::start(config(&site, 16 << 30)).await;

    let mut observer = running.connect().await;
    observer.login("observer").await;
    for path in ["/v1/rerank", "/rerank"] {
        let (status, body) = observer
            .request("POST", path, Some(rerank_body(QUERY, documents())))
            .await;
        assert_eq!(status, 403, "{body}");
        assert_eq!(body["error"]["type"], "refused");
    }
    assert!(running.engine.loaded().is_empty(), "no model was loaded");
    assert!(events_named(&site, &running.log, "model_loaded").is_empty());
    let refusals = events_named(&site, &running.log, "access_refused");
    assert_eq!(refusals.len(), 2, "{refusals:?}");
    for refusal in &refusals {
        assert_eq!(refusal["fields"]["action"], "Embed", "{refusal}");
        assert!(
            refusal["fields"]["resource"]
                .as_str()
                .unwrap()
                .contains(RERANK_MODEL),
            "{refusal}"
        );
    }

    let mut product = running.connect().await;
    reranked(&mut product, "/v1/rerank", rerank_body(QUERY, documents())).await;
    let mut engineer = running.connect().await;
    engineer.login("engineer").await;
    reranked(&mut engineer, "/v1/rerank", rerank_body(QUERY, documents())).await;
    running.stop().await;
}

/// RRK-1, RRK-2, RRK-19: the import reads a reranker's role from its
/// header, a request without `model` takes the site's one reranker and is
/// refused, naming them, when the site holds none or several, and a
/// changed byte of a signed reranker is refused.
#[tokio::test]
async fn the_role_is_read_at_import_and_the_one_reranker_answers() {
    use anet_client::{Client, ConnectOptions, ModelImport, RerankRequest};
    let embedding_model = std::path::PathBuf::from(
        std::env::var("ANET_TEST_EMBEDDING_MODEL")
            .expect("ANET_TEST_EMBEDDING_MODEL names a GGUF embedding model"),
    );
    let site = anet_test_support::SignedModelSite::prepare(|_| {});
    let running = Running::start(config(&site, 16 << 30)).await;
    let options = ConnectOptions {
        socket: Some(running.socket_path.clone()),
        ..ConnectOptions::default()
    };
    let mut engineer = Client::connect(&options).await.unwrap();
    engineer
        .login("engineer", anet_test_support::PERSON_PASSWORD)
        .await
        .unwrap();
    let import = |model: &std::path::Path, name: &str, role: Option<&str>| ModelImport {
        model: model.to_path_buf(),
        parts: Vec::new(),
        name: name.to_string(),
        version: None,
        role: role.map(str::to_string),
        projector: None,
        drafter: None,
        for_board: false,
        ports: None,
        source: None,
    };
    let unnamed =
        || RerankRequest::new(QUERY, vec![RELATED.to_string(), "night shift rota".into()]);
    let mut product = Client::connect(&options).await.unwrap();

    let none = product.rerank(&unnamed()).await.unwrap_err();
    assert_eq!(none.status(), Some(400), "{none}");
    assert!(none.to_string().contains("holds no reranker"), "{none}");
    assert!(none.to_string().contains("`anet pull reranker`"), "{none}");

    let first = engineer
        .import_model(&import(&rerank_model_path(), "first-reranker", None))
        .await
        .unwrap();
    assert_eq!(first["role"], "reranking", "{first}");
    let one = product.rerank(&unnamed()).await.unwrap();
    assert_eq!(one.model, "first-reranker");
    assert_eq!(one.results[0].index, 0, "{one:?}");
    let short_name = RerankRequest {
        model: Some("reranker".to_string()),
        ..unnamed()
    };
    let unknown = product.rerank(&short_name).await.unwrap_err();
    assert_eq!(unknown.status(), Some(404), "{unknown}");

    let embedding = engineer
        .import_model(&import(&embedding_model, "plain-embedding", None))
        .await
        .unwrap();
    assert_eq!(embedding["role"], "embedding", "{embedding}");
    let headless = engineer
        .import_model(&import(
            &embedding_model,
            "not-a-reranker",
            Some("reranking"),
        ))
        .await
        .unwrap_err();
    assert_eq!(headless.status(), Some(400), "{headless}");
    assert!(
        headless.to_string().contains("no scoring head"),
        "{headless}"
    );

    let second = engineer
        .import_model(&import(
            &rerank_model_path(),
            "second-reranker",
            Some("reranking"),
        ))
        .await
        .unwrap();
    assert_eq!(second["role"], "reranking", "{second}");
    let several = product.rerank(&unnamed()).await.unwrap_err();
    assert_eq!(several.status(), Some(400), "{several}");
    assert!(
        several
            .to_string()
            .contains("several rerankers (first-reranker, second-reranker)"),
        "{several}"
    );
    let named = product
        .rerank(&unnamed().model("second-reranker"))
        .await
        .unwrap();
    assert_eq!(named.model, "second-reranker");
    for (from_second, from_first) in named.results.iter().zip(&one.results) {
        assert_eq!(from_second.index, from_first.index);
    }
    running.stop().await;

    // A copy, not a link, so the changed byte never reaches the original.
    let entry = "changed-reranker.gguf";
    let source = common::site_directory(&site, "changed-source");
    let signed_path = source.join(entry);
    std::fs::copy(rerank_model_path(), &signed_path).unwrap();
    anet_trust::sign::sign_bundle_directory(
        &source,
        &anet_trust::sign::BundleSpec {
            role: anet_trust::ModelRole::reranking(),
            kind: anet_trust::BundleKind::Base,
            version: 9,
            base_bundle: None,
            entry: entry.to_string(),
        },
        &site.vendor_keys,
    )
    .unwrap();
    let mut changed = std::fs::read(&signed_path).unwrap();
    let last = changed.len() - 1;
    changed[last] ^= 1;
    std::fs::write(&signed_path, &changed).unwrap();
    let opened = site.open();
    let engineer_session = opened
        .access
        .login_person(
            "engineer",
            &anet_trust::Password::new(anet_test_support::PERSON_PASSWORD),
        )
        .unwrap();
    let refusal = opened.store.import(&engineer_session, &source).unwrap_err();
    assert!(
        refusal
            .to_string()
            .contains("does not match the SHA-256 digest"),
        "{refusal}"
    );
}

/// RRK-15: the Rust SDK sends every field and reads the answer as the
/// route gives it, and the service's refusals come back as errors.
#[tokio::test]
async fn the_rust_client_reranks() {
    use anet_client::{Client, ConnectOptions, RerankRequest};
    let site = site_with_reranker();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = Client::connect(&ConnectOptions {
        socket: Some(running.socket_path.clone()),
        ..ConnectOptions::default()
    })
    .await
    .unwrap();
    let texts: Vec<String> = documents()
        .as_array()
        .unwrap()
        .iter()
        .map(|text| text.as_str().unwrap().to_string())
        .collect();

    let answer = client
        .rerank(&RerankRequest::new(QUERY, texts.clone()).model(RERANK_MODEL))
        .await
        .unwrap();
    let direct = client
        .request_json("POST", "/v1/rerank", Some(&rerank_body(QUERY, documents())))
        .await
        .unwrap();
    assert_eq!(answer.model, RERANK_MODEL);
    assert_eq!(answer.results.len(), 4);
    for (typed, raw) in answer.results.iter().zip(results(&direct)) {
        assert_eq!(u64::from(typed.index), raw["index"].as_u64().unwrap());
        assert!((f64::from(typed.relevance_score) - score(raw)).abs() < 1e-6);
        assert!(typed.document.is_none());
    }

    let asked = client
        .rerank(
            &RerankRequest::new(QUERY, texts.clone())
                .top_n(1)
                .return_documents()
                .max_tokens_per_doc(64),
        )
        .await
        .unwrap();
    assert_eq!(asked.results.len(), 1);
    assert_eq!(asked.results[0].document.as_ref().unwrap().text, RELATED);
    assert_eq!(asked.usage.truncated_documents, 0);

    let long = longer_than_any_context();
    let refusal = client
        .rerank(&RerankRequest::new(QUERY, vec![long]).refuse_long_documents())
        .await
        .unwrap_err();
    assert_eq!(refusal.status(), Some(400), "{refusal}");
    assert!(refusal.to_string().contains("document 0"), "{refusal}");
    running.stop().await;
}

/// RRK-15, RRK-19: each SDK's rerank tests against this site's one
/// reranker. Ignored because each SDK's tool fetches its locked packages on
/// its first run; run them with `--ignored`.
async fn the_sdk_reranks(sdk: Sdk) {
    let site = site_with_reranker();
    let running = Running::start(config(&site, 16 << 30)).await;
    let environment = [
        ("ANET_TEST_RERANK_MODEL_NAME", RERANK_MODEL.to_string()),
        ("ANET_TEST_PERSON", "engineer".to_string()),
        (
            "ANET_TEST_PASSWORD",
            anet_test_support::PERSON_PASSWORD.to_string(),
        ),
    ];
    run_sdk(sdk, &running.socket_path, "rerank", &environment).await;
    running.stop().await;
}

#[tokio::test]
#[ignore]
async fn the_python_sdk_reranks() {
    the_sdk_reranks(Sdk::Python).await;
}

#[tokio::test]
#[ignore]
async fn the_node_sdk_reranks() {
    the_sdk_reranks(Sdk::Node).await;
}

#[tokio::test]
#[ignore]
async fn the_dotnet_sdk_reranks() {
    the_sdk_reranks(Sdk::DotNet).await;
}

#[tokio::test]
#[ignore]
async fn the_cpp_sdk_reranks() {
    the_sdk_reranks(Sdk::Cpp).await;
}
