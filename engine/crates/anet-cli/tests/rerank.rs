//! `anet import` and `anet rerank` against a running service (specs/0149,
//! RRK-1, RRK-14, RRK-19): a reranker imported without `--role` is stored
//! as one and says so, and `anet rerank` without `--model` uses the site's
//! one reranker and is refused, naming them, while the site holds none or
//! several. Needs `TEST_MODEL` and `ANET_TEST_RERANK_MODEL`.

use anet_serve::{ServeConfig, Service};
use anet_test_support::{PERSON_PASSWORD, SignedModelSite};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

const QUERY: &str = "boiler feed pump";
const DOCUMENTS: [&str; 3] = [
    "night shift rota",
    "the pump that feeds the boiler",
    "lube oil filter change",
];

struct Outcome {
    succeeded: bool,
    stdout: String,
    stderr: String,
}

fn anet(site: &SignedModelSite, arguments: &[&str], stdin: Option<String>) -> Outcome {
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_anet"))
        .args(arguments)
        .arg("--socket")
        .arg(&site.socket_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    if let Some(text) = stdin {
        use std::io::Write;
        input.write_all(text.as_bytes()).unwrap();
    }
    drop(input);
    let output = child.wait_with_output().unwrap();
    Outcome {
        succeeded: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

async fn anet_in_background(
    site: &std::sync::Arc<SignedModelSite>,
    arguments: Vec<String>,
    stdin: Option<String>,
) -> Outcome {
    let site = std::sync::Arc::clone(site);
    tokio::task::spawn_blocking(move || {
        let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
        anet(&site, &arguments, stdin)
    })
    .await
    .unwrap()
}

fn rerank_arguments(model: Option<&str>) -> Vec<String> {
    let mut arguments = vec!["rerank".to_string(), QUERY.to_string()];
    arguments.extend(DOCUMENTS.iter().map(|document| document.to_string()));
    if let Some(model) = model {
        arguments.extend(["--model".to_string(), model.to_string()]);
    }
    arguments
}

fn import_arguments(name: &str, role: Option<&str>) -> Vec<String> {
    let reranker = PathBuf::from(
        std::env::var_os("ANET_TEST_RERANK_MODEL")
            .expect("Set ANET_TEST_RERANK_MODEL to a reranker's GGUF file"),
    );
    let mut arguments = vec![
        "import".to_string(),
        reranker.to_string_lossy().into_owned(),
        "--name".to_string(),
        name.to_string(),
        "--as".to_string(),
        "engineer".to_string(),
    ];
    if let Some(role) = role {
        arguments.extend(["--role".to_string(), role.to_string()]);
    }
    arguments
}

/// The scores `anet rerank` printed, in its order, with each document's
/// index.
fn printed_ranking(stdout: &str) -> Vec<(f64, usize)> {
    stdout
        .lines()
        .map(|line| {
            let (score, rest) = line.split_once("  [").unwrap();
            let (index, _) = rest.split_once(']').unwrap();
            (score.parse().unwrap(), index.parse().unwrap())
        })
        .collect()
}

#[tokio::test]
async fn rerank_uses_the_one_reranker_and_names_them_otherwise() {
    let site = std::sync::Arc::new(SignedModelSite::prepare(|_| {}));
    let service = Service::open(ServeConfig {
        listener_path: site.socket_path.clone(),
        store_root: site.store_root.clone(),
        access_directory: site.access_directory.clone(),
        security_log_directory: site.log_directory.clone(),
        records_directory: None,
        site_key: SignedModelSite::site_key(),
        vendor_anchors: vec![site.vendor_anchor()],
        memory_bytes: 16 << 30,
        threads: NonZeroU32::new(2).unwrap(),
        tasks: Vec::new(),
        worker: None,
        measuring: None,
        network: None,
        local_api: None,
        console: None,
        typed_runner: None,
        npu_card: None,
        lm_worker: None,
        npu_lm_worker: None,
        socket_group: None,
        board_port: None,
        release: None,
    })
    .unwrap();
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let service_task = tokio::spawn(service.run(async move {
        let _ = shutdown_rx.await;
    }));
    for _ in 0..200 {
        if anet_test_support::listener_ready(&site.socket_path) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let none = anet_in_background(&site, rerank_arguments(None), None).await;
    assert!(!none.succeeded, "{}", none.stdout);
    assert!(none.stderr.contains("holds no reranker"), "{}", none.stderr);

    let imported = anet_in_background(
        &site,
        import_arguments("first-reranker", None),
        Some(format!("{PERSON_PASSWORD}\n")),
    )
    .await;
    assert!(imported.succeeded, "{}", imported.stderr);
    assert!(
        imported
            .stdout
            .contains("imported first-reranker v1 (reranking)"),
        "{}",
        imported.stdout
    );

    let one = anet_in_background(&site, rerank_arguments(None), None).await;
    assert!(one.succeeded, "{}", one.stderr);
    let ranking = printed_ranking(&one.stdout);
    assert_eq!(ranking.len(), DOCUMENTS.len(), "{}", one.stdout);
    assert_eq!(ranking[0].1, 1, "{}", one.stdout);
    assert!(
        ranking.windows(2).all(|pair| pair[0].0 >= pair[1].0),
        "{}",
        one.stdout
    );

    let imported = anet_in_background(
        &site,
        import_arguments("second-reranker", Some("reranking")),
        Some(format!("{PERSON_PASSWORD}\n")),
    )
    .await;
    assert!(imported.succeeded, "{}", imported.stderr);
    assert!(
        imported.stdout.contains("(reranking)"),
        "{}",
        imported.stdout
    );

    let several = anet_in_background(&site, rerank_arguments(None), None).await;
    assert!(!several.succeeded, "{}", several.stdout);
    assert!(
        several
            .stderr
            .contains("several rerankers (first-reranker, second-reranker)"),
        "{}",
        several.stderr
    );
    let named = anet_in_background(&site, rerank_arguments(Some("second-reranker")), None).await;
    assert!(named.succeeded, "{}", named.stderr);
    let named_ranking = printed_ranking(&named.stdout);
    assert_eq!(
        named_ranking
            .iter()
            .map(|(_, index)| *index)
            .collect::<Vec<_>>(),
        ranking.iter().map(|(_, index)| *index).collect::<Vec<_>>()
    );

    let _ = shutdown_tx.send(());
    service_task.await.unwrap().unwrap();
}
