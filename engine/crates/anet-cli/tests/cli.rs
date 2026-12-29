//! `anet` against a running service on the signed test model (specs/0015,
//! SRV-21): `list`, `status`, `run` with a prompt, `chat` with a piped
//! message (specs/0153), and `import` as an engineer whose password arrives
//! on stdin. Needs `TEST_MODEL`.

use anet_serve::{ServeConfig, Service};
use anet_test_support::{PERSON_PASSWORD, SIGNED_MODEL_NAME, SignedModelSite};
use std::num::NonZeroU32;
use std::process::Stdio;
use std::time::Duration;

#[tokio::test]
async fn list_status_run_and_import_work_over_the_socket() {
    let site = SignedModelSite::prepare(|_| {});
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

    let run_in_background = |arguments: Vec<String>, stdin: Option<String>| {
        let site_socket = site.socket_path.clone();
        tokio::task::spawn_blocking(move || {
            let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
            let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_anet"));
            command
                .args(&arguments)
                .arg("--socket")
                .arg(&site_socket)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut child = command.spawn().unwrap();
            match stdin {
                Some(text) => {
                    use std::io::Write;
                    child
                        .stdin
                        .take()
                        .unwrap()
                        .write_all(text.as_bytes())
                        .unwrap();
                }
                None => drop(child.stdin.take()),
            }
            let output = child.wait_with_output().unwrap();
            (
                output.status.success(),
                String::from_utf8_lossy(&output.stdout).into_owned(),
                String::from_utf8_lossy(&output.stderr).into_owned(),
            )
        })
    };

    let (ok, stdout, stderr) = run_in_background(vec!["list".into()], None).await.unwrap();
    assert!(ok, "{stderr}");
    assert!(stdout.contains(SIGNED_MODEL_NAME), "{stdout}");

    let (ok, stdout, stderr) = run_in_background(
        vec![
            "run".into(),
            SIGNED_MODEL_NAME.into(),
            "Say hello.".into(),
            "--max-tokens".into(),
            "4".into(),
        ],
        None,
    )
    .await
    .unwrap();
    assert!(ok, "{stderr}");
    assert!(!stdout.trim().is_empty(), "no answer: {stderr}");

    // specs/0153 TCH-14, TCH-15: `chat` sends a piped message once, and only
    // the answer reaches stdout, without a single escape.
    let (ok, stdout, stderr) = run_in_background(
        vec![
            "chat".into(),
            SIGNED_MODEL_NAME.into(),
            "--max-tokens".into(),
            "4".into(),
        ],
        Some("  Say hello.\n\n".to_string()),
    )
    .await
    .unwrap();
    assert!(ok, "{stderr}");
    assert!(!stdout.trim().is_empty(), "no answer: {stderr}");
    assert!(!stdout.contains('\u{1b}'), "{stdout:?}");

    let (ok, stdout, stderr) = run_in_background(
        vec!["chat".into(), SIGNED_MODEL_NAME.into()],
        Some(" \n".into()),
    )
    .await
    .unwrap();
    assert!(!ok && stdout.is_empty(), "{stdout}");
    assert!(stderr.contains("stdin held no message"), "{stderr}");

    let (ok, stdout, stderr) = run_in_background(vec!["status".into()], None)
        .await
        .unwrap();
    assert!(ok, "{stderr}");
    assert!(
        stdout.contains(&format!("loaded: {SIGNED_MODEL_NAME}")),
        "{stdout}"
    );

    let (ok, stdout, stderr) = run_in_background(
        vec![
            "import".into(),
            site.model_path.to_string_lossy().into_owned(),
            "--name".into(),
            "site-model".into(),
            "--version".into(),
            "1".into(),
            "--as".into(),
            "engineer".into(),
        ],
        Some(format!("{PERSON_PASSWORD}\n")),
    )
    .await
    .unwrap();
    assert!(ok, "{stderr}");
    assert!(stdout.contains("imported site-model v1"), "{stdout}");

    let (ok, stdout, stderr) = run_in_background(vec!["list".into()], None).await.unwrap();
    assert!(ok, "{stderr}");
    assert!(stdout.contains("site-model"), "{stdout}");

    // specs/0086 PSM-7: a directory is a bundle the vendor signed, sent as
    // it is; a second send finds it already imported.
    let bundle = site.workspace.path().join("sensor-bundle");
    anet_test_support::private_directory(&bundle);
    std::fs::write(bundle.join("model.xml"), b"<net/>").unwrap();
    std::fs::write(bundle.join("model.bin"), [1u8, 2, 3, 4]).unwrap();
    anet_trust::sign::sign_bundle_directory(
        &bundle,
        &anet_trust::sign::BundleSpec {
            role: anet_trust::ModelRole::new("sensor-pattern".to_string()).unwrap(),
            kind: anet_trust::BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: "model.xml".to_string(),
        },
        &site.vendor_keys,
    )
    .unwrap();
    let import_bundle = || {
        run_in_background(
            vec![
                "import".into(),
                bundle.to_string_lossy().into_owned(),
                "--as".into(),
                "engineer".into(),
            ],
            Some(format!("{PERSON_PASSWORD}\n")),
        )
    };
    let (ok, stdout, stderr) = import_bundle().await.unwrap();
    assert!(ok, "{stderr}");
    assert!(
        stdout.contains("sensor-pattern v1 from vendor imported"),
        "{stdout}"
    );
    let (ok, stdout, stderr) = import_bundle().await.unwrap();
    assert!(ok, "{stderr}");
    assert!(stdout.contains("was already imported"), "{stdout}");
    let (ok, _, stderr) = run_in_background(
        vec![
            "import".into(),
            bundle.to_string_lossy().into_owned(),
            "--version".into(),
            "2".into(),
        ],
        None,
    )
    .await
    .unwrap();
    assert!(!ok);
    assert!(
        stderr.contains("carries its own name, version and role"),
        "{stderr}"
    );

    let _ = shutdown_tx.send(());
    service_task.await.unwrap().unwrap();
}
