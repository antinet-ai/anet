//! The address a personal site's owner opens for editors, over the running
//! service (specs/0172, FIM-36 to FIM-42, FIM-44): who may open it, what it
//! answers, and that a key ends at once. No model is needed.

#[path = "editor_address/apps_address.rs"]
mod apps_address;
mod common;
#[cfg(any(target_os = "linux", target_os = "macos", windows))]
#[path = "editor_address/local_port.rs"]
mod local_port;
#[path = "editor_address/site.rs"]
mod site;

use common::scripted_engine::{MODEL, Written};
use serde_json::json;
use site::{EDITOR, Editor, Site, free_port, is_closed, opened, reopened_log, status_with};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[tokio::test(flavor = "multi_thread")]
async fn the_holder_of_the_key_sees_the_models_and_nothing_else_of_the_site() {
    let site = Site::personal();
    let running = site.start().await;
    let mut owner = running.connect().await;
    let (port, key) = opened(&mut owner, json!({ "port": free_port() })).await;
    let key = key.expect("the first opening makes a key");
    assert_eq!(key.len(), 64);

    let bearer = format!("Bearer {key}");
    let headers = [("authorization", bearer.as_str())];
    let mut editor = Editor::connect(port).await;
    let (status, models) = editor.send("GET", "/v1/models", &headers, None).await;
    assert_eq!((status, &models["data"][0]["id"]), (200, &json!(MODEL)));
    let (status, tags) = editor.send("GET", "/api/tags", &headers, None).await;
    assert_eq!((status, &tags["models"][0]["name"]), (200, &json!(MODEL)));
    let (status, _) = editor.send("HEAD", "/api/tags", &headers, None).await;
    assert_eq!(status, 200);
    let asked = Some(json!({ "model": MODEL }));
    let (status, shown) = editor.send("POST", "/api/show", &headers, asked).await;
    assert_eq!(status, 200, "{shown}");

    for (method, path) in [
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/messages"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/embeddings"),
        ("POST", "/api/chat"),
        ("DELETE", "/api/delete"),
        ("GET", "/api/ps"),
        ("GET", "/api/version"),
        ("GET", "/"),
        ("GET", "/health"),
        ("GET", "/metrics"),
        ("GET", "/console/"),
        ("GET", "/v1/status"),
        ("GET", "/v1/settings"),
        ("PUT", "/v1/settings"),
        ("GET", "/v1/records"),
        ("GET", "/v1/connections"),
        ("GET", "/v1/people"),
        ("POST", "/v1/login"),
        ("POST", "/v1/models"),
        ("POST", "/v1/models/load"),
        ("DELETE", "/v1/models/scripted"),
        ("GET", "/api/show"),
        ("POST", "/v1/service/stop"),
        ("PUT", EDITOR),
        ("DELETE", EDITOR),
    ] {
        let (status, answer) = editor.send(method, path, &headers, Some(json!({}))).await;
        assert_eq!(status, 404, "{method} {path}: {answer}");
    }
    drop(editor);
    running.stop().await;
}

/// FIM-40: a text is completed, and nothing goes through a chat template.
#[tokio::test(flavor = "multi_thread")]
async fn the_holder_of_the_key_completes_text_and_holds_no_conversation() {
    let site = Site::personal();
    let answer = || vec![Written::Text("sum;")];
    let running = site
        .start_with(None, vec![answer(), answer(), answer()])
        .await;
    let mut owner = running.connect().await;
    let (port, key) = opened(&mut owner, json!({ "port": free_port() })).await;
    let bearer = format!("Bearer {}", key.unwrap());
    let headers = [("authorization", bearer.as_str())];
    let mut editor = Editor::connect(port).await;

    // Longer than the one name the listings take.
    let prompt = "let a = 1;\n".repeat(10_000);
    let body = Some(json!({ "model": MODEL, "prompt": prompt }));
    let (status, whole) = editor.send("POST", "/v1/completions", &headers, body).await;
    assert_eq!(status, 200, "{whole}");
    assert_eq!(whole["choices"][0]["text"], "sum;");
    for raw in [
        json!({ "raw": true }),
        json!({ "template": "{{ .Prompt }}" }),
    ] {
        let mut body = json!({ "model": MODEL, "prompt": "return ", "stream": false });
        body.as_object_mut()
            .unwrap()
            .extend(raw.as_object().unwrap().clone());
        let (status, answer) = editor
            .send("POST", "/api/generate", &headers, Some(body))
            .await;
        assert_eq!((status, &answer["response"]), (200, &json!("sum;")));
    }
    let warm = Some(json!({ "model": MODEL, "stream": false }));
    let (status, answer) = editor.send("POST", "/api/generate", &headers, warm).await;
    assert_eq!((status, &answer["done_reason"]), (200, &json!("load")));

    let chat = Some(json!({ "model": MODEL, "prompt": "Who are you?" }));
    let (status, answer) = editor.send("POST", "/api/generate", &headers, chat).await;
    assert_eq!(status, 400, "{answer}");
    let (status, _) = editor.send("GET", "/v1/completions", &headers, None).await;
    assert_eq!(status, 404);
    drop(editor);
    running.stop().await;
}

/// FIM-26: an editor asks while a person types, over as many connections as
/// it likes, and the key's one session has eight completions at once.
#[tokio::test(flavor = "multi_thread")]
async fn eight_completions_of_the_key_run_at_once_and_no_more() {
    let site = Site::personal();
    let endless = || vec![Written::Text("a"), Written::Waits];
    let running = site
        .start_with(None, (0..10).map(|_| endless()).collect())
        .await;
    let mut owner = running.connect().await;
    let (port, key) = opened(&mut owner, json!({ "port": free_port() })).await;
    let bearer = format!("Bearer {}", key.unwrap());
    let headers = [("authorization", bearer.as_str())];
    let streaming = json!({ "model": MODEL, "prompt": "return ", "stream": true });
    let mut answers = Vec::new();
    for _ in 0..8 {
        let mut editor = Editor::connect(port).await;
        let answer = editor
            .open("POST", "/v1/completions", &headers, Some(streaming.clone()))
            .await;
        assert_eq!(answer.status(), 200);
        answers.push((editor, answer));
    }

    let mut ninth = Editor::connect(port).await;
    let (status, refusal) = ninth
        .send("POST", "/v1/completions", &headers, Some(streaming.clone()))
        .await;
    assert_eq!(status, 429, "{refusal}");
    assert_eq!(refusal["error"]["type"], "too_many_in_flight");

    answers.pop();
    let mut has_its_place = false;
    for _ in 0..200 {
        let answer = ninth
            .open("POST", "/v1/completions", &headers, Some(streaming.clone()))
            .await;
        has_its_place = answer.status() == 200;
        if has_its_place {
            break;
        }
        drop(answer);
        ninth = Editor::connect(port).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(has_its_place, "a caller that left keeps its place");
    drop((answers, ninth));
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn without_the_key_from_a_page_or_under_another_name_a_request_is_refused() {
    let site = Site::personal();
    let running = site.start().await;
    let mut owner = running.connect().await;
    let (port, key) = opened(&mut owner, json!({ "port": free_port() })).await;
    let right = format!("Bearer {}", key.unwrap());
    let wrong = format!("Bearer {}", "0".repeat(64));
    let raw_key = right.strip_prefix("Bearer ").unwrap();
    let own_name = format!("127.0.0.1:{port}");
    let local_name = format!("localhost:{port}");
    let cases: Vec<(u16, Vec<(&str, &str)>)> = vec![
        (401, vec![]),
        (401, vec![("authorization", &wrong)]),
        (401, vec![("authorization", raw_key)]),
        (401, vec![("x-api-key", raw_key)]),
        (
            401,
            vec![("authorization", &right), ("authorization", &wrong)],
        ),
        (
            403,
            vec![("authorization", &right), ("host", "evil.example")],
        ),
        (403, vec![("authorization", &right), ("host", "127.0.0.1")]),
        (403, vec![("authorization", &right), ("host", &local_name)]),
        (
            403,
            vec![
                ("authorization", &right),
                ("origin", "https://evil.example"),
            ],
        ),
        (403, vec![("authorization", &right), ("origin", "null")]),
        (
            403,
            vec![
                ("authorization", &right),
                ("host", &own_name),
                ("origin", "http://127.0.0.1"),
            ],
        ),
    ];
    for path in [
        "/v1/models",
        "/api/tags",
        "/v1/completions",
        "/no/such/route",
    ] {
        for (expected, headers) in &cases {
            let mut editor = Editor::connect(port).await;
            let (status, answer) = editor.send("GET", path, headers, None).await;
            assert_eq!(status, *expected, "{path} {headers:?}: {answer}");
            assert!(!answer.to_string().contains(raw_key));
            editor.has_been_closed().await;
        }
    }
    // A page asks first whether it may send the key; it may not.
    let mut page = Editor::connect(port).await;
    let preflight = [
        ("origin", "https://evil.example"),
        ("access-control-request-method", "GET"),
    ];
    let (status, _) = page.send("OPTIONS", "/v1/models", &preflight, None).await;
    assert_eq!(status, 403);

    running.stop().await;
    let log = reopened_log(&site);
    let refused: u64 = site
        .events(&log)
        .iter()
        .filter(|record| record["event"] == "editor_requests_refused")
        .flat_map(|record| {
            [
                "without_key",
                "foreign_host",
                "web_page",
                "other_account",
                "unknown_account",
                "too_many_connections",
            ]
            .map(|reason| record["fields"][reason].as_u64().unwrap())
        })
        .sum();
    assert_eq!(refused, cases.len() as u64 * 4 + 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_key_and_closing_end_the_old_key_on_open_connections_too() {
    let site = Site::personal();
    let running = site.start().await;
    let mut owner = running.connect().await;
    let (port, first) = opened(&mut owner, json!({ "port": free_port() })).await;
    let first = first.unwrap();
    let mut open_connection = Editor::connect(port).await;
    assert_eq!(open_connection.ask(&first).await.0, 200);

    let (same_port, second) = opened(&mut owner, json!({ "new_key": true })).await;
    let second = second.unwrap();
    assert_eq!(same_port, port);
    assert_ne!(first, second);
    open_connection.has_been_closed().await;
    assert_eq!(status_with(port, &first).await, 401);

    let mut open_connection = Editor::connect(port).await;
    assert_eq!(open_connection.ask(&second).await.0, 200);
    let (status, answer) = owner.request("DELETE", EDITOR, None).await;
    assert_eq!((status, &answer["closed"]), (200, &json!(true)));
    open_connection.has_been_closed().await;
    assert!(is_closed(port).await);
    let (_, answer) = owner.request("DELETE", EDITOR, None).await;
    assert_eq!(answer["closed"], false);

    let (_, third) = opened(&mut owner, json!({ "port": port })).await;
    let third = third.expect("a closed address has forgotten its key");
    assert_eq!(status_with(port, &second).await, 401);
    assert_eq!(status_with(port, &third).await, 200);

    for (event, times) in [
        ("editor_address_opened", 2),
        ("editor_key_replaced", 1),
        ("editor_address_closed", 1),
    ] {
        assert_eq!(site.count(&running.log, event), times, "{event}");
    }
    running.stop().await;
    let stored = site.stored_bytes();
    for key in [&first, &second, &third] {
        let found = stored
            .windows(key.len())
            .any(|bytes| bytes == key.as_bytes());
        assert!(!found, "a key was stored or logged");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn it_opens_again_with_the_service_and_moves_without_a_new_key() {
    let site = Site::personal();
    let running = site.start().await;
    let mut owner = running.connect().await;
    let (port, key) = opened(&mut owner, json!({ "port": free_port() })).await;
    let key = key.unwrap();
    assert_eq!(opened(&mut owner, json!({})).await, (port, None));
    drop(owner);
    running.stop().await;
    assert!(is_closed(port).await);

    let running = site.start().await;
    assert_eq!(status_with(port, &key).await, 200);
    let mut owner = running.connect().await;
    let elsewhere = free_port();
    let moved = opened(&mut owner, json!({ "port": elsewhere })).await;
    assert_eq!(moved, (elsewhere, None));
    assert!(is_closed(port).await);
    assert_eq!(status_with(elsewhere, &key).await, 200);
    owner.request("DELETE", EDITOR, None).await;
    drop(owner);
    running.stop().await;

    let running = site.start().await;
    assert!(is_closed(elsewhere).await);
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_taken_port_changes_nothing_and_does_not_stop_the_service() {
    let site = Site::personal();
    let running = site.start().await;
    let mut owner = running.connect().await;
    let other_program = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let taken = other_program.local_addr().unwrap().port();
    let (status, answer) = owner
        .request("PUT", EDITOR, Some(json!({ "port": taken })))
        .await;
    assert_eq!(status, 409, "{answer}");
    assert!(answer.to_string().contains(&taken.to_string()), "{answer}");
    assert_eq!(site.count(&running.log, "editor_address_opened"), 0);

    let (port, key) = opened(&mut owner, json!({ "port": free_port() })).await;
    let key = key.unwrap();
    let wanted = json!({ "port": taken, "new_key": true });
    let (status, _) = owner.request("PUT", EDITOR, Some(wanted)).await;
    assert_eq!(status, 409);
    assert_eq!(status_with(port, &key).await, 200);
    let (status, answer) = owner
        .request("PUT", EDITOR, Some(json!({ "port": 0 })))
        .await;
    assert_eq!(status, 400, "{answer}");
    assert_eq!(status_with(port, &key).await, 200);
    drop(owner);
    running.stop().await;

    // Another program has taken the port by the time the service starts.
    let other_program = std::net::TcpListener::bind(("127.0.0.1", port)).unwrap();
    let running = site.start().await;
    let mut owner = running.connect().await;
    let (_, status) = owner.request("GET", "/v1/status", None).await;
    assert_eq!(status["editor"], json!({ "port": port, "open": false }));
    let (status, _) = owner.request("PUT", EDITOR, Some(json!({}))).await;
    assert_eq!(status, 409);
    drop(other_program);
    assert_eq!(opened(&mut owner, json!({})).await, (port, None));
    let (_, status) = owner.request("GET", "/v1/status", None).await;
    assert_eq!(status["editor"], json!({ "port": port, "open": true }));
    assert_eq!(status_with(port, &key).await, 200);
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_enterprise_site_opens_none_for_anyone() {
    let site = Site::enterprise();
    let running = site.start().await;
    let port = free_port();
    for person in ["configure-admin", "security-admin", "operator"] {
        let mut connection = running.connect().await;
        if person == "security-admin" {
            let password = anet_test_support::SECURITY_ADMIN_PASSWORD;
            connection.login_with(person, password).await;
        } else {
            connection.login(person).await;
        }
        let (status, answer) = connection
            .request("PUT", EDITOR, Some(json!({ "port": port })))
            .await;
        assert_eq!(status, 403, "{person}: {answer}");
        assert!(answer.to_string().contains("personal site"), "{answer}");
        let (status, _) = connection.request("DELETE", EDITOR, None).await;
        assert_eq!(status, 403, "{person}");
    }
    assert!(is_closed(port).await);
    assert!(!site.folders[1].join("editor.json").exists());
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_thousand_connections_write_one_login_and_one_record_of_refusals() {
    let site = Site::personal();
    let running = site.start().await;
    let mut owner = running.connect().await;
    let (port, key) = opened(&mut owner, json!({ "port": free_port() })).await;
    let key = key.unwrap();
    let logins = site.count(&running.log, "login_succeeded");
    let before = running.log.head().unwrap().seq;
    for _ in 0..500 {
        assert_eq!(status_with(port, &key).await, 200);
        assert_eq!(status_with(port, "wrong").await, 401);
    }
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert_eq!(site.count(&running.log, "login_succeeded"), logins + 1);
    let refusals = site.count(&running.log, "editor_requests_refused");
    let written = running.log.head().unwrap().seq - before;
    // One login, and one record of refusals for each minute this took.
    assert_eq!(written, 1 + refusals as u64);
    assert!((1..=2).contains(&refusals), "{refusals}");
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_program_on_every_address_of_the_port_keeps_it() {
    let site = Site::personal();
    let running = site.start().await;
    let mut owner = running.connect().await;
    for everywhere in ["0.0.0.0:0", "[::]:0"] {
        let other_program = std::net::TcpListener::bind(everywhere).unwrap();
        let taken = other_program.local_addr().unwrap().port();
        let wanted = Some(json!({ "port": taken }));
        let (status, answer) = owner.request("PUT", EDITOR, wanted).await;
        assert_eq!(status, 409, "{everywhere}: {answer}");
    }
    assert_eq!(site.count(&running.log, "editor_address_opened"), 0);
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_body_above_the_sites_limit_is_refused() {
    let site = Site::personal();
    let running = site.start().await;
    let mut owner = running.connect().await;
    let (_, settings) = owner.request("GET", "/v1/settings", None).await;
    let limit = settings["serve"]["max_request_bytes"].as_u64().unwrap() as usize;
    let (port, key) = opened(&mut owner, json!({ "port": free_port() })).await;
    let bearer = format!("Bearer {}", key.unwrap());
    let headers = [("authorization", bearer.as_str())];
    let mut editor = Editor::connect(port).await;
    let body = Some(json!({ "model": "a".repeat(limit) }));
    let (status, _) = editor.send("POST", "/api/show", &headers, body).await;
    assert_eq!(status, 413);
    running.stop().await;
}

/// A request whose head has the key and whose body never ends.
async fn unfinished_request(port: u16, key: &str) -> tokio::net::TcpStream {
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let head = format!(
        "POST /api/show HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{{\"model\":"
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    // The service has read the head once a request that came later is answered.
    assert_eq!(status_with(port, key).await, 200);
    stream
}

#[tokio::test(flavor = "multi_thread")]
async fn closing_cuts_off_a_request_in_progress() {
    let site = Site::personal();
    let running = site.start().await;
    let mut owner = running.connect().await;
    let (port, key) = opened(&mut owner, json!({ "port": free_port() })).await;
    let mut unfinished = unfinished_request(port, &key.unwrap()).await;
    let begun = Instant::now();
    owner.request("DELETE", EDITOR, None).await;
    let mut answer = Vec::new();
    let _ = unfinished.read_to_end(&mut answer).await;
    assert!(answer.is_empty(), "{}", String::from_utf8_lossy(&answer));
    assert!(begun.elapsed() < Duration::from_secs(5));
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_caller_that_never_finishes_cannot_keep_the_service_from_stopping() {
    let site = Site::personal();
    let running = site.start().await;
    let mut owner = running.connect().await;
    let (port, key) = opened(&mut owner, json!({ "port": free_port() })).await;
    let key = key.unwrap();
    let _no_end_of_body = unfinished_request(port, &key).await;
    let mut no_end_of_head = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let whole_and_half = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\n\r\nGET /v1/models HTTP/1.1\r\nHost:"
    );
    no_end_of_head
        .write_all(whole_and_half.as_bytes())
        .await
        .unwrap();
    let mut first_bytes = [0; 12];
    no_end_of_head.read_exact(&mut first_bytes).await.unwrap();
    assert_eq!(&first_bytes, b"HTTP/1.1 200");
    let mut never_reads = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let request = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\n\r\n"
    );
    let many = request.repeat(100);
    // Until neither side's buffers take any more.
    while tokio::time::timeout(
        Duration::from_secs(1),
        never_reads.write_all(many.as_bytes()),
    )
    .await
    .is_ok_and(|written| written.is_ok())
    {}
    drop(owner);
    tokio::time::timeout(Duration::from_secs(25), running.stop())
        .await
        .expect("the service stops");
}
