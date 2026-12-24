//! A database read by a process of its own (specs/0170, CNX-10).

use anet_connections::{
    CallError, CallLimits, CallResult, DatabaseProcess, HelperProgram, ProgramDeaths, Source,
    StopSignal,
};
use rusqlite::Connection;
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tempfile::TempDir;

struct Shop {
    _place: TempDir,
    path: PathBuf,
    writer: Connection,
}

impl Shop {
    fn new() -> Self {
        let place = tempfile::tempdir().unwrap();
        let path = place.path().canonicalize().unwrap().join("shop (1) %.db");
        let writer = Connection::open(&path).unwrap();
        writer
            .execute_batch(
                "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT);
                 INSERT INTO orders (customer) VALUES ('Ada'), ('Bo');",
            )
            .unwrap();
        Self {
            _place: place,
            path,
            writer,
        }
    }

    fn query(&self, sql: &str, limits: &CallLimits) -> Result<CallResult, CallError> {
        reader_of(&self.path).call("query", &json!({ "sql": sql }), limits)
    }
}

fn reader_of(path: &std::path::Path) -> DatabaseProcess {
    let reader = HelperProgram {
        executable: PathBuf::from(env!("CARGO_BIN_EXE_anet-database-reader")),
        arguments: Vec::new(),
    };
    DatabaseProcess::new(reader, path.to_path_buf())
}

fn limits(max_result_bytes: usize) -> CallLimits {
    CallLimits {
        max_result_bytes,
        stop: StopSignal::after(Duration::from_secs(30)),
        deaths: ProgramDeaths::default(),
    }
}

#[test]
fn tables_and_rows_come_back_with_their_source() {
    let shop = Shop::new();
    let tables = reader_of(&shop.path)
        .call("tables", &json!({}), &limits(4096))
        .unwrap();
    assert_eq!(tables.text, "orders (id INTEGER, customer TEXT)");
    let sql = "SELECT customer FROM orders ORDER BY id";
    let result = shop.query(sql, &limits(4096)).unwrap();
    assert!(result.text.contains("Ada") && result.text.contains("Bo"));
    assert_eq!(
        result.sources,
        [Source::Query {
            statement: sql.to_string(),
            row_count: 2
        }]
    );
}

#[test]
fn a_database_in_use_with_its_log_is_read_and_left_as_it_was() {
    let shop = Shop::new();
    shop.writer
        .execute_batch(
            "PRAGMA journal_mode = WAL; PRAGMA wal_autocheckpoint = 0;
             INSERT INTO orders (customer) VALUES ('Cy');",
        )
        .unwrap();
    let files = || {
        let mut files: Vec<_> = fs::read_dir(shop.path.parent().unwrap())
            .unwrap()
            .map(|entry| {
                let path = entry.unwrap().path();
                (fs::read(&path).unwrap(), path)
            })
            .collect();
        files.sort();
        files
    };
    let before = files();
    assert_eq!(before.len(), 3);
    let result = shop
        .query("SELECT count(*) FROM orders", &limits(4096))
        .unwrap();
    assert_eq!(result.text.lines().nth(1), Some("3"));
    assert!(files() == before);
}

#[test]
fn local_time_is_the_systems_own() {
    let shop = Shop::new();
    let sql = "SELECT strftime('%Y-%m-%d %H', 'now', 'localtime')";
    let here = || -> String { shop.writer.query_row(sql, [], |row| row.get(0)).unwrap() };
    let before = here();
    let result = shop.query(sql, &limits(4096)).unwrap();
    let there = result.text.lines().nth(1).unwrap().to_string();
    assert!([before, here()].contains(&there), "{there}");
}

#[test]
fn a_refusal_reaches_the_caller_as_it_was_given() {
    let shop = Shop::new();
    assert_eq!(
        shop.query("DELETE FROM orders", &limits(4096)),
        Err(CallError::StatementNotAllowed)
    );
    assert_eq!(
        shop.query("SELECT 1; SELECT 2", &limits(4096)),
        Err(CallError::NotOneReadingStatement)
    );
    let absent = shop.path.with_file_name("absent.db");
    assert_eq!(
        reader_of(&absent).call("tables", &json!({}), &limits(4096)),
        Err(CallError::DatabaseUnavailable)
    );
}

const ENDLESS: &str =
    "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT max(i) FROM n";

#[test]
fn a_call_ends_at_its_deadline_and_when_it_is_stopped() {
    let shop = Shop::new();
    let started = Instant::now();
    let at_deadline = CallLimits {
        max_result_bytes: 4096,
        stop: StopSignal::after(Duration::from_millis(300)),
        deaths: ProgramDeaths::default(),
    };
    assert_eq!(shop.query(ENDLESS, &at_deadline), Err(CallError::TimedOut));
    let stopped = limits(4096);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(300));
            stopped.stop.stop();
        });
        assert_eq!(shop.query(ENDLESS, &stopped), Err(CallError::Stopped));
    });
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[test]
fn a_statement_that_needs_too_much_memory_is_refused() {
    let shop = Shop::new();
    let hoard = "WITH RECURSIVE n(i, blob) AS (
                     SELECT 1, hex(printf('%.*c', 1000000, 'x'))
                     UNION ALL SELECT i + 1, blob || i FROM n WHERE i < 400
                 ) SELECT count(*) FROM (SELECT blob FROM n ORDER BY blob DESC, i)";
    let refused = shop.query(hoard, &limits(4096));
    assert_eq!(refused, Err(CallError::TooMuchWork));
}

#[test]
fn a_reader_that_cannot_run_or_answers_nonsense_is_an_error() {
    let shop = Shop::new();
    let absent = shop.path.with_file_name("no-such-program");
    let echo = PathBuf::from(if cfg!(windows) {
        r"C:\Windows\System32\hostname.exe"
    } else {
        "/bin/echo"
    });
    for executable in [absent, echo] {
        let reader = HelperProgram {
            executable,
            arguments: Vec::new(),
        };
        let outcome =
            DatabaseProcess::new(reader, shop.path.clone()).call("tables", &json!({}), &limits(64));
        assert!(
            matches!(outcome, Err(CallError::ReaderFailed(_))),
            "{outcome:?}"
        );
    }
}
