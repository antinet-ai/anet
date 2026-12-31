//! A database read by a process of its own (specs/0170, CNX-10), and a table of a conversation
//! read in the same way (specs/0186, TQA-10).

use anet_connections::{
    CallError, CallLimits, CallResult, ConversationTables, DatabaseProcess, FoundTables,
    HelperProgram, ProgramDeaths, Source, StopSignal,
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
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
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
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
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

const VISITS: &str = "Site;Date;Cost;Weight\nIzmir;03.04.2026;3,10;1,234\nAnkara;13.04.2026;4,25;2,345\n\
    Van;14.04.2026;1,00;1,234\nRize;15.04.2026;2,00;1,234\nMus;16.04.2026;5,00;1,234\n\
    Total;;15,35;";

fn tables_read_by(executable: PathBuf) -> ConversationTables {
    let reader = HelperProgram {
        executable,
        arguments: Vec::new(),
    };
    ConversationTables::new(reader, FoundTables::in_texts([VISITS]), 4096).unwrap()
}

fn query_visits(sql: &str, limits: &CallLimits) -> Result<CallResult, CallError> {
    tables_read_by(PathBuf::from(env!("CARGO_BIN_EXE_anet-database-reader")))
        .call(&json!({ "sql": sql }), limits)
}

/// specs/0186, TQA-4, TQA-5, TQA-8 and TQA-10.
#[test]
fn a_table_of_the_conversation_is_read_in_the_same_process() {
    let sql = "SELECT site, cost FROM table_1 WHERE date >= '2026-04-14' ORDER BY cost";
    let result = query_visits(sql, &limits(4096)).unwrap();
    assert_eq!(
        result.text,
        "site | cost\nVan | 1\nRize | 2\nMus | 5\n3 rows\nAdded up over these rows: cost = 8"
    );
    let all = query_visits("SELECT sum(cost), count(*) FROM table_1", &limits(4096)).unwrap();
    assert_eq!(all.text.lines().nth(1), Some("15.35 | 5"));
    let unsettled = query_visits("SELECT sum(weight) FROM table_1", &limits(4096));
    assert!(matches!(unsettled, Err(CallError::UnsettledColumn { .. })));
}

#[test]
fn a_query_over_a_table_ends_in_time_and_within_its_memory() {
    let in_a_moment = CallLimits {
        max_result_bytes: 4096,
        stop: StopSignal::after(Duration::from_millis(500)),
        deaths: ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    };
    assert_eq!(
        query_visits(ENDLESS, &in_a_moment),
        Err(CallError::TimedOut)
    );
    let hoard = "WITH RECURSIVE n(i, blob) AS (
                     SELECT 1, hex(printf('%.*c', 1000000, 'x'))
                     UNION ALL SELECT i + 1, blob || i FROM n WHERE i < 400
                 ) SELECT count(*) FROM (SELECT blob FROM n ORDER BY blob DESC, i)";
    assert_eq!(
        query_visits(hoard, &limits(4096)),
        Err(CallError::TooMuchWork)
    );
}

#[test]
fn a_table_is_not_read_without_its_process() {
    let nonsense = PathBuf::from(if cfg!(windows) {
        r"C:\Windows\System32\hostname.exe"
    } else {
        "/bin/echo"
    });
    for executable in [PathBuf::from("/no/such/program"), nonsense] {
        let outcome = tables_read_by(executable).call(&json!({ "sql": "SELECT 1" }), &limits(4096));
        assert!(
            matches!(outcome, Err(CallError::ReaderFailed(_))),
            "{outcome:?}"
        );
    }
}

/// The reader holds the table in memory: while it works on one, the only
/// things it has open are its pipes and the system's own files.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn the_process_that_reads_a_table_opens_no_file() {
    use std::process::Command;
    let slow = limits(4096);
    std::thread::scope(|scope| {
        let call = scope.spawn(|| query_visits(ENDLESS, &slow));
        let reader = env!("CARGO_BIN_EXE_anet-database-reader");
        let started = Instant::now();
        let process = loop {
            let found = Command::new("pgrep")
                .args(["-P", &std::process::id().to_string(), "-f", reader])
                .output()
                .unwrap();
            let found = String::from_utf8(found.stdout).unwrap();
            // The process has read its request once it uses the processor.
            if let Some(process) = found.lines().next()
                && started.elapsed() > Duration::from_secs(2)
            {
                break process.to_string();
            }
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "it never started"
            );
            std::thread::sleep(Duration::from_millis(50));
        };
        let open: Vec<String> = if cfg!(target_os = "linux") {
            fs::read_dir(format!("/proc/{process}/fd"))
                .unwrap()
                .map(|entry| fs::read_link(entry.unwrap().path()).unwrap())
                .map(|target| target.display().to_string())
                .collect()
        } else {
            let listed = Command::new("lsof")
                .args(["-a", "-p", &process, "-d", "0-999", "-Fn"])
                .output()
                .unwrap();
            String::from_utf8(listed.stdout)
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix('n'))
                .map(str::to_string)
                .collect()
        };
        slow.stop.stop();
        assert_eq!(call.join().unwrap(), Err(CallError::Stopped));
        assert!(!open.is_empty());
        for file in &open {
            // GitHub's Macs hand their programs open control channels of the
            // kernel, which are no files; the reader opens none itself.
            let is_expected = file == "/dev/null"
                || file.starts_with("pipe:")
                || file.starts_with("[ctl com.apple.")
                || file.starts_with("->0x")
                || file.is_empty();
            assert!(is_expected, "{open:?}");
        }
    });
}
