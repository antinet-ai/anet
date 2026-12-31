use super::*;
use crate::call::ProgramDeaths;
use std::fs;
use std::path::Path;
use std::time::SystemTime;
use tempfile::TempDir;

/// A name with every kind of character that means something in an address
/// and that the system allows.
const DATABASE_NAME: &str = if cfg!(windows) {
    "shop 100%#&.db"
} else {
    "shop 100%?#&.db"
};

fn limits(max_result_bytes: usize) -> CallLimits {
    CallLimits {
        max_result_bytes,
        stop: StopSignal::after(Duration::from_secs(30)),
        deaths: ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    }
}

/// A folder with one database in it, made by `statements`.
struct Sample {
    place: TempDir,
    database: Database,
    writer: Connection,
}

impl Sample {
    fn new(statements: &str) -> Self {
        let place = tempfile::tempdir().unwrap();
        // The database library refuses a path with a link in it, as the system's temporary
        // folder has on macOS.
        let path = place.path().canonicalize().unwrap().join(DATABASE_NAME);
        let writer = Connection::open(&path).unwrap();
        writer.execute_batch(statements).unwrap();
        Self {
            place,
            database: Database::new(path),
            writer,
        }
    }

    fn shop() -> Self {
        Self::new(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, total REAL, note TEXT);
             INSERT INTO orders (customer, total, note) VALUES
                 ('Ada', 12.5, NULL), ('Bo', 30, 'two\nlines'), ('Ada', 7.5, 'gift');
             CREATE VIEW totals AS SELECT customer, sum(total) AS spent FROM orders GROUP BY 1;",
        )
    }

    fn query(&self, sql: &str) -> Result<CallResult, CallError> {
        self.query_within(sql, 4096)
    }

    fn query_within(&self, sql: &str, max_result_bytes: usize) -> Result<CallResult, CallError> {
        self.database.call(
            QUERY_TOOL,
            &json!({ "sql": sql }),
            &limits(max_result_bytes),
        )
    }

    fn tables(&self) -> String {
        self.database
            .call(TABLES_TOOL, &json!({}), &limits(4096))
            .unwrap()
            .text
    }

    /// Every file of the folder with its bytes and the time it was written.
    fn files(&self) -> Vec<(String, Vec<u8>, SystemTime)> {
        let mut files: Vec<_> = fs::read_dir(self.place.path())
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                (
                    entry.file_name().into_string().unwrap(),
                    fs::read(entry.path()).unwrap(),
                    entry.metadata().unwrap().modified().unwrap(),
                )
            })
            .collect();
        files.sort();
        files
    }

    fn path(&self) -> &Path {
        &self.database.path
    }
}

#[test]
fn tables_are_listed_with_their_columns() {
    assert_eq!(
        Sample::shop().tables(),
        "orders (id INTEGER, customer TEXT, total REAL, note TEXT)\ntotals (customer TEXT, spent)"
    );
    assert_eq!(
        Sample::new("CREATE TABLE gone (x); DROP TABLE gone").tables(),
        "The database has no tables."
    );
}

#[test]
fn a_query_returns_its_rows_and_is_its_own_source() {
    let shop = Sample::shop();
    let sql = "SELECT customer, total, note FROM orders ORDER BY id;";
    let result = shop.query(sql).unwrap();
    assert_eq!(
        result.text,
        "customer | total | note\nAda | 12.5 | NULL\nBo | 30 | two\\nlines\nAda | 7.5 | gift"
    );
    assert_eq!(
        result.sources,
        [Source::Query {
            statement: sql.to_string(),
            row_count: 3
        }]
    );
    assert!(!result.was_cut);
    let none = shop
        .query("SELECT id FROM orders WHERE total > 99")
        .unwrap();
    assert_eq!(none.text, "id\n[No rows.]");
}

#[test]
fn ordinary_questions_are_allowed() {
    let shop = Sample::shop();
    for (sql, expected) in [
        ("SELECT spent FROM totals WHERE customer = 'Ada'", "20"),
        ("SELECT count(*) FROM orders", "3"),
        (
            "WITH big AS (SELECT * FROM orders WHERE total > 10) SELECT count(*) FROM big",
            "2",
        ),
        (
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 5) \
             SELECT max(x) FROM n",
            "5",
        ),
        ("SELECT strftime('%Y', '2026-12-22')", "2026"),
        ("SELECT value FROM json_each('[4]')", "4"),
        ("SELECT count(*) FROM sqlite_schema", "2"),
        (
            "SELECT rank() OVER (ORDER BY total DESC) FROM orders WHERE id = 1",
            "1",
        ),
        ("VALUES ('x''y')", "x'y"),
    ] {
        let result = shop
            .query(sql)
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
        assert_eq!(result.text.lines().nth(1), Some(expected), "{sql}");
    }
}

#[test]
fn nothing_but_one_reading_statement_runs() {
    let shop = Sample::shop();
    let outside = shop.place.path().join("other.db");
    Connection::open(&outside)
        .unwrap()
        .execute_batch("CREATE TABLE secret (x)")
        .unwrap();
    let before = shop.files();
    let attach = format!("ATTACH '{}' AS other", outside.display());
    let copy = format!(
        "VACUUM INTO '{}'",
        shop.place.path().join("copy.db").display()
    );
    for sql in [
        attach.as_str(),
        copy.as_str(),
        "INSERT INTO orders (total) VALUES (1)",
        "UPDATE orders SET total = 0",
        "DELETE FROM orders",
        "DROP TABLE orders",
        "CREATE TABLE more (x)",
        "CREATE TEMP TABLE more (x)",
        "CREATE VIRTUAL TABLE more USING fts5(x)",
        "PRAGMA journal_mode = DELETE",
        "PRAGMA table_info(orders)",
        "PRAGMA query_only = OFF",
        "SELECT * FROM pragma_database_list",
        "SELECT count(*) FROM pragma_table_info('orders')",
        "SELECT * FROM dbstat",
        "SELECT load_extension('/tmp/x')",
        "SELECT LOAD_EXTENSION('/tmp/x')",
        "SELECT randomblob(10)",
        "SELECT fts3_tokenizer('simple')",
        "SELECT 1; SELECT 2",
        "SELECT 1; DROP TABLE orders",
        "BEGIN",
        "SAVEPOINT a",
        "ANALYZE",
        "REINDEX",
        "",
        "-- nothing",
        "SELECT ?1",
        "SELECT \"no such column\" FROM orders",
        "SELECT x FROM missing",
    ] {
        assert!(shop.query(sql).is_err(), "{sql}");
    }
    assert_eq!(shop.files(), before);
}

#[test]
fn a_view_cannot_do_what_a_statement_cannot() {
    let shop = Sample::new(
        "CREATE VIEW sizes AS SELECT * FROM dbstat;
         CREATE VIEW code AS SELECT load_extension('/tmp/x') AS y;",
    );
    for sql in ["SELECT * FROM sizes", "SELECT * FROM code"] {
        assert!(shop.query(sql).is_err(), "{sql}");
    }
}

/// The database library panics on such a name inside its callback, catches that and refuses.
#[test]
fn a_column_name_that_is_not_text_is_refused_and_ends_nothing() {
    let sample = Sample::new("CREATE TABLE stock (item TEXT, zzzz TEXT);");
    let path = sample.place.path().join(DATABASE_NAME);
    let mut file = fs::read(&path).unwrap();
    let name = file
        .windows(4)
        .position(|bytes| bytes == b"zzzz")
        .expect("the column is named in the file");
    file[name..name + 4].fill(0xff);
    let copy = tempfile::tempdir().unwrap();
    let database = Database::new(copy.path().canonicalize().unwrap().join("old.db"));
    fs::write(copy.path().join("old.db"), file).unwrap();

    let ask = |sql: &str| database.call(QUERY_TOOL, &json!({ "sql": sql }), &limits(4096));
    assert!(ask("SELECT * FROM stock").is_err());
    assert_eq!(
        ask("SELECT item FROM stock").unwrap().text,
        "item\n[No rows.]"
    );
}

#[test]
fn a_virtual_table_is_neither_listed_nor_read() {
    let shop = Sample::new(
        "CREATE VIRTUAL TABLE pages USING fts5(body);
         INSERT INTO pages VALUES ('text');",
    );
    assert_eq!(shop.tables(), "The database has no tables.");
    assert!(shop.query("SELECT body FROM pages").is_err());
}

const COUNTED_DATABASE: &str = "ANET_TEST_COUNTED_DATABASE";
const EXPECTED_ORDERS: &str = "ANET_TEST_EXPECTED_ORDERS";

/// Reads as the engine does, in a process of its own. In the writer's
/// process the library would share the writer's open index and write to it.
fn count_orders_in_another_process(sample: &Sample, expected: usize) {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "--ignored",
            "database::tests::orders_are_counted",
        ])
        .env(COUNTED_DATABASE, sample.path())
        .env(EXPECTED_ORDERS, expected.to_string())
        .output()
        .unwrap();
    let printed = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{printed}");
    assert!(printed.contains("1 passed"), "{printed}");
}

#[test]
#[ignore = "run by count_orders_in_another_process"]
fn orders_are_counted() {
    let database = Database::new(PathBuf::from(std::env::var_os(COUNTED_DATABASE).unwrap()));
    let sql = json!({ "sql": "SELECT count(*) FROM orders" });
    let result = database.call(QUERY_TOOL, &sql, &limits(4096)).unwrap();
    let expected = std::env::var(EXPECTED_ORDERS).unwrap();
    assert_eq!(result.text.lines().nth(1), Some(expected.as_str()));
}

#[test]
fn the_folder_is_unchanged_with_and_without_a_log() {
    let shop = Sample::shop();
    let before = shop.files();
    shop.query("SELECT * FROM orders").unwrap();
    assert_eq!(shop.files(), before);

    shop.writer
        .execute_batch(
            "PRAGMA journal_mode = WAL; PRAGMA wal_autocheckpoint = 0;
             INSERT INTO orders (customer, total) VALUES ('Cy', 1);",
        )
        .unwrap();
    let before = shop.files();
    assert_eq!(before.len(), 3, "the log and its index are there");
    count_orders_in_another_process(&shop, 4);
    assert_eq!(shop.files(), before);

    let Sample {
        place,
        database,
        writer,
    } = shop;
    writer.close().unwrap();
    let closed = Sample {
        place,
        database,
        writer: Connection::open_in_memory().unwrap(),
    };
    let before = closed.files();
    assert_eq!(before.len(), 1, "closing removed the log");
    count_orders_in_another_process(&closed, 4);
    assert_eq!(closed.files(), before);
}

#[test]
fn a_log_without_its_index_is_refused_rather_than_written_beside() {
    let shop = Sample::shop();
    shop.writer
        .execute_batch(
            "PRAGMA journal_mode = WAL; PRAGMA wal_autocheckpoint = 0;
             INSERT INTO orders (customer, total) VALUES ('Cy', 1);",
        )
        .unwrap();
    let copy = tempfile::tempdir().unwrap();
    for (name, bytes, _) in shop.files() {
        if !name.ends_with("-shm") {
            fs::write(copy.path().join(name), bytes).unwrap();
        }
    }
    let name = shop.path().file_name().unwrap();
    let copied = Sample {
        database: Database::new(copy.path().canonicalize().unwrap().join(name)),
        place: copy,
        writer: Connection::open_in_memory().unwrap(),
    };
    let before = copied.files();
    assert_eq!(
        copied.query("SELECT 1"),
        Err(CallError::DatabaseUnavailable)
    );
    assert_eq!(copied.files(), before);
}

#[test]
fn an_endless_query_ends_when_the_call_does() {
    let shop = Sample::shop();
    let endless = json!({
        "sql": "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT count(*) FROM n"
    });
    let short = CallLimits {
        max_result_bytes: 4096,
        stop: StopSignal::after(Duration::from_millis(200)),
        deaths: ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    };
    assert!(matches!(
        shop.database.call(QUERY_TOOL, &endless, &short),
        Err(CallError::TimedOut)
    ));
    let left = limits(4096);
    let client = left.stop.clone();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            client.stop();
        });
        assert!(matches!(
            shop.database.call(QUERY_TOOL, &endless, &left),
            Err(CallError::Stopped)
        ));
    });
}

#[test]
fn many_rows_and_huge_values_are_cut_and_said_to_be() {
    let shop = Sample::new(
        "CREATE TABLE n (x INTEGER, body TEXT);
         WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 5000)
             INSERT INTO n SELECT x, 'v' FROM c;
         INSERT INTO n VALUES (0, printf('%.*c', 3000000, 'z'));",
    );
    let many = shop.query_within("SELECT x FROM n", 100_000).unwrap();
    assert!(many.was_cut);
    assert!(many.text.contains("[Cut after 1000 rows; there are more."));
    let narrow = shop.query_within("SELECT x FROM n", 600).unwrap();
    assert!(narrow.was_cut && narrow.text.len() <= 600);
    let huge = shop.query("SELECT body FROM n WHERE x = 0").unwrap();
    assert!(huge.was_cut && huge.text.len() < 1200);
    assert!(huge.text.ends_with("(cut, 3000000 bytes in all)"));
    assert!(
        shop.query("SELECT printf('%.*c', 2000000000, 'z')")
            .is_err(),
        "a value larger than the limit"
    );
}

#[test]
fn what_is_no_sound_database_is_refused() {
    let shop = Sample::shop();
    let path = shop.path().to_path_buf();
    let query = |bytes: &[u8]| {
        fs::write(&path, bytes).unwrap();
        shop.query("SELECT * FROM orders")
    };
    let sound = fs::read(&path).unwrap();
    assert!(matches!(query(b""), Err(CallError::NotADatabase)));
    assert!(matches!(
        query("text ".repeat(100).as_bytes()),
        Err(CallError::NotADatabase)
    ));
    let mut damaged = sound.clone();
    damaged[4096..].fill(0xff);
    assert!(query(&damaged).is_err());
    assert!(matches!(
        query(&sound[..5000]),
        Err(CallError::DatabaseUnavailable)
    ));
    // Windows removes no file that a program has open.
    let Sample {
        place: _place,
        database,
        writer,
    } = shop;
    writer.close().unwrap();
    fs::remove_file(&path).unwrap();
    assert_eq!(
        database.call(QUERY_TOOL, &json!({ "sql": "SELECT 1" }), &limits(1000)),
        Err(CallError::DatabaseUnavailable)
    );
}

#[test]
fn arguments_are_checked() {
    let shop = Sample::shop();
    for (tool, arguments) in [
        (TABLES_TOOL, json!({ "x": 1 })),
        (QUERY_TOOL, json!({})),
        (QUERY_TOOL, json!({ "sql": 1 })),
    ] {
        assert!(matches!(
            shop.database.call(tool, &arguments, &limits(1000)),
            Err(CallError::Arguments(_))
        ));
    }
    assert!(matches!(
        shop.database.call("write", &json!({}), &limits(1000)),
        Err(CallError::UnknownTool)
    ));
}
