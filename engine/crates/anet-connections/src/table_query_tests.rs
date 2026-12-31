use super::*;
use crate::call::ProgramDeaths;
use serde_json::json;
use std::time::Duration;

fn column(name: &str, holds: Holds, values: &[&str]) -> ColumnToRead {
    ColumnToRead {
        name: name.to_string(),
        holds,
        values: values
            .iter()
            .map(|value| (!value.is_empty()).then(|| value.to_string()))
            .collect(),
    }
}

fn stock() -> TableToRead {
    TableToRead {
        name: "table_1".to_string(),
        row_count: 4,
        columns: vec![
            column("part", Holds::Text, &["bolt", "nut", "washer", "screw"]),
            column(
                "quantity",
                Holds::WholeNumbers,
                &["10", "20", "", "9007199254740993"],
            ),
            column("price", Holds::DecimalNumbers, &["0.1", "0.2", "0.3", "1"]),
            column(
                "weight",
                Holds::Unsettled {
                    example: "1,234".to_string(),
                },
                &["1,234", "2", "3", "4"],
            ),
        ],
    }
}

fn numbers(count: usize) -> TableToRead {
    let values: Vec<String> = (1..=count).map(|number| number.to_string()).collect();
    let values: Vec<&str> = values.iter().map(String::as_str).collect();
    TableToRead {
        name: "table_1".to_string(),
        row_count: count,
        columns: vec![column("n", Holds::WholeNumbers, &values)],
    }
}

fn ask_within(
    table: TableToRead,
    sql: &str,
    max_result_bytes: usize,
    time_limit: Duration,
) -> Result<CallResult, CallError> {
    let limits = CallLimits {
        max_result_bytes,
        stop: StopSignal::after(time_limit),
        deaths: ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    };
    call(&[table], &json!({ "sql": sql }), &limits)
}

fn ask(sql: &str) -> Result<CallResult, CallError> {
    ask_within(stock(), sql, 4096, Duration::from_secs(30))
}

#[test]
fn rows_come_with_their_number_and_sums() {
    let result = ask("SELECT part, quantity, price FROM table_1 WHERE price < 1").unwrap();
    assert_eq!(
        result.text,
        "part | quantity | price\nbolt | 10 | 0.1\nnut | 20 | 0.2\nwasher | NULL | 0.3\n\
         3 rows\nAdded up over these rows: quantity = 30, price = 0.6"
    );
    assert!(!result.was_cut);
    assert_eq!(
        result.sources,
        [Source::Query {
            statement: "SELECT part, quantity, price FROM table_1 WHERE price < 1".to_string(),
            row_count: 3
        }]
    );
    let one = ask("SELECT sum(price) FROM table_1 WHERE price < 1").unwrap();
    assert_eq!(one.text, "sum(price)\n0.6\n1 row");
    let none = ask("SELECT part FROM table_1 WHERE price > 5").unwrap();
    assert_eq!(none.text, "part\n0 rows");
    let words = ask("SELECT part FROM table_1").unwrap();
    assert!(words.text.ends_with("\n4 rows"), "{}", words.text);
}

#[test]
fn whole_numbers_and_their_sums_are_exact() {
    let result = ask("SELECT quantity FROM table_1").unwrap();
    assert!(result.text.contains("9007199254740993\n4 rows"));
    assert!(result.text.ends_with("quantity = 9007199254741023"));
}

#[test]
fn no_sum_stands_under_rows_that_are_not_all_there() {
    for (count, max_bytes) in [(5000, 100_000), (900, 600)] {
        let result = ask_within(
            numbers(count),
            "SELECT n FROM table_1",
            max_bytes,
            Duration::from_secs(30),
        )
        .unwrap();
        assert!(result.was_cut && result.text.len() <= max_bytes);
        assert!(
            result.text.contains(&format!(" of {count} are listed.")),
            "{}",
            result.text
        );
        assert!(!result.text.contains("Added up"));
    }
}

#[test]
fn a_sum_that_does_not_fit_is_left_out_whole() {
    let names: Vec<String> = (0..40)
        .map(|place| format!("a_long_name_{place}"))
        .collect();
    let table = || TableToRead {
        name: "table_1".to_string(),
        row_count: 2,
        columns: names
            .iter()
            .map(|name| column(name, Holds::WholeNumbers, &["123456789", "987654321"]))
            .collect(),
    };
    let ask = |bytes| {
        let time = Duration::from_secs(30);
        ask_within(table(), "SELECT * FROM table_1", bytes, time).unwrap()
    };
    let whole = ask(100_000).text;
    let mut seen_shortened = false;
    for bytes in 1500..whole.len() {
        let result = ask(bytes);
        assert!(result.text.len() <= bytes);
        let Some((_, sums)) = result.text.split_once("Added up over these rows: ") else {
            continue;
        };
        let sums = sums
            .strip_suffix(MORE_SUMS)
            .inspect(|_| seen_shortened = true)
            .unwrap_or(sums);
        for sum in sums.split(", ") {
            assert!(sum.ends_with(" = 1111111110"), "{bytes}: {sum}");
        }
    }
    assert!(seen_shortened);
}

#[test]
fn text_is_not_added_up() {
    let error = ask("SELECT sum(part) FROM table_1").unwrap_err();
    assert!(
        error.to_string().contains("'bolt', which is text"),
        "{error}"
    );
}

#[test]
fn a_share_is_worked_out_and_an_unreadable_day_is_refused() {
    let share = ask(
        "SELECT count(*) * 100 / (SELECT count(*) FROM table_1), count(*) \
                     FROM table_1 WHERE price < 0.3",
    )
    .unwrap();
    assert!(share.text.contains("50 | 2"), "{}", share.text);
    let error = ask("SELECT part FROM table_1 WHERE date('part') < '2026-04-01'").unwrap_err();
    assert!(
        error.to_string().contains("date() could not read 'part'"),
        "{error}"
    );
}

#[test]
fn rows_without_an_end_are_at_least_so_many() {
    let endless = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT x FROM n";
    let result = ask_within(stock(), endless, 4096, Duration::from_secs(1)).unwrap();
    assert!(result.text.contains(" of at least "), "{}", result.text);
    let silent = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) \
                  SELECT count(*) FROM n";
    assert!(matches!(
        ask_within(stock(), silent, 4096, Duration::from_millis(200)),
        Err(CallError::TimedOut)
    ));
}

#[test]
fn a_shortened_value_is_marked_and_the_count_stands() {
    let mut table = stock();
    let long = "z".repeat(5000);
    table.columns[0].values[0] = Some(long);
    let result = ask_within(
        table,
        "SELECT part FROM table_1",
        8192,
        Duration::from_secs(30),
    )
    .unwrap();
    assert!(result.was_cut);
    assert!(result.text.contains("(cut, 5000 bytes in all)"));
    assert!(result.text.ends_with("4 rows"));
}

#[test]
fn an_unsettled_column_is_refused_however_it_is_read() {
    for sql in [
        "SELECT weight FROM table_1",
        "SELECT * FROM table_1",
        "SELECT sum(w) FROM (SELECT weight AS w FROM table_1)",
        "SELECT part FROM table_1 ORDER BY weight",
    ] {
        let error = ask(sql).unwrap_err().to_string();
        assert!(
            error.contains("table_1.weight") && error.contains("'1,234'"),
            "{sql}: {error}"
        );
    }
    assert!(ask("SELECT count(*) FROM table_1").is_ok());
    let join = "SELECT count(*) FROM table_1 AS a JOIN table_1 AS b USING (weight)";
    assert!(ask(join).is_err());
}

#[test]
fn nothing_but_one_reading_statement_runs() {
    let place = tempfile::tempdir().unwrap();
    let copy = format!("VACUUM INTO '{}'", place.path().join("copy.db").display());
    let attach = format!("ATTACH '{}' AS x", place.path().join("other.db").display());
    for sql in [
        copy.as_str(),
        attach.as_str(),
        "INSERT INTO table_1 (part) VALUES ('x')",
        "UPDATE table_1 SET part = 'x'",
        "DELETE FROM table_1",
        "DROP TABLE table_1",
        "CREATE TABLE more (x)",
        "CREATE TEMP TABLE more (x)",
        "CREATE VIRTUAL TABLE more USING fts5(x)",
        "PRAGMA table_info(table_1)",
        "PRAGMA query_only = OFF",
        "SELECT * FROM pragma_database_list",
        "SELECT * FROM dbstat",
        "SELECT load_extension('/tmp/x')",
        "SELECT readfile('/etc/hosts')",
        "SELECT randomblob(10)",
        "SELECT 1; SELECT 2",
        "BEGIN",
        "",
        "-- nothing",
        "SELECT ?1",
        "SELECT \"no such column\" FROM table_1",
        "SELECT x FROM missing",
        "SELECT printf('%.*c', 2000000000, 'z')",
    ] {
        assert!(ask(sql).is_err(), "{sql}");
    }
    assert_eq!(std::fs::read_dir(place.path()).unwrap().count(), 0);
}
