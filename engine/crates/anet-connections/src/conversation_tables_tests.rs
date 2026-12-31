use super::*;
use serde_json::json;

const VISITS: &str = "Site;Date;State;Cost;Weight;Order\n\
    Izmir;03.04.2026;open;€3.10;1,234;004100\n\
    Ankara;13.04.2026;open;€4.20;2,345;004101\n\
    Izmir;14.04.2026;it's done;;3,456;004102\n\
    Van;15.04.2026;open;€1.00;1,234;004103\n\
    Rize;16.04.2026;open;€2.00;1,234;004104\n\
    Total;;;€10.30;;";

fn tables(texts: &[&str]) -> ConversationTables {
    tables_within(texts, 4096).expect("a table")
}

fn tables_within(texts: &[&str], most_bytes: usize) -> Option<ConversationTables> {
    let reader = HelperProgram {
        executable: "/no/reader".into(),
        arguments: Vec::new(),
    };
    ConversationTables::new(
        reader,
        FoundTables::in_texts(texts.iter().copied()),
        most_bytes,
    )
}

#[test]
fn the_description_says_what_the_table_holds() {
    let description = tables(&[VISITS]).tool().description;
    assert!(
        description.ends_with(
            " Text in quotes is copied from the table. Table table_1, 5 rows (the row of totals at \
             its end is left out), columns: site TEXT ('Ankara', 'Izmir', 'Rize', 'Van'); date TEXT \
             date YYYY-MM-DD (e.g. 2026-04-03); state TEXT ('it''s done', 'open'); cost REAL (e.g. \
             3.10), in '€', NULL in 1 row; weight cannot be used, because its values can be read in \
             more than one way (e.g. '1,234'); order_column TEXT ('004100', '004101', '004102', \
             '004103', '004104')."
        ),
        "{description}"
    );
    assert!(description.contains("date('2024-03-15', '-1 year')"));
    assert!(description.contains("say that the table does not hold it"));
}

#[test]
fn a_time_beside_a_date_and_the_division_of_whole_numbers_are_explained() {
    let visits = "City;Start;Count\na;2026-03-01 08:00;1\nb;2026-03-02;2\nc;2026-03-03;3\n\
                  d;2026-03-04;4\ne;2026-03-05 12:00;5";
    let description = tables(&[visits]).tool().description;
    assert!(
        description.contains(
            "start TEXT date and time YYYY-MM-DD HH:MM (e.g. 2026-03-01 08:00), its day alone is \
             date(start)"
        ),
        "{description}"
    );
    assert!(description.contains("1.0 * a / b"));
    assert!(!tables(&[VISITS]).tool().description.contains("1.0 * a / b"));
}

/// Its figures are not the sums, so it may be a row like the others. It must
/// not be what settles that `345,000` is not 345.
#[test]
fn a_last_row_headed_as_a_total_that_is_none_is_said_and_settles_nothing() {
    let sales = "City;Count;Amount\na;1;345,000\nb;2;412,500\nc;3;256,250\nd;4;120,000\n\
                 e;5;310,000\nTotal;15;1,443,751";
    let found = tables(&[sales]);
    let description = found.tool().description;
    assert!(description.contains("6 rows (its last row is headed as a total and is counted"));
    assert!(
        description.contains("amount cannot be used"),
        "{description}"
    );
    assert!(found.without_their_totals().is_empty());
    let right = sales.replace("1,443,751", "1,443,750");
    let found = tables(&[&right]);
    assert_eq!(found.without_their_totals(), ["table_1"]);
    assert!(found.tool().description.contains("amount cannot be used"));
}

#[test]
fn nothing_is_copied_where_the_model_may_refuse_it() {
    let description = tables(&[VISITS])
        .showing_text_of(|_| false)
        .tool()
        .description;
    for copied in ["Izmir", "€", "1,234", "004100", "written"] {
        assert!(!description.contains(copied), "{copied}: {description}");
    }
    assert!(description.contains("cost REAL (e.g. 3.10), NULL in 1 row"));
    let without_the_state = tables(&[VISITS]).showing_text_of(|place| place != 2);
    let description = without_the_state.tool().description;
    assert!(description.contains("'Izmir'") && !description.contains("it''s done"));
    assert_eq!(without_the_state.column_count(), 6);
}

#[test]
fn the_table_that_takes_the_most_room_goes_first() {
    let small = "City;State\na;b\nb;c\nc;d\nd;e\ne;f";
    let left = tables(&[VISITS, small]).without_the_largest().unwrap();
    assert!(left.tool().description.contains(" Table table_2, 5 rows"));
    assert!(left.without_the_largest().is_none());
}

#[test]
fn thousands_of_tables_are_left_out_in_a_few_steps() {
    let texts: Vec<String> = (0..5000)
        .map(|place| format!("a{place},b\n1,2\n1,3\n1,4\n1,5\n1,6"))
        .collect();
    let started = std::time::Instant::now();
    let mut left = tables_within(&[&texts.join("\n\n")], 4096);
    let mut counts = Vec::new();
    while let Some(tables) = left {
        counts.push(tables.column_count() / 2);
        left = tables.without_the_largest();
    }
    assert_eq!(counts[0], 5000);
    assert!(counts.len() < 80, "{} steps", counts.len());
    assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
}

#[test]
fn a_long_value_or_name_is_cut_to_one_line() {
    let long = "x".repeat(100);
    let text = format!("Name;\"数\n量\"\n{long};\"a\nb\"\nb;c\nc;d\nd;e\ne;f");
    let description = tables(&[&text]).tool().description;
    assert!(description.contains(&format!("'{}…'", "x".repeat(40))));
    assert!(description.contains("'a b'") && description.contains("'数 量'"));
    assert!(!description.contains('\n'));
}

#[test]
fn a_table_without_room_for_its_description_is_not_offered() {
    let header: Vec<String> = (0..300)
        .map(|number| format!("Column number {number}x"))
        .collect();
    let row = vec!["v"; 300].join(";");
    let wide = format!("{}\n{}", header.join(";"), [row.as_str(); 5].join("\n"));
    assert!(tables_within(&[&wide], 4096).is_none());
    assert!(tables_within(&[&wide], 64 * 1024).is_some());
    let both = tables(&[&wide, VISITS]).tool().description;
    assert!(both.contains("Table table_2, 5 rows") && !both.contains("Table table_1"));
}

#[test]
fn a_table_that_stands_there_twice_is_taken_once() {
    let twice = tables(&[VISITS, "And now?", VISITS]);
    assert_eq!(twice.tables.len(), 1);
    assert_eq!(twice.without_their_totals(), ["table_1"]);
}

#[test]
fn a_failed_statement_is_told_the_names_of_its_tables_first() {
    let header: Vec<String> = (0..100)
        .map(|number| format!("{number:02} {}", "long".repeat(10)))
        .collect();
    let row = vec!["v"; 100].join(";");
    let wide = format!("{}\n{}", header.join(";"), [row.as_str(); 5].join("\n"));
    let tables = tables_within(&[&wide, VISITS], 64 * 1024).unwrap();
    let names = tables.names_for(&json!({ "sql": "SELECT x FROM Table_2" }));
    assert!(
        names.starts_with("There is table_2 with the columns site, date,"),
        "{names}"
    );
    assert!(names.ends_with(" and more.") && names.len() <= 4096 - 1024);
}

#[test]
fn a_heading_that_its_name_does_not_tell_is_described() {
    let tables = tables(&["数量;Part\n3;a\n4;b\n5;c\n6;d\n9;e"]);
    let description = tables.tool().description;
    assert!(
        description.contains("columns: column INTEGER (e.g. 3), written '数量'; part TEXT"),
        "{description}"
    );
}

#[test]
fn a_heading_used_as_a_name_is_told_with_the_name_to_write() {
    let tables =
        tables(&["Part no.;In stock;Store\nA1;3;Yard\nA2;4;Yard\nA3;5;Hall\nA4;6;Hall\nA5;7;Hall"]);
    let told = |statement: &str| tables.headings_used_as_names(&json!({ "sql": statement }));
    assert_eq!(
        told("SELECT Store, SUM(In Stock) FROM table_1").unwrap(),
        "Write in_stock for 'In stock'. "
    );
    assert_eq!(told("SELECT Store, SUM(in_stock) FROM table_1"), None);
    assert_eq!(told("SELECT stores FROM table_1"), None);
}

#[test]
fn a_statement_that_names_no_table_is_told_which_to_write() {
    let one = tables(&[VISITS]);
    let told = |statement: &str| one.table_to_write(&json!({ "sql": statement }));
    for statement in [
        "SELECT site FROM table",
        "SELECT site FROM visits;",
        "SELECT site FROM table_10",
        "",
    ] {
        assert_eq!(
            told(statement).unwrap(),
            "The table's name is table_1: write FROM table_1. ",
            "{statement}"
        );
    }
    for statement in ["SELECT sites FROM Table_1;", "SELECT 1 FROM \"table_1\""] {
        assert_eq!(told(statement), None, "{statement}");
    }
    let two = tables(&[VISITS, "Part;Stock\na;1\nb;2\nc;3\nd;4\ne;5"]);
    assert_eq!(
        two.table_to_write(&json!({ "sql": "SELECT site FROM table" }))
            .unwrap(),
        "Write FROM with the name of one of the tables below. "
    );
    assert_eq!(
        two.table_to_write(&json!({ "sql": "SELECT part FROM table_2" })),
        None
    );
}

#[test]
fn a_reader_that_does_not_start_fails_the_call() {
    let limits = CallLimits {
        max_result_bytes: 4096,
        stop: crate::StopSignal::after(std::time::Duration::from_secs(5)),
        deaths: crate::ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    };
    assert!(matches!(
        tables(&[VISITS]).call(&json!({ "sql": "SELECT 1" }), &limits),
        Err(CallError::ReaderFailed(_))
    ));
}
