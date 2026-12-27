use super::tables_in;
use std::time::{Duration, Instant};

const ROWS: &str = "Izmir,open,3\nAnkara,open,4\nBursa,closed,5\nVan,open,6\nMus,open,7";

fn only_table(text: &str) -> (Vec<String>, Vec<Vec<String>>) {
    let mut tables = tables_in(text);
    assert_eq!(tables.len(), 1, "{text}\n{tables:?}");
    let table = tables.remove(0);
    (table.header, table.rows)
}

fn assert_no_table(text: &str) {
    assert_eq!(tables_in(text), [], "{text}");
}

#[test]
fn each_separator_and_markdown_give_the_same_table() {
    let text = format!("City,State,Count\n{ROWS}");
    let expected = only_table(&text);
    assert_eq!(expected.0, ["City", "State", "Count"]);
    assert_eq!(expected.1.len(), 5);
    assert_eq!(expected.1[4], ["Mus", "open", "7"]);
    for separator in [";", "\t", " ; "] {
        assert_eq!(only_table(&text.replace(',', separator)), expected);
    }
    let lines: Vec<String> = text.lines().map(|line| line.replace(',', " | ")).collect();
    for (open, close) in [("| ", " |"), ("", "")] {
        let mut lines: Vec<String> = lines
            .iter()
            .map(|line| format!("{open}{line}{close}"))
            .collect();
        lines.insert(1, format!("{open}:--- | :---: | ---:{close}"));
        assert_eq!(only_table(&lines.join("\n")), expected);
    }
}

#[test]
fn sentences_and_a_fence_around_a_table_are_not_part_of_it() {
    let table = format!("City,State,Count\n{ROWS}");
    let expected = only_table(&table);
    for text in [
        format!("How many are open?\n{table}\nThank you"),
        format!("Here it is, as promised:\n\n{table}\n\nHow many, please?"),
        format!("```csv\n{table}\n```"),
        table.replace('\n', "\r\n"),
    ] {
        assert_eq!(only_table(&text), expected, "{text}");
    }
    let two_columns = "City,Count\na,1\nb,2\nc,3\nd,4\ne,5\n\nHow many are there, and where?";
    assert_eq!(only_table(two_columns).1.len(), 5);
    let words = "City,State\na,open\nb,open\nc,open\nd,open\ne,shut\n\nWhich are open, please?";
    assert_eq!(only_table(words).1.len(), 5);
}

#[test]
fn quoted_cells_hold_separators_line_breaks_and_quotes() {
    let (_, rows) = only_table(
        "Name;Note\na;\"one; two\"\nb;\"two\nlines\"\nc;\"a \"\"b\"\"\"\nd;5\" pipe\ne;",
    );
    assert_eq!(
        rows,
        [
            ["a", "one; two"],
            ["b", "two\nlines"],
            ["c", "a \"b\""],
            ["d", "5\" pipe"],
            ["e", ""]
        ]
    );
    let (_, rows) = only_table("|A|B|\n|-|-|\n|1|x \\| y|\n|2||\n|3|z|\n|4|z|\n|5|z|");
    assert_eq!(rows[0], ["1", "x | y"]);
    assert_eq!(rows[1], ["2", ""]);
}

#[test]
fn a_table_that_is_not_whole_stays_text() {
    let whole = format!("City,State,Count\n{ROWS}\nUrfa,open,8\nKars,open,9\nRize,open,2");
    assert_eq!(only_table(&whole).1.len(), 8);
    for (place, broken) in [
        (4, "Mersin,open,1,9"),
        (4, "Mersin,open"),
        (4, "and so on"),
        (1, "Mersin,open,1,9"),
        (9, "Mersin,open,1,9"),
        (0, "Here, it is"),
        // A blank line, with more rows behind it.
        (6, ""),
        (8, ""),
        (1, ""),
        // A quoted cell that goes on past a blank line.
        (4, "\"Mer\n\nsin\",open,1"),
        (6, "\"Mer\n\nsin\",open,1"),
    ] {
        let mut lines: Vec<&str> = whole.lines().collect();
        lines.insert(place, broken);
        assert_no_table(&lines.join("\n"));
    }
}

#[test]
fn rows_of_empty_cells_neither_end_a_table_nor_count() {
    let text = "City\tState\na\topen\nb\topen\n\t\nc\topen\nd\topen\ne\topen\n\t\n\t";
    let rows = only_table(text).1;
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[2], ["c", "open"]);
    let rows = only_table("City;Count\na;1\nb;2\nc;3\nd;4\ne;5\nTotal;15\n;\n;").1;
    assert_eq!(rows.last().unwrap(), &["Total", "15"]);
}

const FIVE_ROWS: &str = "City;Count\na;1\nb;2\nc;3\nd;4\ne;5";

#[test]
fn a_table_that_goes_on_behind_a_blank_line_stays_text() {
    for behind in [
        "f;6\ng;7\nWhat is the total?",
        "What is the total?\nf;6",
        "f;\ng;7",
        "f;unknown",
        "The other cities:\n\nf;6\ng;7",
        "f;6;9\ng;7",
        "City;Count\nf;6\ng;7",
        "Total;15",
    ] {
        assert_no_table(&format!("{FIVE_ROWS}\n\n{behind}"));
    }
    for before in ["a;1", "Here it is:\na;1\n\nThe others:"] {
        assert_no_table(&format!("{before}\n\n{FIVE_ROWS}"));
    }
    assert_no_table("City;Count;Kind\na;;x\nb;2;x\nc;3;x\nd;4;x\ne;5;x\n\nf;6;x\ng;7;x");
    let words = "City;State\na;open\nb;shut\nc;open\nd;shut\ne;open";
    let more = "f;open\ng;open\nh;open\ni;open\nj;open\nk;shut";
    assert_no_table(&format!("{words}\n\n{more}"));
    let markdown = "|City|Count|\n|-|-|\n|a|1|\n|b|2|\n|c|3|\n|d|4|\n|e|5|";
    assert_no_table(&format!("{markdown}\n\n|f|6|\n|g|7|"));
}

#[test]
fn what_stands_apart_from_a_table_and_is_none_of_its_rows_leaves_it_whole() {
    let markdown = "|City|Count|\n|-|-|\n|a|1|\n|b|2|\n|c|3|\n|d|4|\n|e|5|";
    let small = "|State|Number|\n|-|-|\n|open|3|";
    for text in [
        format!("{FIVE_ROWS}\n\nCount them; what is the sum?"),
        format!("{FIVE_ROWS}\n\nState;Count\nopen;3\nshut;2"),
        format!("{FIVE_ROWS}\n\na;b;c\n1;2;3"),
        format!("{FIVE_ROWS}\n\n1,5 is the least I expect."),
        format!("{markdown}\n\n{small}"),
        format!("{small}\n\n{markdown}"),
    ] {
        assert_eq!(only_table(&text).1.len(), 5, "{text}");
    }
}

#[test]
fn bold_cells_in_markdown_are_read_without_their_marks() {
    let text = "|**City**|Count|\n|-|-|\n|a|1|\n|b|2|\n|c|3|\n|d|4|\n|a **b** c|5|\n\
                |**Total**|**15**|";
    let (header, rows) = only_table(text);
    assert_eq!(header, ["City", "Count"]);
    assert_eq!(rows[4], ["a **b** c", "5"]);
    assert_eq!(rows[5], ["Total", "15"]);
}

#[test]
fn a_header_names_every_column_once() {
    for header in [
        "City,,Count",
        "City,City,Count",
        "City,2024,Count",
        "4,x,1.5",
    ] {
        assert_no_table(&format!("{header}\n{ROWS}"));
    }
    assert_no_table("City,State,Count\nIzmir,open,3\nAnkara,open,4\nBursa,open,5\nVan,open,6");
}

#[test]
fn prose_code_and_logs_are_no_tables() {
    for text in [
        "We met on Monday, as planned.\nThe pump, the valve and the pipe were checked.\n\
         Nothing was found, and nobody was hurt.\nWe left at noon, in good order.\n\
         The next visit is in May, June or July.\nPlease confirm, or call me.",
        "fn main() {\n    let a = f(1, 2);\n    let b = g(a, 3, 4);\n    h(a, b);\n    i(b);\n\
         \x20   j(a, b, 5);\n    k();\n}",
        "12:00:01 start, pid 4\n12:00:02 read a, b, c\n12:00:03 read d\n12:00:04 wrote, ok\n\
         12:00:05 wrote\n12:00:06 stop, pid 4, code 0",
        "a | b\nc | d\ne | f\ng | h\ni | j\nk | l",
        "| only |\n|---|\n| 1 |\n| 2 |\n| 3 |\n| 4 |\n| 5 |",
    ] {
        assert_no_table(text);
    }
}

#[test]
fn an_open_quotation_hides_no_table_behind_it() {
    let text = format!("\"First, we said, it is late.\n\nCity,State,Count\n{ROWS}");
    assert_eq!(only_table(&text).1.len(), 5);
}

#[test]
fn several_tables_are_found_in_their_order() {
    let text = format!("City,State,Count\n{ROWS}\n\nTown;Size\na;1\nb;2\nc;3\nd;4\ne;5");
    let tables = tables_in(&text);
    assert_eq!(tables.len(), 2);
    assert_eq!(tables[1].header, ["Town", "Size"]);
}

/// Four times the text may take about four times as long; anything that looks
/// back over what it has read takes sixteen times.
#[test]
fn time_grows_with_the_length_of_the_text() {
    let samples: [&dyn Fn(usize) -> String; 8] = [
        &|size| "a,b\n".repeat(size),
        &|size| "\",\n".repeat(size),
        &|size| "x\n\n".repeat(size),
        &|size| "|".repeat(size * 4),
        &|size| "\\|-|\n".repeat(size),
        &|size| format!("{FIVE_ROWS}\n\n{}", "x; y\n\n".repeat(size)),
        &|size| format!("h;i\n{}\n{}", "x;y\n".repeat(size), "x; y\n".repeat(size)),
        &|size| format!("h,{}\n{}", "i".repeat(size), "1,2\n".repeat(size)),
    ];
    let fastest = |text: &str| {
        (0..5)
            .map(|_| {
                let start = Instant::now();
                std::hint::black_box(tables_in(text));
                start.elapsed()
            })
            .min()
            .unwrap()
    };
    for sample in samples {
        let short = fastest(&sample(10_000)).max(Duration::from_millis(1));
        let long = fastest(&sample(40_000));
        assert!(long < short * 9, "{:?}: {short:?}, {long:?}", sample(3));
    }
}
