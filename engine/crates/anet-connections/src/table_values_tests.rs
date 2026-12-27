use super::{ColumnKind, ReadColumn, reads_as_value};

fn read(cells: &[&str]) -> (ColumnKind, Vec<Option<String>>) {
    let column = ReadColumn::of(cells);
    (column.kind, column.values)
}

#[track_caller]
fn assert_reads(cells: &[&str], kind: ColumnKind, values: &[&str]) {
    let values: Vec<Option<String>> = values
        .iter()
        .map(|value| (!value.is_empty()).then(|| value.to_string()))
        .collect();
    assert_eq!(read(cells), (kind, values), "{cells:?}");
}

#[test]
fn numbers_are_read_in_the_style_another_value_settles() {
    use ColumnKind::{Decimal, Whole};
    assert_reads(
        &["3", "-4", "+5", "−6", "0"],
        Whole,
        &["3", "-4", "5", "-6", "0"],
    );
    assert_reads(&["1,234", "12.50"], Decimal, &["1234", "12.50"]);
    assert_reads(&["1.234", "12,50"], Decimal, &["1234", "12.50"]);
    assert_reads(&["1.234.567", "1.234"], Whole, &["1234567", "1234"]);
    assert_reads(&["1 234", "56"], Whole, &["1234", "56"]);
    assert_reads(&["1\u{202f}234,5", "2"], Decimal, &["1234.5", "2"]);
    assert_reads(&["0.125", "0.250"], Decimal, &["0.125", "0.250"]);
}

#[test]
fn a_number_that_can_be_read_in_two_ways_is_not_read() {
    for cells in [
        vec!["1,234", "5,678"],
        vec!["1.234", "2.345"],
        vec!["1,234", "7"],
        vec!["12,50", "12.50"],
        vec!["3", "4", "about 5"],
        vec!["3", "4 kg", "5"],
        vec!["03/04/2026", "05/06/2026"],
        vec!["13/04/2026", "04/13/2026"],
        vec!["01.02.26", "03.02.26"],
        // Accounts write what is less than nothing in brackets.
        vec!["(1,200.50)", "1,300.50"],
        vec!["($1,200.50)", "$1,300.50"],
        vec!["1,200kilograms", "1,300", "1,400"],
    ] {
        assert_eq!(read(&cells).0, ColumnKind::Unsettled, "{cells:?}");
    }
}

#[test]
fn dates_are_stored_year_first() {
    use ColumnKind::Date;
    assert_reads(
        &["2026-1-5", "2026/01/06"],
        Date,
        &["2026-01-05", "2026-01-06"],
    );
    assert_reads(
        &["03.04.2026", "05.06.2026"],
        Date,
        &["2026-04-03", "2026-06-05"],
    );
    assert_reads(
        &["03/04/2026", "13/04/2026"],
        Date,
        &["2026-04-03", "2026-04-13"],
    );
    assert_reads(
        &["03/04/2026", "03/14/2026"],
        Date,
        &["2026-03-04", "2026-03-14"],
    );
    assert_reads(
        &["2026-01-05 07:30", "2026-01-06T08:00:15"],
        ColumnKind::DateAndTime,
        &["2026-01-05 07:30", "2026-01-06 08:00:15"],
    );
    assert_reads(
        &["05/05/2026", "06/06/2026"],
        Date,
        &["2026-05-05", "2026-06-06"],
    );
    assert_reads(&["2024-02-29"], Date, &["2024-02-29"]);
    assert_eq!(read(&["2026-02-29"]).0, ColumnKind::Text);
}

#[test]
fn a_shared_sign_is_left_out_and_one_that_differs_is_not() {
    for (cells, unit) in [
        (["€3", "€4"], "€"),
        (["3 €", "4 €"], "€"),
        (["5%", "6%"], "%"),
        (["5 kg", "6 kg"], "kg"),
        (["5kWh", "6kWh"], "kWh"),
        (["TL 5", "TL 6"], "TL"),
        (["5 pieces", "6 pieces"], "pieces"),
        (["5 kilograms", "6 kilograms"], "kilograms"),
        (["5 pcs.", "6 pcs."], "pcs."),
        (["5lb", "6lb"], "lb"),
        (["5 m²", "6 m²"], "m²"),
        (["5 m3", "6 m3"], "m3"),
        (["5m3", "6m3"], "m3"),
        (["₹5", "₹6"], "₹"),
        (["-$5", "$-6"], "$"),
        (["-€ 5", "€ +6"], "€"),
    ] {
        let column = ReadColumn::of(&cells);
        assert_eq!(column.kind, ColumnKind::Whole, "{cells:?}");
        assert_eq!(column.unit.as_deref(), Some(unit));
    }
    assert_reads(
        &["-$1,200.00", "$-5", "$2,500"],
        ColumnKind::Decimal,
        &["-1200.00", "-5", "2500"],
    );
    assert_eq!(read(&["€3", "$4"]).0, ColumnKind::Unsettled);
    assert_eq!(read(&["5 kg", "6 t"]).0, ColumnKind::Unsettled);
}

#[test]
fn empty_values_change_no_kind() {
    assert_reads(
        &["3", "", "-", "–", "n/a", "N/A", "4"],
        ColumnKind::Whole,
        &["3", "", "", "", "", "", "4"],
    );
    assert_reads(&["", "-"], ColumnKind::Text, &["", ""]);
}

#[test]
fn names_that_look_like_numbers_stay_names() {
    use ColumnKind::Text;
    assert_reads(&["004100", "123456"], Text, &["004100", "123456"]);
    for cells in [
        vec!["101A", "102A"],
        vec!["12345678901234567890", "12345678901234567891", "x", "y"],
        vec!["1e5", "2e5"],
        vec!["inf", "nan"],
        vec!["5", "low", "high"],
        vec!["1.2.3", "1.2.4"],
        vec!["10:30", "11:30"],
    ] {
        assert_eq!(read(&cells).0, Text, "{cells:?}");
    }
}

#[test]
fn nothing_strange_reads_as_a_value() {
    for cell in [
        "", "-", "+", ".", ",", "€", "%", "5.", ".5", "1,,2", "1 2", "--5", "٣", "½", "0x1",
    ] {
        assert!(!reads_as_value(cell), "{cell}");
    }
}
