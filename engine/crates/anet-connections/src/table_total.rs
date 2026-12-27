//! A last row that adds up the rows above it (specs/0186, TQA-5). It is left out, because it
//! would be counted a second time in every sum.

use crate::table_values::{Reading, is_empty};

/// Words that head a row of totals, in the languages of the documentation
/// and those spoken around it.
const WORDS_FOR_A_TOTAL: [&str; 20] = [
    "total",
    "totals",
    "grand total",
    "sum",
    "toplam",
    "genel toplam",
    "ara toplam",
    "summe",
    "gesamt",
    "gesamtsumme",
    "somme",
    "total général",
    "suma",
    "total general",
    "totale",
    "totaal",
    "soma",
    "razem",
    "celkem",
    "итого",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LastRow {
    Total,
    /// It carries a word for a total and does not hold the sums.
    HeadedLikeATotal,
    LikeTheOthers,
}

pub(crate) fn last_row_of(rows: &[Vec<String>]) -> LastRow {
    if last_row_is_a_total(rows) {
        return LastRow::Total;
    }
    let is_headed = rows
        .last()
        .is_some_and(|row| row.iter().any(|cell| heads_a_total(cell)));
    if is_headed {
        LastRow::HeadedLikeATotal
    } else {
        LastRow::LikeTheOthers
    }
}

/// Whether the last of `rows` is such a row. It has to be one in two ways:
/// its numbers are the sums, and it is marked as a total or left empty where
/// every other row is filled. A real row can meet the first by chance.
fn last_row_is_a_total(rows: &[Vec<String>]) -> bool {
    let Some((last, above)) = rows.split_last() else {
        return false;
    };
    let mut has_sums = false;
    let mut is_empty_where_others_are_not = false;
    for (place, cell) in last.iter().enumerate() {
        let cells: Vec<&str> = above.iter().map(|row| row[place].as_str()).collect();
        if is_empty(cell) {
            is_empty_where_others_are_not |= cells.iter().all(|cell| !is_empty(cell));
            continue;
        }
        // Where nothing above settles which mark stands for the decimals, the
        // sum may be one in either way.
        let readable: Vec<(String, Vec<f64>)> = Reading::as_numbers(&cells)
            .into_iter()
            .filter_map(|reading| {
                let values = cells
                    .iter()
                    .filter_map(|cell| reading.value(cell)?.parse().ok())
                    .collect();
                Some((reading.value(cell)?, values))
            })
            .collect();
        if readable.is_empty() {
            // The word for the total can stand in a column of numbers.
            continue;
        }
        let Some((_, values)) = readable
            .iter()
            .find(|(total, values)| is_the_sum(total, values))
        else {
            return false;
        };
        has_sums |= values.iter().filter(|value| **value != 0.0).count() >= 2;
    }
    has_sums && (is_empty_where_others_are_not || last.iter().any(|cell| heads_a_total(cell)))
}

/// To half a unit of the last decimal place that `total` shows.
fn is_the_sum(total: &str, values: &[f64]) -> bool {
    let decimals = total
        .split_once('.')
        .map_or(0, |(_, decimals)| decimals.len());
    let Ok(shown) = total.parse::<f64>() else {
        return false;
    };
    let sum: f64 = values.iter().sum();
    let half_a_unit = 0.5 * 10f64.powi(-i32::try_from(decimals).unwrap_or(i32::MAX));
    // The last bits of a sum of decimals are not exact.
    (sum - shown).abs() <= half_a_unit + sum.abs() * 1e-12
}

fn heads_a_total(cell: &str) -> bool {
    let word = cell
        .trim_matches(|character: char| !character.is_alphanumeric())
        .to_lowercase();
    WORDS_FOR_A_TOTAL.contains(&word.as_str())
}

#[cfg(test)]
mod tests {
    use super::last_row_is_a_total;

    fn is_total(rows: &str) -> bool {
        let rows: Vec<Vec<String>> = rows
            .lines()
            .map(|line| line.split(';').map(str::to_string).collect())
            .collect();
        last_row_is_a_total(&rows)
    }

    #[test]
    fn a_marked_or_half_empty_row_of_sums_is_a_total() {
        assert!(is_total(
            "Izmir;open;3\nAnkara;open;4\nBursa;closed;5\nTotal;;12"
        ));
        assert!(is_total("Izmir;3\nAnkara;4\nBursa;5\n**Toplam:**;12"));
        assert!(is_total("Izmir;open;3\nAnkara;open;4\nBursa;open;5\n;;12"));
        assert!(is_total(
            "a;1.25;€3.10\nb;2.25;€4.20\nc;3.10;€5.00\nSum;6.6;€12.30"
        ));
        assert!(is_total("1;3\n2;4\n3;5\nTotal;12"));
    }

    #[test]
    fn a_total_is_found_where_it_alone_settles_the_marks() {
        assert!(is_total("a;345,000\nb;412,500\nc;686,250\nTotal;1,443,750"));
        assert!(is_total("a;1.200\nb;2.350\nc;3.450\nSumme;7.000,00"));
        assert!(!is_total(
            "a;345,000\nb;412,500\nc;686,250\nTotal;1,443,751"
        ));
    }

    #[test]
    fn a_real_row_that_happens_to_be_the_sum_stays() {
        assert!(!is_total("Mon;0\nTue;1\nWed;0\nThu;2\nFri;3"));
        assert!(!is_total("Izmir;0\nAnkara;0\nBursa;0\nTotal;0"));
        assert!(!is_total("Izmir;5\nAnkara;0\nBursa;0\nTotal;5"));
    }

    #[test]
    fn a_marked_row_whose_figures_are_no_sums_stays() {
        assert!(!is_total(
            "Izmir;3;10\nAnkara;4;20\nBursa;5;30\nTotal;12;20"
        ));
        assert!(!is_total("Izmir;3\nAnkara;4\nBursa;5\nTotal;4"));
    }
}
