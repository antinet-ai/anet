//! What a column of a table in the conversation holds (specs/0186, TQA-4): whole numbers,
//! decimal numbers, dates or text. A form that can be read in two ways is read only where another
//! value of the column settles it, because a wrong guess gives a wrong figure that looks computed.

use crate::table_dates::{FirstInDate, is_date_with_a_short_year, plain_date};

const DIGITS_IN_A_GROUP: usize = 3;
/// Written alone in a cell, these say that there is no value.
const WORDS_FOR_NOTHING: [&str; 3] = ["-", "–", "n/a"];
const CURRENCY_SIGNS: [&str; 14] = [
    "€", "$", "£", "₺", "¥", "₹", "₽", "₩", "₪", "₴", "₦", "₫", "₱", "฿",
];
const CURRENCY_CODES: [&str; 27] = [
    "EUR", "USD", "GBP", "TRY", "TL", "CHF", "JPY", "CNY", "INR", "CAD", "AUD", "NZD", "SEK",
    "NOK", "DKK", "PLN", "CZK", "HUF", "RON", "BGN", "BRL", "MXN", "ZAR", "AED", "SAR", "SGD",
    "KRW",
];
/// Units that may stand right behind a number. Others need a space before
/// them, so that a code such as `101A` stays a code.
const UNITS_WITHOUT_SPACE: [&str; 55] = [
    "%", "‰", "kg", "g", "mg", "t", "lb", "lbs", "oz", "l", "ml", "m", "cm", "mm", "km", "in",
    "ft", "yd", "mi", "m²", "m³", "m2", "m3", "km²", "km2", "ft²", "ft2", "ha", "h", "min", "s",
    "ms", "kWh", "MWh", "GWh", "Wh", "W", "kW", "MW", "V", "kV", "Hz", "kHz", "MHz", "GHz", "rpm",
    "bar", "psi", "kPa", "MPa", "kB", "MB", "GB", "°C", "°F",
];
const MOST_UNIT_CHARACTERS: usize = 16;
const MOST_SHOWN_CHARACTERS: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColumnKind {
    Whole,
    Decimal,
    Date,
    DateAndTime,
    Text,
    /// It looks like numbers or dates and cannot be read for certain.
    Unsettled,
}

impl ColumnKind {
    pub(crate) fn is_date(self) -> bool {
        matches!(self, Self::Date | Self::DateAndTime)
    }
}

/// How the numbers of a column mark thousands and decimals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumberStyle {
    /// `1,234.5`
    PointForDecimals,
    /// `1.234,5`
    CommaForDecimals,
}

impl NumberStyle {
    const ALL: [Self; 2] = [Self::PointForDecimals, Self::CommaForDecimals];

    fn marks(self) -> (char, char) {
        match self {
            Self::PointForDecimals => ('.', ','),
            Self::CommaForDecimals => (',', '.'),
        }
    }
}

/// The sign or unit that stands before or behind every number of a column.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Unit {
    before: String,
    behind: String,
}

/// A column with its values as the database takes them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReadColumn {
    pub(crate) kind: ColumnKind,
    /// Left out of every value.
    pub(crate) unit: Option<String>,
    pub(crate) values: Vec<Option<String>>,
}

impl ReadColumn {
    pub(crate) fn of(cells: &[&str]) -> Self {
        Reading::of(cells).column(cells)
    }

    /// The column of a table whose last row may be a total that does not add
    /// up. What cannot be read without that row stays unsettled.
    pub(crate) fn not_settled_by_the_last(cells: &[&str]) -> Self {
        let above = &cells[..cells.len().saturating_sub(1)];
        match Reading::of(above) {
            unsettled if unsettled.kind() == ColumnKind::Unsettled => unsettled.column(cells),
            _ => Self::of(cells),
        }
    }

    pub(crate) fn empty_values(&self) -> usize {
        self.values.iter().filter(|value| value.is_none()).count()
    }
}

/// How the values of a column are read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Reading {
    Numbers {
        unit: Unit,
        style: NumberStyle,
        is_whole: bool,
    },
    Dates {
        first: FirstInDate,
        have_times: bool,
    },
    AsWritten(ColumnKind),
}

impl Reading {
    pub(crate) fn of(cells: &[&str]) -> Self {
        let filled: Vec<&str> = cells
            .iter()
            .copied()
            .filter(|cell| !is_empty(cell))
            .collect();
        if filled.is_empty() || filled.iter().any(|cell| is_code(cell)) {
            return Self::AsWritten(ColumnKind::Text);
        }
        if let Some(reading) = numbers_of(&filled).or_else(|| dates_of(&filled)) {
            return reading;
        }
        let looking_like_values = filled.iter().filter(|cell| reads_as_value(cell)).count();
        Self::AsWritten(if looking_like_values * 2 > filled.len() {
            ColumnKind::Unsettled
        } else {
            ColumnKind::Text
        })
    }

    /// The ways in which every one of `cells` is a number: none, one, or both
    /// where nothing settles which mark stands for the decimals.
    pub(crate) fn as_numbers(cells: &[&str]) -> Vec<Self> {
        let filled: Vec<&str> = cells
            .iter()
            .copied()
            .filter(|cell| !is_empty(cell))
            .collect();
        if filled.iter().any(|cell| is_code(cell)) {
            return Vec::new();
        }
        readings_as_numbers(&filled)
            .into_iter()
            .map(|(reading, _)| reading)
            .collect()
    }

    pub(crate) fn kind(&self) -> ColumnKind {
        match self {
            Self::Numbers { is_whole: true, .. } => ColumnKind::Whole,
            Self::Numbers { .. } => ColumnKind::Decimal,
            Self::Dates {
                have_times: true, ..
            } => ColumnKind::DateAndTime,
            Self::Dates { .. } => ColumnKind::Date,
            Self::AsWritten(kind) => *kind,
        }
    }

    fn column(&self, cells: &[&str]) -> ReadColumn {
        ReadColumn {
            kind: self.kind(),
            unit: match self {
                Self::Numbers { unit, .. } => {
                    let unit = format!("{}{}", unit.before, unit.behind);
                    (!unit.is_empty()).then_some(unit)
                }
                _ => None,
            },
            values: cells.iter().map(|cell| self.value(cell)).collect(),
        }
    }

    /// The value of a cell as the database takes it, or `None` where the cell
    /// is empty or cannot be read so.
    pub(crate) fn value(&self, cell: &str) -> Option<String> {
        if is_empty(cell) {
            return None;
        }
        match self {
            Self::Numbers { unit, style, .. } => plain_number(&without(cell, unit)?, *style),
            Self::Dates { first, .. } => plain_date(cell, *first),
            Self::AsWritten(_) => Some(cell.to_string()),
        }
    }
}

pub(crate) fn is_empty(cell: &str) -> bool {
    cell.is_empty()
        || WORDS_FOR_NOTHING
            .iter()
            .any(|word| cell.eq_ignore_ascii_case(word))
}

/// Whether a cell on its own can be read as a number or a date in some way,
/// or is a number as accounts write one that is less than nothing.
pub(crate) fn reads_as_value(cell: &str) -> bool {
    let in_brackets = cell
        .strip_prefix('(')
        .and_then(|cell| cell.strip_suffix(')'));
    reads_as_number(cell)
        || in_brackets.is_some_and(reads_as_number)
        || FirstInDate::ALL
            .iter()
            .any(|&style| plain_date(cell, style).is_some())
        || is_date_with_a_short_year(cell)
}

fn reads_as_number(cell: &str) -> bool {
    without(cell, &unit_of(cell)).is_some_and(|number| {
        NumberStyle::ALL
            .iter()
            .any(|&style| plain_number(&number, style).is_some())
    })
}

/// A number with a zero in front, such as an order number, is a name.
fn is_code(cell: &str) -> bool {
    cell.len() > 1 && cell.starts_with('0') && cell.bytes().all(|byte| byte.is_ascii_digit())
}

fn numbers_of(filled: &[&str]) -> Option<Reading> {
    let mut readings = readings_as_numbers(filled).into_iter();
    let (reading, values) = readings.next()?;
    match readings.next() {
        Some((_, other_values)) if values != other_values => None,
        _ => Some(reading),
    }
}

fn readings_as_numbers(filled: &[&str]) -> Vec<(Reading, Vec<String>)> {
    let Some(unit) = filled.first().map(|cell| unit_of(cell)) else {
        return Vec::new();
    };
    let Some(numbers) = filled
        .iter()
        .map(|cell| without(cell, &unit))
        .collect::<Option<Vec<_>>>()
    else {
        return Vec::new();
    };
    NumberStyle::ALL
        .into_iter()
        .filter_map(|style| {
            let values: Vec<String> = numbers
                .iter()
                .map(|number| plain_number(number, style))
                .collect::<Option<_>>()?;
            let reading = Reading::Numbers {
                unit: unit.clone(),
                style,
                is_whole: values.iter().all(|value| !value.contains('.')),
            };
            Some((reading, values))
        })
        .collect()
}

fn dates_of(filled: &[&str]) -> Option<Reading> {
    let mut found: Option<(FirstInDate, Vec<String>)> = None;
    for style in FirstInDate::ALL {
        let Some(values) = filled
            .iter()
            .map(|cell| plain_date(cell, style))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        match &found {
            Some((_, earlier)) if *earlier != values => return None,
            Some(_) => {}
            None => found = Some((style, values)),
        }
    }
    found.map(|(first, values)| Reading::Dates {
        first,
        have_times: values.iter().any(|value| value.contains(' ')),
    })
}

/// What stands before and behind the number a cell begins with.
fn unit_of(cell: &str) -> Unit {
    let mut unit = Unit::default();
    let (_, mut rest) = split_sign(cell);
    let before = CURRENCY_SIGNS
        .iter()
        .chain(&CURRENCY_CODES)
        .filter_map(|sign| Some((sign, rest.strip_prefix(sign)?.trim_start())))
        .find(|(_, number)| starts_with_digit(split_sign(number).1));
    if let Some((sign, number)) = before {
        unit.before = (*sign).to_string();
        rest = split_sign(number).1;
    }
    let behind = &rest[length_of_number(rest)..];
    let word = behind.trim_start();
    let is_known = UNITS_WITHOUT_SPACE
        .iter()
        .chain(&CURRENCY_SIGNS)
        .chain(&CURRENCY_CODES)
        .any(|known| word == *known);
    let is_a_word = behind.starts_with(char::is_whitespace)
        && word.starts_with(char::is_alphabetic)
        && word.chars().count() <= MOST_UNIT_CHARACTERS
        && !word.contains(char::is_whitespace);
    if is_known || is_a_word {
        unit.behind = word.to_string();
    }
    unit
}

/// How many bytes of `text` are digits and single marks between them.
fn length_of_number(text: &str) -> usize {
    let mut length = 0;
    let mut characters = text.char_indices().peekable();
    while let Some((place, character)) = characters.next() {
        let digit_follows = characters
            .peek()
            .is_some_and(|(_, next)| next.is_ascii_digit());
        let is_mark = matches!(character, '.' | ',') || is_mark_between_groups(character);
        if !character.is_ascii_digit() && !(is_mark && digit_follows && place > 0) {
            break;
        }
        length = place + character.len_utf8();
    }
    length
}

fn starts_with_digit(text: &str) -> bool {
    text.starts_with(|character: char| character.is_ascii_digit())
}

/// The sign as a database reads it, and the text behind it.
fn split_sign(text: &str) -> (&'static str, &str) {
    if let Some(rest) = text.strip_prefix(['-', '−']) {
        return ("-", rest);
    }
    ("", text.strip_prefix('+').unwrap_or(text))
}

/// The cell without the unit, or `None` where it does not have it. The sign
/// can stand on either side of a currency.
fn without(cell: &str, unit: &Unit) -> Option<String> {
    let (sign, rest) = split_sign(cell);
    let number = rest.strip_prefix(unit.before.as_str())?;
    let number = number.strip_suffix(unit.behind.as_str())?.trim();
    Some(format!("{sign}{number}"))
}

/// The number with a point for its decimals and nothing between its
/// thousands, or `None` where it is not one in this style.
fn plain_number(text: &str, style: NumberStyle) -> Option<String> {
    let (decimal_mark, group_mark) = style.marks();
    let (sign, digits) = split_sign(text);
    let (whole, decimals) = match digits.split_once(decimal_mark) {
        Some((whole, decimals)) => (whole, Some(decimals)),
        None => (digits, None),
    };
    let whole = without_groups(whole, group_mark)?;
    let is_digits = |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
    if !is_digits(&whole) || (whole.len() > 1 && whole.starts_with('0')) {
        return None;
    }
    // Longer numbers are names, and the database would round them.
    if whole.parse::<i64>().is_err() {
        return None;
    }
    match decimals {
        Some(decimals) if !is_digits(decimals) => None,
        Some(decimals) => Some(format!("{sign}{whole}.{decimals}")),
        None => Some(format!("{sign}{whole}")),
    }
}

/// Marks that stand between thousands and never before decimals.
fn is_mark_between_groups(character: char) -> bool {
    matches!(character, ' ' | '\u{a0}' | '\u{202f}' | '\'' | '’')
}

fn without_groups(whole: &str, group_mark: char) -> Option<String> {
    let is_mark = |character: char| character == group_mark || is_mark_between_groups(character);
    let Some(mark) = whole.chars().find(|&character| is_mark(character)) else {
        return Some(whole.to_string());
    };
    let mut groups = whole.split(mark);
    let first = groups.next()?;
    let is_grouped = (1..=DIGITS_IN_A_GROUP).contains(&first.len())
        && !first.starts_with('0')
        && groups.all(|group| group.len() == DIGITS_IN_A_GROUP);
    is_grouped.then(|| whole.replace(mark, ""))
}

/// The value on one line, cut where it is long.
pub(crate) fn one_line(value: &str) -> String {
    let mut characters = value.chars().map(|character| {
        if character.is_control() {
            ' '
        } else {
            character
        }
    });
    let mut shown: String = characters.by_ref().take(MOST_SHOWN_CHARACTERS).collect();
    if characters.next().is_some() {
        shown.push('…');
    }
    shown
}

#[cfg(test)]
#[path = "table_values_tests.rs"]
mod tests;
