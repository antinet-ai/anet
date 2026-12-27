//! What a column of a table in the conversation holds (specs/0186, TQA-4): whole numbers,
//! decimal numbers, dates or text. A form that can be read in two ways is read only where another
//! value of the column settles it, because a wrong guess gives a wrong figure that looks computed.

const DIGITS_IN_A_GROUP: usize = 3;
/// Written alone in a cell, these say that there is no value.
const WORDS_FOR_NOTHING: [&str; 3] = ["-", "–", "n/a"];
const CURRENCY_SIGNS: [&str; 5] = ["€", "$", "£", "₺", "¥"];
const CURRENCY_CODES: [&str; 8] = ["EUR", "USD", "GBP", "TRY", "TL", "CHF", "JPY", "CNY"];
/// Units that may stand right behind a number. Others need a space before
/// them, so that a code such as `101A` stays a code.
const UNITS_WITHOUT_SPACE: [&str; 22] = [
    "%", "kg", "g", "mg", "t", "l", "ml", "m", "cm", "mm", "km", "h", "min", "s", "kWh", "MWh",
    "Wh", "kW", "MW", "bar", "°C", "°F",
];
const MOST_UNIT_CHARACTERS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColumnKind {
    Whole,
    Decimal,
    Date,
    Text,
    /// It looks like numbers or dates and cannot be read for certain.
    Unsettled,
}

impl ColumnKind {
    pub(crate) fn is_number(self) -> bool {
        matches!(self, Self::Whole | Self::Decimal)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DateStyle {
    YearFirst,
    DayFirst,
    MonthFirst,
}

impl DateStyle {
    const ALL: [Self; 3] = [Self::YearFirst, Self::DayFirst, Self::MonthFirst];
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
    Dates(DateStyle),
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

    pub(crate) fn kind(&self) -> ColumnKind {
        match self {
            Self::Numbers { is_whole: true, .. } => ColumnKind::Whole,
            Self::Numbers { .. } => ColumnKind::Decimal,
            Self::Dates(_) => ColumnKind::Date,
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
            Self::Numbers { unit, style, .. } => plain_number(without(cell, unit)?, *style),
            Self::Dates(style) => plain_date(cell, *style),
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

/// Whether a cell on its own can be read as a number or a date in some way.
pub(crate) fn reads_as_value(cell: &str) -> bool {
    let number = without(cell, &unit_of(cell)).unwrap_or(cell);
    NumberStyle::ALL
        .iter()
        .any(|&style| plain_number(number, style).is_some())
        || DateStyle::ALL
            .iter()
            .any(|&style| plain_date(cell, style).is_some())
        || is_date_with_a_short_year(cell)
}

/// A number with a zero in front, such as an order number, is a name.
fn is_code(cell: &str) -> bool {
    cell.len() > 1 && cell.starts_with('0') && cell.bytes().all(|byte| byte.is_ascii_digit())
}

fn numbers_of(filled: &[&str]) -> Option<Reading> {
    let unit = unit_of(filled.first()?);
    let numbers: Vec<&str> = filled
        .iter()
        .map(|cell| without(cell, &unit))
        .collect::<Option<_>>()?;
    let read_as = |style: NumberStyle| -> Option<Vec<String>> {
        numbers
            .iter()
            .map(|number| plain_number(number, style))
            .collect()
    };
    let (style, values) = match NumberStyle::ALL.map(read_as) {
        [Some(values), None] => (NumberStyle::PointForDecimals, values),
        [None, Some(values)] => (NumberStyle::CommaForDecimals, values),
        [Some(one), Some(other)] if one == other => (NumberStyle::PointForDecimals, one),
        _ => return None,
    };
    Some(Reading::Numbers {
        unit,
        style,
        is_whole: values.iter().all(|value| !value.contains('.')),
    })
}

fn dates_of(filled: &[&str]) -> Option<Reading> {
    let mut found: Option<(DateStyle, Vec<String>)> = None;
    for style in DateStyle::ALL {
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
    found.map(|(style, _)| Reading::Dates(style))
}

fn unit_of(cell: &str) -> Unit {
    let mut unit = Unit::default();
    let mut rest = cell;
    let starts_with = |rest: &str, sign: &str| {
        rest.strip_prefix(sign).is_some_and(|number| {
            number.trim_start().starts_with(['-', '+']) || starts_with_digit(number.trim_start())
        })
    };
    let before = CURRENCY_SIGNS
        .iter()
        .chain(&CURRENCY_CODES)
        .find(|sign| starts_with(rest, sign));
    if let Some(sign) = before {
        unit.before = (*sign).to_string();
        rest = &rest[sign.len()..];
    }
    let end_of_number = rest
        .rfind(|character: char| character.is_ascii_digit())
        .map_or(rest.len(), |place| place + 1);
    let behind = &rest[end_of_number..];
    let is_known = UNITS_WITHOUT_SPACE
        .iter()
        .chain(&CURRENCY_SIGNS)
        .chain(&CURRENCY_CODES)
        .any(|known| behind.trim_start() == *known);
    let is_a_word = behind.starts_with(char::is_whitespace)
        && behind.trim_start().chars().count() <= MOST_UNIT_CHARACTERS
        && behind.trim_start().chars().all(char::is_alphabetic);
    if !behind.is_empty() && (is_known || is_a_word) {
        unit.behind = behind.trim_start().to_string();
    }
    unit
}

fn starts_with_digit(text: &str) -> bool {
    text.starts_with(|character: char| character.is_ascii_digit())
}

/// The cell without the unit, or `None` where it does not have it.
fn without<'cell>(cell: &'cell str, unit: &Unit) -> Option<&'cell str> {
    let number = cell.strip_prefix(unit.before.as_str())?;
    Some(number.strip_suffix(unit.behind.as_str())?.trim())
}

/// The number with a point for its decimals and nothing between its
/// thousands, or `None` where it is not one in this style.
fn plain_number(text: &str, style: NumberStyle) -> Option<String> {
    let (decimal_mark, group_mark) = style.marks();
    let (sign, digits) = match text.strip_prefix('-').or_else(|| text.strip_prefix('−')) {
        Some(digits) => ("-", digits),
        None => ("", text.strip_prefix('+').unwrap_or(text)),
    };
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

fn without_groups(whole: &str, group_mark: char) -> Option<String> {
    let is_mark = |character: char| {
        character == group_mark || matches!(character, ' ' | '\u{a0}' | '\u{202f}' | '\'' | '’')
    };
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

/// The date as `YYYY-MM-DD`, with its time behind it where it has one.
fn plain_date(text: &str, style: DateStyle) -> Option<String> {
    let (date, time) = match text.split_once(['T', ' ']) {
        Some((date, time)) => (date, Some(plain_time(time.trim())?)),
        None => (text, None),
    };
    let mark = date.chars().find(|character| !character.is_ascii_digit())?;
    let allowed_marks: &[char] = match style {
        DateStyle::YearFirst => &['-', '/', '.'],
        DateStyle::DayFirst => &['.', '/', '-'],
        // Nobody writes the month first with points.
        DateStyle::MonthFirst => &['/', '-'],
    };
    if !allowed_marks.contains(&mark) {
        return None;
    }
    let parts: Vec<&str> = date.split(mark).collect();
    let [first, second, third] = parts[..] else {
        return None;
    };
    let (year, month, day) = match style {
        DateStyle::YearFirst => (first, second, third),
        DateStyle::DayFirst => (third, second, first),
        DateStyle::MonthFirst => (third, first, second),
    };
    let number = |part: &str, lengths: std::ops::RangeInclusive<usize>| {
        (lengths.contains(&part.len()) && part.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| part.parse::<u32>().ok())
            .flatten()
    };
    let (year, month, day) = (
        number(year, 4..=4)?,
        number(month, 1..=2)?,
        number(day, 1..=2)?,
    );
    if day == 0 || day > days_in(year, month)? {
        return None;
    }
    let date = format!("{year:04}-{month:02}-{day:02}");
    Some(match time {
        Some(time) => format!("{date} {time}"),
        None => date,
    })
}

fn plain_time(text: &str) -> Option<String> {
    let parts: Vec<u32> = text
        .split(':')
        .map(|part| {
            (part.len() == 2 && part.bytes().all(|byte| byte.is_ascii_digit()))
                .then(|| part.parse().ok())
                .flatten()
        })
        .collect::<Option<_>>()?;
    match parts[..] {
        [hour, minute] if hour < 24 && minute < 60 => Some(format!("{hour:02}:{minute:02}")),
        [hour, minute, second] if hour < 24 && minute < 60 && second < 60 => {
            Some(format!("{hour:02}:{minute:02}:{second:02}"))
        }
        _ => None,
    }
}

fn days_in(year: u32, month: u32) -> Option<u32> {
    let is_leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    Some(match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap => 29,
        2 => 28,
        _ => return None,
    })
}

/// Such as `03.04.26`, whose century nobody can be sure of.
fn is_date_with_a_short_year(cell: &str) -> bool {
    ['.', '/', '-'].iter().any(|&mark| {
        let parts: Vec<&str> = cell.split(mark).collect();
        parts.len() == 3
            && parts[2].len() == 2
            && parts.iter().all(|part| {
                (1..=2).contains(&part.len()) && part.bytes().all(|byte| byte.is_ascii_digit())
            })
    })
}

#[cfg(test)]
#[path = "table_values_tests.rs"]
mod tests;
