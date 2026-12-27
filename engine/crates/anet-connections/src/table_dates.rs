//! Dates as people write them, and as text that sorts by time (specs/0186, TQA-4).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FirstInDate {
    Year,
    Day,
    Month,
}

impl FirstInDate {
    pub(crate) const ALL: [Self; 3] = [Self::Year, Self::Day, Self::Month];
}

/// The date as `YYYY-MM-DD`, with its time behind it where it has one.
pub(crate) fn plain_date(text: &str, style: FirstInDate) -> Option<String> {
    let (date, time) = match text.split_once(['T', ' ']) {
        Some((date, time)) => (date, Some(plain_time(time.trim())?)),
        None => (text, None),
    };
    let mark = date.chars().find(|character| !character.is_ascii_digit())?;
    let allowed_marks: &[char] = match style {
        FirstInDate::Year => &['-', '/', '.'],
        FirstInDate::Day => &['.', '/', '-'],
        // Nobody writes the month first with points.
        FirstInDate::Month => &['/', '-'],
    };
    if !allowed_marks.contains(&mark) {
        return None;
    }
    let parts: Vec<&str> = date.split(mark).collect();
    let [first, second, third] = parts[..] else {
        return None;
    };
    let (year, month, day) = match style {
        FirstInDate::Year => (first, second, third),
        FirstInDate::Day => (third, second, first),
        FirstInDate::Month => (third, first, second),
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
pub(crate) fn is_date_with_a_short_year(cell: &str) -> bool {
    ['.', '/', '-'].iter().any(|&mark| {
        let parts: Vec<&str> = cell.split(mark).collect();
        parts.len() == 3
            && parts[2].len() == 2
            && parts.iter().all(|part| {
                (1..=2).contains(&part.len()) && part.bytes().all(|byte| byte.is_ascii_digit())
            })
    })
}
