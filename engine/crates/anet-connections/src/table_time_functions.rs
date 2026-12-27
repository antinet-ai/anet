//! `date`, `strftime` and their like over the tables of a conversation (specs/0186). The
//! database's own give NULL for what they cannot read, such as a column's name in quotes or a
//! word they do not know. Every comparison with it is untrue, so a model was told that no row
//! fits and passed that on. These refuse it.

use crate::table_values::one_line;
use rusqlite::functions::{Context, FunctionFlags};
use rusqlite::types::Value;
use rusqlite::{Connection, Error, Result, params_from_iter};

const FUNCTIONS: [&str; 6] = [
    "date",
    "time",
    "datetime",
    "julianday",
    "strftime",
    "unixepoch",
];
const ANY_NUMBER: i32 = -1;
const MOST_SHOWN: usize = 3;

#[derive(Debug, thiserror::Error)]
#[error(
    "{function}() could not read {given} as a time. Write the name of a column without quotes, a \
     day as '2026-12-31' and a change to it as '+14 days'"
)]
struct NoTime {
    function: &'static str,
    given: String,
}

fn shown(value: &Value) -> String {
    match value {
        Value::Null => "NULL".to_string(),
        Value::Integer(number) => number.to_string(),
        Value::Real(number) => number.to_string(),
        Value::Text(text) => format!("'{}'", one_line(text)),
        Value::Blob(_) => "data".to_string(),
    }
}

fn worked_out(own: &Connection, function: &'static str, context: &Context<'_>) -> Result<Value> {
    let given: Vec<Value> = (0..context.len())
        .map(|place| context.get_raw(place).try_into())
        .collect::<Result<_, _>>()?;
    let places = vec!["?"; given.len()].join(", ");
    let time: Value = own
        .prepare(&format!("SELECT {function}({places})"))?
        .query_row(params_from_iter(&given), |row| row.get(0))?;
    if time != Value::Null || given.contains(&Value::Null) {
        return Ok(time);
    }
    let given: Vec<String> = given.iter().take(MOST_SHOWN).map(shown).collect();
    Err(Error::UserFunctionError(Box::new(NoTime {
        function,
        given: given.join(", "),
    })))
}

/// Puts them in the place of the database's own, which work on in a database
/// beside it that holds nothing.
pub(crate) fn refuse_what_is_no_time(connection: &Connection) -> Result<()> {
    for function in FUNCTIONS {
        let own = Connection::open_in_memory()?;
        connection.create_scalar_function(
            function,
            ANY_NUMBER,
            FunctionFlags::SQLITE_UTF8,
            move |context| worked_out(&own, function, context),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::refuse_what_is_no_time;
    use rusqlite::Connection;
    use rusqlite::types::Value;

    fn both(select: &str) -> [Result<Value, String>; 2] {
        [false, true].map(|with_ours| {
            let connection = Connection::open_in_memory().unwrap();
            if with_ours {
                refuse_what_is_no_time(&connection).unwrap();
            }
            connection
                .query_row(select, [], |row| row.get(0))
                .map_err(|error| error.to_string())
        })
    }

    #[test]
    fn times_are_worked_out_as_the_database_does() {
        for select in [
            "SELECT date('2024-03-15', '-1 year')",
            "SELECT date('2024-01-31', 'start of month', '+1 month', '-1 day')",
            "SELECT date('2026-12-10 08:15')",
            "SELECT time('2026-12-10 08:15')",
            "SELECT datetime('2026-12-10', '+90 minutes')",
            "SELECT strftime('%Y-%m', '2026-12-10')",
            "SELECT julianday('2026-12-10') - julianday('2026-12-01')",
            "SELECT unixepoch('2026-12-10')",
            "SELECT date('now')",
            "SELECT date(NULL)",
            "SELECT date('2026-12-10', NULL)",
        ] {
            let [theirs, ours] = both(select);
            assert_eq!(theirs, ours, "{select}");
            assert!(ours.is_ok(), "{select}: {ours:?}");
        }
    }

    #[test]
    fn what_is_no_time_is_refused_where_the_database_gives_nothing() {
        for (select, given) in [
            (
                "SELECT date('last_test', '-1 year')",
                "'last_test', '-1 year'",
            ),
            (
                "SELECT date('2026-12-10', 'today')",
                "'2026-12-10', 'today'",
            ),
            ("SELECT julianday('10.12.2026')", "'10.12.2026'"),
            ("SELECT strftime('%Y', '')", "'%Y', ''"),
        ] {
            let [theirs, ours] = both(select);
            assert_eq!(theirs, Ok(Value::Null), "{select}");
            let error = ours.unwrap_err();
            assert!(error.contains(&format!("read {given} as")), "{error}");
        }
    }
}
