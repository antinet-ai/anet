//! `sum`, `total`, `avg` and `count` over the tables of a conversation (specs/0186). The
//! database's own read the text `1,200 lb` as 1 and add that up without a word; these refuse it.
//! Theirs also give whole numbers, so that 15 rows divided by 40 are 0; these divide.

use crate::table_values::one_line;
use rusqlite::functions::{Aggregate, Context, FunctionFlags, WindowAggregate};
use rusqlite::types::{Value, ValueRef};
use rusqlite::{Connection, Error, Result};

/// Up to here a decimal number holds every whole number exactly.
const MOST_EXACT_AS_DECIMAL: i128 = 1 << 53;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Function {
    Sum,
    Total,
    Average,
}

impl Function {
    const ALL: [Self; 3] = [Self::Sum, Self::Total, Self::Average];

    fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Total => "total",
            Self::Average => "avg",
        }
    }
}

#[derive(Debug, thiserror::Error)]
enum NoSum {
    #[error(
        "{function}() was given '{value}', which is text and not a number, so it cannot be added \
         up. Use another column, or say that these values cannot be calculated with"
    )]
    NotANumber {
        function: &'static str,
        value: String,
    },
    #[error("the sum is too large for a whole number")]
    TooLarge,
}

fn failed(error: NoSum) -> Error {
    Error::UserFunctionError(Box::new(error))
}

#[derive(Debug, Clone, Copy)]
enum Number {
    Whole(i64),
    Decimal(f64),
}

#[derive(Debug, Clone, Copy, Default)]
struct RunningSum {
    values: i64,
    whole: i128,
    decimals: i64,
    decimal: f64,
    /// What the additions so far have rounded off.
    rounded_off: f64,
}

impl RunningSum {
    fn add_decimal(&mut self, number: f64) {
        let sum = self.decimal + number;
        self.rounded_off += if self.decimal.abs() >= number.abs() {
            (self.decimal - sum) + number
        } else {
            (number - sum) + self.decimal
        };
        self.decimal = sum;
    }

    fn put_in(&mut self, number: Number) {
        self.values += 1;
        match number {
            Number::Whole(number) => self.whole += i128::from(number),
            Number::Decimal(number) => {
                self.decimals += 1;
                self.add_decimal(number);
            }
        }
    }

    fn take_out(&mut self, number: Number) {
        self.values -= 1;
        match number {
            Number::Whole(number) => self.whole -= i128::from(number),
            Number::Decimal(number) => {
                self.decimals -= 1;
                self.add_decimal(-number);
            }
        }
    }

    fn as_decimal(&self) -> f64 {
        self.whole as f64 + (self.decimal + self.rounded_off)
    }

    fn result(&self, function: Function) -> Result<Value> {
        Ok(match function {
            Function::Total => Value::Real(self.as_decimal()),
            _ if self.values == 0 => Value::Null,
            Function::Average => Value::Real(self.as_decimal() / self.values as f64),
            Function::Sum if self.decimals > 0 => Value::Real(self.as_decimal()),
            Function::Sum if self.whole.abs() <= MOST_EXACT_AS_DECIMAL => {
                Value::Real(self.whole as f64)
            }
            Function::Sum => {
                Value::Integer(i64::try_from(self.whole).map_err(|_| failed(NoSum::TooLarge))?)
            }
        })
    }
}

impl Function {
    fn number(self, context: &Context<'_>) -> Result<Option<Number>> {
        let not_a_number = |value: String| {
            failed(NoSum::NotANumber {
                function: self.name(),
                value,
            })
        };
        match context.get_raw(0) {
            ValueRef::Null => Ok(None),
            ValueRef::Integer(number) => Ok(Some(Number::Whole(number))),
            ValueRef::Real(number) => Ok(Some(Number::Decimal(number))),
            // Text that a statement has made into a number, such as with
            // `replace(weight, ' kg', '')`, is one.
            ValueRef::Text(bytes) => {
                let text = String::from_utf8_lossy(bytes);
                number_in(text.trim())
                    .map(Some)
                    .ok_or_else(|| not_a_number(one_line(&text)))
            }
            ValueRef::Blob(_) => Err(not_a_number("data".to_string())),
        }
    }
}

fn number_in(text: &str) -> Option<Number> {
    if !text
        .bytes()
        .all(|byte| byte.is_ascii_digit() || matches!(byte, b'+' | b'-' | b'.' | b'e' | b'E'))
    {
        return None;
    }
    if let Ok(number) = text.parse() {
        return Some(Number::Whole(number));
    }
    text.parse()
        .ok()
        .filter(|number: &f64| number.is_finite())
        .map(Number::Decimal)
}

impl Aggregate<RunningSum, Value> for Function {
    fn init(&self, _: &mut Context<'_>) -> Result<RunningSum> {
        Ok(RunningSum::default())
    }

    fn step(&self, context: &mut Context<'_>, sum: &mut RunningSum) -> Result<()> {
        if let Some(number) = self.number(context)? {
            sum.put_in(number);
        }
        Ok(())
    }

    fn finalize(&self, _: &mut Context<'_>, sum: Option<RunningSum>) -> Result<Value> {
        sum.unwrap_or_default().result(*self)
    }
}

impl WindowAggregate<RunningSum, Value> for Function {
    fn value(&self, sum: Option<&mut RunningSum>) -> Result<Value> {
        sum.map_or(RunningSum::default(), |sum| *sum).result(*self)
    }

    fn inverse(&self, context: &mut Context<'_>, sum: &mut RunningSum) -> Result<()> {
        if let Some(number) = self.number(context)? {
            sum.take_out(number);
        }
        Ok(())
    }
}

/// The number of rows, or of those that hold a value.
#[derive(Debug, Clone, Copy)]
struct Count;

fn is_counted(context: &Context<'_>) -> bool {
    context.is_empty() || context.get_raw(0) != ValueRef::Null
}

impl Aggregate<i64, Value> for Count {
    fn init(&self, _: &mut Context<'_>) -> Result<i64> {
        Ok(0)
    }

    fn step(&self, context: &mut Context<'_>, count: &mut i64) -> Result<()> {
        *count += i64::from(is_counted(context));
        Ok(())
    }

    fn finalize(&self, _: &mut Context<'_>, count: Option<i64>) -> Result<Value> {
        Ok(Value::Real(count.unwrap_or(0) as f64))
    }
}

impl WindowAggregate<i64, Value> for Count {
    fn value(&self, count: Option<&mut i64>) -> Result<Value> {
        Ok(Value::Real(count.map_or(0, |count| *count) as f64))
    }

    fn inverse(&self, context: &mut Context<'_>, count: &mut i64) -> Result<()> {
        *count -= i64::from(is_counted(context));
        Ok(())
    }
}

/// Puts them in the place of the database's own.
pub(crate) fn work_out_sums_and_counts(connection: &Connection) -> Result<()> {
    let flags = FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC;
    for function in Function::ALL {
        connection.create_window_function(function.name(), 1, flags, function)?;
    }
    for value_count in [0, 1] {
        connection.create_window_function("count", value_count, flags, Count)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::work_out_sums_and_counts;
    use rusqlite::Connection;
    use rusqlite::types::Value;

    fn both(select: &str) -> [Result<Vec<Value>, String>; 2] {
        [false, true].map(|with_ours| {
            let connection = Connection::open_in_memory().unwrap();
            connection
                .execute_batch(
                    "CREATE TABLE t (n INTEGER, d REAL, w TEXT, g TEXT);
                     INSERT INTO t VALUES (1, 0.1, '4', 'a'), (2, 0.2, '5.5', 'a'),
                         (NULL, 1e16, NULL, 'b'), (9007199254740993, -1e16, ' 7 ', 'b')",
                )
                .unwrap();
            if with_ours {
                work_out_sums_and_counts(&connection).unwrap();
            }
            let mut statement = connection
                .prepare(select)
                .map_err(|error| error.to_string())?;
            let rows = statement.query_map([], |row| row.get(0)).unwrap();
            rows.collect::<Result<_, _>>()
                .map_err(|error| error.to_string())
        })
    }

    #[test]
    fn numbers_are_added_up_as_the_database_does() {
        for select in [
            "SELECT sum(n) FROM t",
            "SELECT sum(d) FROM t",
            "SELECT total(n) FROM t",
            "SELECT avg(n) FROM t WHERE n < 3",
            "SELECT avg(d) FROM t",
            "SELECT sum(w) FROM t",
            "SELECT sum(DISTINCT n % 2) FROM t",
            "SELECT sum(n) FILTER (WHERE g = 'a') FROM t",
            "SELECT sum(n) FROM t WHERE 0",
            "SELECT total(n) FROM t WHERE 0",
            "SELECT avg(n) FROM t WHERE 0",
            "SELECT sum(n) FROM t GROUP BY g ORDER BY g",
            "SELECT count(*) FROM t",
            "SELECT count(n) FROM t",
            "SELECT count(DISTINCT g) FROM t",
            "SELECT count(*) FROM t WHERE 0",
            "SELECT count(*) FILTER (WHERE g = 'a') FROM t",
            "SELECT count(*) FROM t GROUP BY g HAVING count(*) > 1 ORDER BY count(*) DESC",
            "SELECT count(n) OVER (ORDER BY rowid ROWS 1 PRECEDING) FROM t",
            "SELECT n FROM t ORDER BY rowid LIMIT (SELECT count(*) - 2 FROM t)",
            "SELECT sum(n) OVER (ORDER BY rowid) FROM t",
            "SELECT sum(n) OVER (ORDER BY rowid ROWS 1 PRECEDING) FROM t",
            "SELECT avg(n) OVER (ORDER BY rowid ROWS 1 PRECEDING) FROM t WHERE rowid < 4",
        ] {
            let [theirs, ours] = both(select);
            let as_decimals = |values: Result<Vec<Value>, String>| -> Vec<Option<f64>> {
                values
                    .unwrap_or_else(|error| panic!("{select}: {error}"))
                    .into_iter()
                    .map(|value| match value {
                        Value::Integer(number) => Some(number as f64),
                        Value::Real(number) => Some(number),
                        _ => None,
                    })
                    .collect()
            };
            assert_eq!(as_decimals(theirs), as_decimals(ours), "{select}");
        }
    }

    #[test]
    fn sums_and_counts_divide_without_loss_and_large_sums_stay_exact() {
        let [theirs, ours] = both("SELECT sum(g = 'a') / count(*) FROM t WHERE rowid < 4");
        assert_eq!(theirs.unwrap(), [Value::Integer(0)]);
        assert_eq!(ours.unwrap(), [Value::Real(2.0 / 3.0)]);
        let [theirs, ours] = both("SELECT count(n) / count(*) FROM t");
        assert_eq!(theirs.unwrap(), [Value::Integer(0)]);
        assert_eq!(ours.unwrap(), [Value::Real(0.75)]);
        let [_, ours] = both("SELECT sum(n) FROM t");
        assert_eq!(ours.unwrap(), [Value::Integer(9_007_199_254_740_996)]);
    }

    #[test]
    fn text_is_refused_where_the_database_would_add_up_its_first_digits() {
        for (select, value) in [
            ("SELECT sum('1,200 lb')", "'1,200 lb'"),
            ("SELECT avg('1:30')", "'1:30'"),
            ("SELECT total('about 5')", "'about 5'"),
            ("SELECT sum('')", "''"),
            ("SELECT sum('inf')", "'inf'"),
            ("SELECT sum(g) FROM t", "'a'"),
            ("SELECT sum(g) OVER () FROM t", "'a'"),
        ] {
            let [theirs, ours] = both(select);
            assert!(theirs.is_ok(), "{select}");
            let error = ours.unwrap_err();
            assert!(
                error.contains(value) && error.contains("is text"),
                "{error}"
            );
        }
        let [_, ours] = both("SELECT sum(9223372036854775807) FROM t");
        assert!(ours.unwrap_err().contains("too large"));
    }
}
