//! One statement over the tables of a conversation, in the reader's process and in memory only
//! (specs/0186, TQA-8 to TQA-10). The rules for a connected database's statements hold here too.

use crate::call::{CallError, CallLimits, CallResult, Source, StopSignal, read_arguments};
use crate::database::{
    BUILT_IN_TABLES, MAX_ROWS, QueryArguments, QueryFailure, authorize, bound_statements,
    bound_work, table_names,
};
use crate::database_rows::{RowText, decimal_text};
use crate::table_sums::work_out_sums_and_counts;
use crate::table_time_functions::refuse_what_is_no_time;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::types::ValueRef;
use rusqlite::{Connection, Row, params_from_iter};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

const ROWS_BETWEEN_STOP_CHECKS: usize = 1000;
/// The part of a result kept for the count and the sums below the rows.
const NOTICE_PART: usize = 4;
const MOST_NOTICE_BYTES: usize = 2048;
const MORE_SUMS: &str = " (the sums of the other columns are left out here)";

/// A table as the reader is given it: names it can use without quotes, and
/// values that are written as the column's type wants them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TableToRead {
    pub(crate) name: String,
    pub(crate) columns: Vec<ColumnToRead>,
    pub(crate) row_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ColumnToRead {
    pub(crate) name: String,
    pub(crate) holds: Holds,
    /// One for each row; `None` where the cell is empty.
    pub(crate) values: Vec<Option<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Holds {
    WholeNumbers,
    DecimalNumbers,
    /// Dates are written as text that sorts by time.
    Text,
    /// Nothing may be worked out with it, and this is one of its values.
    Unsettled {
        example: String,
    },
}

impl Holds {
    fn type_name(&self) -> &'static str {
        match self {
            Self::WholeNumbers => "INTEGER",
            Self::DecimalNumbers => "REAL",
            Self::Text | Self::Unsettled { .. } => "TEXT",
        }
    }
}

pub(crate) fn call(
    tables: &[TableToRead],
    arguments: &Value,
    limits: &CallLimits,
) -> Result<CallResult, CallError> {
    let QueryArguments { sql } = read_arguments(arguments)?;
    let failed = |failure: QueryFailure| failure.into_call_error(&limits.stop);
    if let Some(refusal) =
        refusal_of_unsettled_column(tables, &sql, &limits.stop).map_err(failed)?
    {
        return Err(refusal);
    }
    let run = || -> Result<CallResult, QueryFailure> {
        let mut connection = Connection::open_in_memory()?;
        for table in tables {
            fill(&mut connection, table, &limits.stop)?;
        }
        bound(&mut connection, &limits.stop)?;
        let readable_tables = readable_tables(&connection)?;
        connection.authorizer(Some(move |context: AuthContext<'_>| {
            authorize(&context.action, &readable_tables)
        }))?;
        answer(&connection, &sql, limits)
    };
    run().map_err(failed)
}

fn bound(connection: &mut Connection, stop: &StopSignal) -> rusqlite::Result<()> {
    // A large sort would otherwise put rows of the table into a file.
    connection.pragma_update(None, "temp_store", "MEMORY")?;
    work_out_sums_and_counts(connection)?;
    refuse_what_is_no_time(connection)?;
    bound_work(connection, stop)?;
    bound_statements(connection)
}

fn readable_tables(connection: &Connection) -> rusqlite::Result<HashSet<String>> {
    Ok(table_names(connection)?
        .into_iter()
        .chain(BUILT_IN_TABLES.map(str::to_string))
        .collect())
}

fn create(connection: &Connection, table: &str, columns: &[&ColumnToRead]) -> rusqlite::Result<()> {
    let columns: Vec<String> = columns
        .iter()
        .map(|column| format!("{} {}", quoted(&column.name), column.holds.type_name()))
        .collect();
    connection.execute_batch(&format!(
        "CREATE TABLE {} ({})",
        quoted(table),
        columns.join(", ")
    ))
}

/// Fills the table without its unsettled columns, so that no way of naming
/// one, such as in a join, can reach its values.
fn fill(
    connection: &mut Connection,
    table: &TableToRead,
    stop: &StopSignal,
) -> rusqlite::Result<()> {
    let columns: Vec<&ColumnToRead> = table
        .columns
        .iter()
        .filter(|column| !matches!(column.holds, Holds::Unsettled { .. }))
        .collect();
    if columns.is_empty() {
        return Ok(());
    }
    let transaction = connection.transaction()?;
    create(&transaction, &table.name, &columns)?;
    {
        let places = vec!["?"; columns.len()].join(", ");
        let mut insert = transaction.prepare(&format!(
            "INSERT INTO {} VALUES ({places})",
            quoted(&table.name)
        ))?;
        for row in 0..table.row_count {
            if row % ROWS_BETWEEN_STOP_CHECKS == 0 && stop.check().is_err() {
                return Err(interrupted());
            }
            insert.execute(params_from_iter(
                columns
                    .iter()
                    .map(|column| column.values.get(row).and_then(Option::as_deref)),
            ))?;
        }
    }
    transaction.commit()
}

fn interrupted() -> rusqlite::Error {
    rusqlite::Error::SqliteFailure(
        rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_INTERRUPT),
        None,
    )
}

fn quoted(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// Why the statement cannot run where it names an unsettled column, or takes
/// it in with a `*`. It is prepared over empty tables that have every column,
/// and the database asks for leave for each one that it would read.
fn refusal_of_unsettled_column(
    tables: &[TableToRead],
    statement: &str,
    stop: &StopSignal,
) -> Result<Option<CallError>, QueryFailure> {
    let mut examples: HashMap<(String, String), String> = HashMap::new();
    for table in tables {
        for column in &table.columns {
            if let Holds::Unsettled { example } = &column.holds {
                let place = (table.name.clone(), column.name.clone());
                examples.insert(place, example.clone());
            }
        }
    }
    if examples.is_empty() {
        return Ok(None);
    }
    let mut connection = Connection::open_in_memory()?;
    for table in tables {
        create(
            &connection,
            &table.name,
            &table.columns.iter().collect::<Vec<_>>(),
        )?;
    }
    bound(&mut connection, stop)?;
    let readable_tables = readable_tables(&connection)?;
    let refusal = Arc::new(Mutex::new(None));
    let noted = Arc::clone(&refusal);
    connection.authorizer(Some(move |context: AuthContext<'_>| {
        if let AuthAction::Read {
            table_name,
            column_name,
        } = &context.action
            && let Some(example) =
                examples.get(&((*table_name).to_string(), (*column_name).to_string()))
        {
            *noted.lock().unwrap_or_else(PoisonError::into_inner) =
                Some(CallError::UnsettledColumn {
                    column: format!("{table_name}.{column_name}"),
                    example: example.clone(),
                });
            return Authorization::Deny;
        }
        authorize(&context.action, &readable_tables)
    }))?;
    // Any other failure comes again, and is told, where the statement runs.
    let _ = connection.prepare(statement);
    let refusal = refusal
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    Ok(refusal)
}

fn answer(
    connection: &Connection,
    statement_text: &str,
    limits: &CallLimits,
) -> Result<CallResult, QueryFailure> {
    let mut statement = connection.prepare(statement_text)?;
    if !statement.readonly() || statement.column_count() == 0 {
        return Err(QueryFailure::NotOneReadingStatement);
    }
    let names: Vec<String> = statement.column_names().map(str::to_string).collect();
    let notice_bytes = (limits.max_result_bytes / NOTICE_PART).min(MOST_NOTICE_BYTES);
    let mut text = RowText::for_figures(limits.max_result_bytes, notice_bytes);
    let mut sums = vec![Sum::Nothing; names.len()];
    let mut shows_all = text.push_line(&names.join(" | "));
    let mut shown_rows = 0;
    let mut row_count = 0;
    let mut was_counted_to_the_end = true;
    let mut stops_counting = None;
    let mut rows = statement.query([])?;
    while let Some(row) = rows.next()? {
        row_count += 1;
        if shows_all && shown_rows < MAX_ROWS && text.push_row(row, names.len())? {
            shown_rows += 1;
            add_up(&mut sums, row)?;
        } else {
            shows_all = false;
            // What is listed has to arrive before the call runs out of time.
            let stops_counting =
                stops_counting.get_or_insert_with(|| Instant::now() + limits.stop.time_left() / 2);
            if Instant::now() >= *stops_counting {
                was_counted_to_the_end = false;
                break;
            }
        }
    }
    text.push_notice(&notice(
        shown_rows,
        row_count,
        was_counted_to_the_end,
        &names,
        &sums,
        text.room_left(),
    ));
    let was_cut = !shows_all || text.has_cut_values();
    Ok(CallResult {
        text: text.finish(),
        sources: vec![Source::Query {
            statement: statement_text.to_string(),
            row_count,
        }],
        was_cut,
    })
}

fn notice(
    shown_rows: usize,
    row_count: usize,
    was_counted_to_the_end: bool,
    names: &[String],
    sums: &[Sum],
    most_bytes: usize,
) -> String {
    if shown_rows < row_count || !was_counted_to_the_end {
        let at_least = if was_counted_to_the_end {
            ""
        } else {
            "at least "
        };
        return format!(
            "[Rows are missing here: {shown_rows} of {at_least}{row_count} are listed. Ask for \
             fewer rows or columns, or for a count or a sum.]"
        );
    }
    if row_count == 1 {
        return "1 row".to_string();
    }
    let sums: Vec<String> = names
        .iter()
        .zip(sums)
        .filter_map(|(name, sum)| Some(format!("{name} = {}", sum.text()?)))
        .collect();
    if row_count < 2 || sums.is_empty() {
        return format!("{row_count} rows");
    }
    with_whole_sums(row_count, &sums, most_bytes)
}

/// Half a sum would be a wrong figure, so one without room is left out.
fn with_whole_sums(row_count: usize, sums: &[String], most_bytes: usize) -> String {
    let rows = format!("{row_count} rows");
    let mut shown = format!("{rows}\nAdded up over these rows: ");
    for (place, sum) in sums.iter().enumerate() {
        let separator = if place == 0 { "" } else { ", " };
        let is_last = place + 1 == sums.len();
        let ending = if is_last { "" } else { MORE_SUMS };
        if shown.len() + separator.len() + sum.len() + ending.len() > most_bytes {
            return if place == 0 { rows } else { shown + MORE_SUMS };
        }
        shown.push_str(separator);
        shown.push_str(sum);
    }
    shown
}

/// The sum of a column of the result, as long as it holds numbers alone.
#[derive(Debug, Clone, Copy)]
enum Sum {
    Nothing,
    Whole(i128),
    Decimal(f64),
    NotNumbers,
}

impl Sum {
    fn with(self, value: ValueRef<'_>) -> Self {
        match (self, value) {
            (Self::NotNumbers, _) | (_, ValueRef::Text(_) | ValueRef::Blob(_)) => Self::NotNumbers,
            (sum, ValueRef::Null) => sum,
            (Self::Nothing, ValueRef::Integer(number)) => Self::Whole(number.into()),
            (Self::Nothing, ValueRef::Real(number)) => Self::Decimal(number),
            (Self::Whole(sum), ValueRef::Integer(number)) => Self::Whole(sum + i128::from(number)),
            (Self::Whole(sum), ValueRef::Real(number)) => Self::Decimal(sum as f64 + number),
            (Self::Decimal(sum), ValueRef::Integer(number)) => Self::Decimal(sum + number as f64),
            (Self::Decimal(sum), ValueRef::Real(number)) => Self::Decimal(sum + number),
        }
    }

    fn text(self) -> Option<String> {
        match self {
            Self::Nothing | Self::NotNumbers => None,
            Self::Whole(sum) => Some(sum.to_string()),
            Self::Decimal(sum) => Some(decimal_text(sum)),
        }
    }
}

fn add_up(sums: &mut [Sum], row: &Row<'_>) -> rusqlite::Result<()> {
    for (column, sum) in sums.iter_mut().enumerate() {
        *sum = sum.with(row.get_ref(column)?);
    }
    Ok(())
}

#[cfg(test)]
#[path = "table_query_tests.rs"]
mod tests;
