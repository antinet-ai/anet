//! A connected database file: a model lists its tables and asks it questions (specs/0170,
//! CNX-10).
//!
//! The file is opened so that neither it nor its folder changes, and a statement may only read:
//! what it may touch is decided while it is compiled, before any of it runs.

use crate::call::{
    CallError, CallLimits, CallResult, ConnectedTool, Source, StopSignal, read_arguments,
};
use crate::database_file::DatabaseFile;
use crate::database_rows::RowText;
use rusqlite::config::DbConfig;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::limits::Limit;
use rusqlite::{Connection, ErrorCode};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Duration;

pub const TABLES_TOOL: &str = "tables";
pub const QUERY_TOOL: &str = "query";

pub(crate) const MAX_ROWS: usize = 1000;
const MAX_LISTED_TABLES: usize = 500;
/// The instructions of the database's virtual machine a statement may take,
/// and how many pass between two looks at the clock.
const MAX_STEPS: u64 = 500_000_000;
const STEPS_BETWEEN_CHECKS: u16 = 1000;
const WAIT_FOR_WRITER: Duration = Duration::from_secs(2);
const MAX_VALUE_BYTES: i32 = 64 * 1024 * 1024;
const MAX_STATEMENT_BYTES: i32 = 16 * 1024;
const MAX_DATABASE_MESSAGE_BYTES: usize = 300;

/// Tables every database has: its own list of tables, and the two that read
/// the parts of a JSON value.
pub(crate) const BUILT_IN_TABLES: [&str; 4] = ["sqlite_master", "sqlite_schema", "json_each", "json_tree"];

/// The functions a statement may use: none reads a file, loads code, waits
/// or changes anything.
const ALLOWED_FUNCTIONS: [&str; 81] = [
    "->",
    "->>",
    "abs",
    "avg",
    "ceil",
    "ceiling",
    "char",
    "coalesce",
    "concat",
    "concat_ws",
    "count",
    "cume_dist",
    "current_date",
    "current_time",
    "current_timestamp",
    "date",
    "datetime",
    "dense_rank",
    "exp",
    "first_value",
    "floor",
    "format",
    "glob",
    "group_concat",
    "hex",
    "if",
    "ifnull",
    "iif",
    "instr",
    "json",
    "json_array",
    "json_array_length",
    "json_each",
    "json_extract",
    "json_group_array",
    "json_group_object",
    "json_object",
    "json_quote",
    "json_tree",
    "json_type",
    "json_valid",
    "julianday",
    "lag",
    "last_value",
    "lead",
    "length",
    "like",
    "ln",
    "log",
    "lower",
    "ltrim",
    "max",
    "min",
    "mod",
    "nth_value",
    "ntile",
    "nullif",
    "octet_length",
    "percent_rank",
    "pow",
    "power",
    "printf",
    "quote",
    "rank",
    "replace",
    "round",
    "row_number",
    "rtrim",
    "sign",
    "sqrt",
    "strftime",
    "string_agg",
    "substr",
    "substring",
    "sum",
    "time",
    "timediff",
    "total",
    "trim",
    "typeof",
    "unixepoch",
];

#[derive(Debug, Clone)]
pub struct Database {
    path: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TablesArguments {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct QueryArguments {
    pub(crate) sql: String,
}

impl Database {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn tools(&self) -> Vec<ConnectedTool> {
        vec![
            ConnectedTool {
                name: TABLES_TOOL.to_string(),
                description: "List the tables of the database with their columns, to see what it \
                              can answer. Call it before the first query, and whenever a \
                              question may be about what the database records. What it does not \
                              record is not known: say so and do not guess."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }),
            },
            ConnectedTool {
                name: QUERY_TOOL.to_string(),
                description: format!(
                    "Run one SQLite SELECT statement and return its rows, at most {MAX_ROWS}. \
                     Use the table and column names that {TABLES_TOOL} lists."
                ),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "sql": {
                            "type": "string",
                            "description": "The SELECT statement"
                        }
                    },
                    "required": ["sql"],
                    "additionalProperties": false
                }),
            },
        ]
    }

    pub fn call(
        &self,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
    ) -> Result<CallResult, CallError> {
        limits.stop.check()?;
        let statement = match tool {
            TABLES_TOOL => {
                let TablesArguments {} = read_arguments(arguments)?;
                None
            }
            QUERY_TOOL => Some(read_arguments::<QueryArguments>(arguments)?.sql),
            _ => return Err(CallError::UnknownTool),
        };
        let mut file = DatabaseFile::open(&self.path)?;
        let result = match statement {
            None => list_tables(file.connection(), limits),
            Some(statement) => run_query(file.connection(), &statement, limits),
        };
        let result = result.map_err(|failure| failure.into_call_error(&limits.stop))?;
        file.check_unchanged()?;
        Ok(result)
    }
}

/// What ended a call inside the database, before it is known whether the
/// call's own limits were the reason.
pub(crate) enum QueryFailure {
    Database(rusqlite::Error),
    NotOneReadingStatement,
}

impl From<rusqlite::Error> for QueryFailure {
    fn from(error: rusqlite::Error) -> Self {
        Self::Database(error)
    }
}

impl QueryFailure {
    pub(crate) fn into_call_error(self, stop: &StopSignal) -> CallError {
        let error = match self {
            Self::NotOneReadingStatement => return CallError::NotOneReadingStatement,
            Self::Database(error) => error,
        };
        match error.sqlite_error_code() {
            Some(ErrorCode::OperationInterrupted) => {
                stop.check().err().unwrap_or(CallError::TooMuchWork)
            }
            Some(ErrorCode::AuthorizationForStatementDenied) => CallError::StatementNotAllowed,
            Some(ErrorCode::OutOfMemory) => CallError::TooMuchWork,
            _ if matches!(error, rusqlite::Error::MultipleStatement) => {
                CallError::NotOneReadingStatement
            }
            _ => {
                let message = error.to_string();
                CallError::Database(
                    crate::call::cut_to(&message, MAX_DATABASE_MESSAGE_BYTES).to_string(),
                )
            }
        }
    }
}

/// The tables and views a person made. Virtual tables run code of their own
/// when they are read, so they are left out and cannot be queried.
pub(crate) fn table_names(connection: &Connection) -> rusqlite::Result<Vec<String>> {
    connection
        .prepare(
            "SELECT name FROM pragma_table_list WHERE schema = 'main' \
             AND type IN ('table', 'view') AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' \
             ORDER BY name",
        )?
        .query_map([], |row| row.get(0))?
        .collect()
}

fn list_tables(
    connection: &mut Connection,
    limits: &CallLimits,
) -> Result<CallResult, QueryFailure> {
    bound_work(connection, &limits.stop)?;
    let names = table_names(connection)?;
    let mut text = RowText::within(limits.max_result_bytes);
    let mut columns_of = connection
        .prepare("SELECT name, type FROM pragma_table_xinfo(?1) WHERE hidden <> 1 ORDER BY cid")?;
    for name in names.iter().take(MAX_LISTED_TABLES) {
        let columns: Vec<String> = columns_of
            .query_map([name], |row| {
                let column: String = row.get(0)?;
                let column_type: String = row.get(1)?;
                Ok(format!("{column} {column_type}").trim_end().to_string())
            })?
            .collect::<rusqlite::Result<_>>()?;
        if !text.push_line(&format!("{name} ({})", columns.join(", "))) {
            break;
        }
    }
    let was_cut = text.line_count() < names.len();
    if names.is_empty() {
        text.push_line("The database has no tables.");
    }
    if was_cut {
        text.push_notice(&format!(
            "[{} of {} tables are shown. The others are in sqlite_schema.]",
            text.line_count(),
            names.len()
        ));
    }
    Ok(CallResult {
        text: text.finish(),
        sources: Vec::new(),
        was_cut,
    })
}

fn run_query(
    connection: &mut Connection,
    statement_text: &str,
    limits: &CallLimits,
) -> Result<CallResult, QueryFailure> {
    bound_work(connection, &limits.stop)?;
    let readable_tables: HashSet<String> = table_names(connection)?
        .into_iter()
        .chain(BUILT_IN_TABLES.map(str::to_string))
        .collect();
    connection.authorizer(Some(move |context: AuthContext<'_>| {
        authorize(&context.action, &readable_tables)
    }))?;
    bound_statements(connection)?;

    let mut statement = connection.prepare(statement_text)?;
    if !statement.readonly() || statement.column_count() == 0 {
        return Err(QueryFailure::NotOneReadingStatement);
    }
    let mut text = RowText::within(limits.max_result_bytes);
    let column_names: Vec<String> = statement.column_names().map(str::to_string).collect();
    let mut was_cut = !text.push_line(&column_names.join(" | "));
    let mut row_count = 0;
    let mut rows = statement.query([])?;
    while let Some(row) = rows.next()? {
        if was_cut || row_count == MAX_ROWS || !text.push_row(row, column_names.len())? {
            was_cut = true;
            break;
        }
        row_count += 1;
    }
    if was_cut {
        text.push_notice(&format!(
            "[Cut after {row_count} rows; there are more. Ask for fewer rows or columns, or for \
             a count or a sum.]"
        ));
    } else if row_count == 0 {
        text.push_notice("[No rows.]");
    }
    was_cut |= text.has_cut_values();
    Ok(CallResult {
        text: text.finish(),
        sources: vec![Source::Query {
            statement: statement_text.to_string(),
            row_count,
        }],
        was_cut,
    })
}

pub(crate) fn authorize(action: &AuthAction<'_>, readable_tables: &HashSet<String>) -> Authorization {
    let is_allowed = match action {
        AuthAction::Select | AuthAction::Recursive => true,
        // A statement that reads no column of a table names it as it was written, which may be a
        // name the statement itself gave to a part of it.
        AuthAction::Read {
            table_name,
            column_name,
        } => column_name.is_empty() || readable_tables.contains(*table_name),
        AuthAction::Function { function_name } => {
            ALLOWED_FUNCTIONS.contains(&function_name.to_ascii_lowercase().as_str())
        }
        _ => false,
    };
    if is_allowed {
        Authorization::Allow
    } else {
        Authorization::Deny
    }
}

pub(crate) fn bound_work(connection: &mut Connection, stop: &StopSignal) -> rusqlite::Result<()> {
    connection.busy_timeout(WAIT_FOR_WRITER)?;
    let stop = stop.clone();
    let mut checks_left = MAX_STEPS / u64::from(STEPS_BETWEEN_CHECKS);
    connection.progress_handler(
        i32::from(STEPS_BETWEEN_CHECKS),
        Some(move || {
            checks_left = checks_left.saturating_sub(1);
            checks_left == 0 || stop.check().is_err()
        }),
    )
}

/// The database library's own advice for a file and a statement that cannot
/// be trusted.
pub(crate) fn bound_statements(connection: &Connection) -> rusqlite::Result<()> {
    for (setting, is_on) in [
        (DbConfig::SQLITE_DBCONFIG_DEFENSIVE, true),
        (DbConfig::SQLITE_DBCONFIG_TRUSTED_SCHEMA, false),
        (DbConfig::SQLITE_DBCONFIG_WRITABLE_SCHEMA, false),
        (DbConfig::SQLITE_DBCONFIG_ENABLE_TRIGGER, false),
        (DbConfig::SQLITE_DBCONFIG_ENABLE_ATTACH_CREATE, false),
        (DbConfig::SQLITE_DBCONFIG_ENABLE_ATTACH_WRITE, false),
        // A misspelt column in double quotes is an error the model can correct, not a text.
        (DbConfig::SQLITE_DBCONFIG_DQS_DML, false),
    ] {
        connection.set_db_config(setting, is_on)?;
    }
    for (limit, value) in [
        (Limit::SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES),
        (Limit::SQLITE_LIMIT_SQL_LENGTH, MAX_STATEMENT_BYTES),
        (Limit::SQLITE_LIMIT_EXPR_DEPTH, 100),
        (Limit::SQLITE_LIMIT_COMPOUND_SELECT, 50),
        (Limit::SQLITE_LIMIT_VDBE_OP, 100_000),
        (Limit::SQLITE_LIMIT_LIKE_PATTERN_LENGTH, 1000),
        (Limit::SQLITE_LIMIT_ATTACHED, 0),
        (Limit::SQLITE_LIMIT_VARIABLE_NUMBER, 0),
        (Limit::SQLITE_LIMIT_TRIGGER_DEPTH, 0),
        (Limit::SQLITE_LIMIT_WORKER_THREADS, 0),
    ] {
        connection.set_limit(limit, value)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "database_tests.rs"]
mod tests;
