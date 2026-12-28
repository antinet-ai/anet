//! The tables that stand in a conversation, as one tool a model can ask (specs/0186). The model
//! writes the question as a statement, and the database works out the figures.

use crate::call::{CallError, CallLimits, CallResult, ConnectedTool, cut_to};
use crate::database_process::{HelperProgram, ReaderSource, call_reader};
use crate::table_names::{column_names, name_tells_all_of};
use crate::table_query::{ColumnToRead, Holds, TableToRead};
use crate::table_text::{TableText, tables_in};
use crate::table_total::{LastRow, last_row_of};
use crate::table_values::{ColumnKind, ReadColumn, is_empty, one_line, reads_as_value};
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::collections::{BTreeSet, HashSet};

pub const QUERY_TABLE_TOOL: &str = "query_table";

/// What the database library takes; a wider table stays text.
const MOST_COLUMNS: usize = 1000;
const MOST_DIFFERENT_VALUES_SHOWN: usize = 8;
const MOST_NAMES_BYTES: usize = 3000;
const MOST_HEADINGS_BYTES: usize = 500;

const WHAT_IT_DOES: &str = "Run one SQLite SELECT statement over the tables in the conversation \
    and return exact rows. Call it for every list, count, sum, average or comparison over them, \
    and never work one out yourself. Do not call it for anything else. Select only what answers \
    the question, and let SQLite do the counting and adding.";
const HOW_DATES_COMPARE: &str = " For dates use SQLite's date function: the day one year before \
    2024-03-15 is date('2024-03-15', '-1 year').";
const HOW_WHOLE_NUMBERS_DIVIDE: &str = " Whole numbers divide to whole numbers, so write \
    1.0 * a / b for a share or an average.";
const WHAT_IS_NOT_THERE: &str = " If the question asks for something that is none of the columns, \
    say that the table does not hold it.";
const WHAT_THE_QUOTES_MEAN: &str = " Text in quotes is copied from the table.";

/// A column as it was written and as it was read.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Column {
    name: String,
    written: String,
    read: ReadColumn,
    /// Whether nothing is copied from it into a description.
    hides_text: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Table {
    name: String,
    columns: Vec<Column>,
    row_count: usize,
    last_row: LastRow,
}

impl Column {
    fn shows_text(&self) -> bool {
        !self.hides_text
    }
}

/// The tables of a conversation, before it is known which of them a model has
/// room for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FoundTables(Vec<Table>);

impl FoundTables {
    /// Finds and reads the tables of these texts. A table that stands there
    /// twice is taken once.
    pub fn in_texts<'text>(texts: impl IntoIterator<Item = &'text str>) -> Self {
        let found: Vec<TableText> = texts
            .into_iter()
            .flat_map(tables_in)
            .filter(|table| table.header.len() <= MOST_COLUMNS)
            .collect();
        let mut seen = HashSet::new();
        let is_first: Vec<bool> = found.iter().map(|table| seen.insert(table)).collect();
        Self(
            found
                .into_iter()
                .zip(is_first)
                .filter_map(|(table, is_first)| is_first.then_some(table))
                .enumerate()
                .map(|(place, text)| Table::read(format!("table_{}", place + 1), text))
                .collect(),
        )
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Table {
    fn read(name: String, mut text: TableText) -> Self {
        let last_row = last_row_of(&text.rows);
        if last_row == LastRow::Total {
            text.rows.pop();
        }
        let columns = column_names(&text.header)
            .into_iter()
            .zip(text.header)
            .enumerate()
            .map(|(place, (name, written))| {
                let cells: Vec<&str> = text.rows.iter().map(|row| row[place].as_str()).collect();
                Column {
                    name,
                    written,
                    read: if last_row == LastRow::HeadedLikeATotal {
                        ReadColumn::not_settled_by_the_last(&cells)
                    } else {
                        ReadColumn::of(&cells)
                    },
                    hides_text: false,
                }
            })
            .collect();
        Self {
            name,
            columns,
            row_count: text.rows.len(),
            last_row,
        }
    }

    fn description(&self, most_bytes: usize) -> String {
        let whole = self.described(|column| column.description(column.shows_text()));
        if whole.len() <= most_bytes {
            return whole;
        }
        self.shortest_description()
    }

    fn shortest_description(&self) -> String {
        self.described(|column| column.description(false))
    }

    fn described(&self, describe: impl Fn(&Column) -> String) -> String {
        let columns: Vec<String> = self.columns.iter().map(describe).collect();
        let total = match self.last_row {
            LastRow::Total => " (the row of totals at its end is left out)",
            LastRow::HeadedLikeATotal => {
                " (its last row is headed as a total and is counted with the others, because it \
                 is not their sum)"
            }
            LastRow::LikeTheOthers => "",
        };
        format!(
            " Table {}, {} rows{total}, columns: {}.",
            self.name,
            self.row_count,
            columns.join("; ")
        )
    }

    fn to_read(&self) -> TableToRead {
        TableToRead {
            name: self.name.clone(),
            row_count: self.row_count,
            columns: self
                .columns
                .iter()
                .map(|column| ColumnToRead {
                    name: column.name.clone(),
                    holds: column.holds(),
                    values: column.read.values.clone(),
                })
                .collect(),
        }
    }

    fn names(&self) -> String {
        let columns: Vec<&str> = self
            .columns
            .iter()
            .map(|column| column.name.as_str())
            .collect();
        format!("{} with the columns {}", self.name, columns.join(", "))
    }
}

impl Column {
    fn holds(&self) -> Holds {
        match self.read.kind {
            ColumnKind::Whole => Holds::WholeNumbers,
            ColumnKind::Decimal => Holds::DecimalNumbers,
            ColumnKind::Date | ColumnKind::DateAndTime | ColumnKind::Text => Holds::Text,
            ColumnKind::Unsettled => Holds::Unsettled {
                example: self.example().map(one_line).unwrap_or_default(),
            },
        }
    }

    fn example(&self) -> Option<&str> {
        let mut filled = self.read.values.iter().flatten().map(String::as_str);
        if self.read.kind == ColumnKind::Unsettled {
            return filled.find(|value| !is_empty(value) && reads_as_value(value));
        }
        filled.next()
    }

    /// Its name and what it holds. Without `shows_text` nothing is copied
    /// from the table but numbers and dates, which the engine has read.
    fn description(&self, shows_text: bool) -> String {
        let kind = match self.read.kind {
            ColumnKind::Whole => "INTEGER",
            ColumnKind::Decimal => "REAL",
            ColumnKind::Date => "TEXT date YYYY-MM-DD",
            ColumnKind::DateAndTime => "TEXT date and time YYYY-MM-DD HH:MM",
            ColumnKind::Text => "TEXT",
            ColumnKind::Unsettled => {
                "cannot be used, because its values can be read in more than one way"
            }
        };
        let mut description = format!("{} {kind}", self.name);
        if let Some(shown) = self.shown_values(shows_text) {
            description.push_str(&format!(" ({shown})"));
        }
        if self.read.kind == ColumnKind::DateAndTime {
            description.push_str(&format!(", its day alone is date({})", self.name));
        }
        // A small model that saw `in_stock ..., written 'In stock'` wrote the
        // heading into its statement, which the database refused.
        if shows_text && !name_tells_all_of(&self.written) {
            description.push_str(&format!(", written {}", in_quotes(&self.written)));
        }
        if let Some(unit) = self.read.unit.as_deref().filter(|_| shows_text) {
            description.push_str(&format!(", in {}", in_quotes(unit)));
        }
        match self.read.empty_values() {
            0 => {}
            1 => description.push_str(", NULL in 1 row"),
            rows => description.push_str(&format!(", NULL in {rows} rows")),
        }
        description
    }

    fn shown_values(&self, shows_text: bool) -> Option<String> {
        let is_text = matches!(self.read.kind, ColumnKind::Text | ColumnKind::Unsettled);
        if is_text && !shows_text {
            return None;
        }
        if self.read.kind == ColumnKind::Text {
            let mut different = BTreeSet::new();
            for value in self.read.values.iter().flatten() {
                different.insert(value.as_str());
                if different.len() > MOST_DIFFERENT_VALUES_SHOWN {
                    break;
                }
            }
            if different.len() <= MOST_DIFFERENT_VALUES_SHOWN {
                let shown: Vec<String> = different.into_iter().map(in_quotes).collect();
                return (!shown.is_empty()).then(|| shown.join(", "));
            }
        }
        let example = self.example()?;
        Some(if is_text {
            format!("e.g. {}", in_quotes(example))
        } else {
            format!("e.g. {example}")
        })
    }
}

fn in_quotes(value: &str) -> String {
    format!("'{}'", one_line(value).replace('\'', "''"))
}

/// The tables a model is offered a query over.
#[derive(Debug, Clone)]
pub struct ConversationTables {
    reader: HelperProgram,
    tables: Vec<Table>,
    most_description_bytes: usize,
}

impl ConversationTables {
    /// Those of `found` that can be described in `most_description_bytes`
    /// each, or `None` where there is none.
    pub fn new(
        reader: HelperProgram,
        found: FoundTables,
        most_description_bytes: usize,
    ) -> Option<Self> {
        let mut tables = found.0;
        tables.retain(|table| table.shortest_description().len() <= most_description_bytes);
        (!tables.is_empty()).then_some(Self {
            reader,
            tables,
            most_description_bytes,
        })
    }

    pub fn column_count(&self) -> usize {
        self.tables.iter().map(|table| table.columns.len()).sum()
    }

    /// The same tables, whose descriptions copy text only from the columns
    /// that `shows` names by their place among all of them. A model may
    /// refuse to be shown some text.
    pub fn showing_text_of(&self, shows: impl Fn(usize) -> bool) -> Self {
        let mut tables = self.clone();
        let columns = tables
            .tables
            .iter_mut()
            .flat_map(|table| &mut table.columns);
        for (place, column) in columns.enumerate() {
            column.hides_text = !shows(place);
        }
        tables
    }

    /// The tables without those that take the most room to describe, an
    /// eighth of it at least, or `None` where none is left. One at a time
    /// would take too long with thousands of small ones.
    pub fn without_the_largest(mut self) -> Option<Self> {
        let sizes: Vec<usize> = self
            .tables
            .iter()
            .map(|table| table.description(self.most_description_bytes).len())
            .collect();
        let mut by_size: Vec<usize> = (0..sizes.len()).collect();
        by_size.sort_by_key(|&place| Reverse(sizes[place]));
        let to_free = sizes.iter().sum::<usize>().div_ceil(8);
        let mut freed = 0;
        let left_out: HashSet<usize> = by_size
            .into_iter()
            .take_while(|&place| {
                let is_needed = freed < to_free;
                freed += sizes[place];
                is_needed
            })
            .collect();
        let mut place = 0;
        self.tables.retain(|_| {
            place += 1;
            !left_out.contains(&(place - 1))
        });
        (!self.tables.is_empty()).then_some(self)
    }

    /// The tool that asks them.
    pub fn tool(&self) -> ConnectedTool {
        let mut description = String::from(WHAT_IT_DOES);
        let holds = |is_such: fn(ColumnKind) -> bool| {
            self.tables
                .iter()
                .flat_map(|table| &table.columns)
                .any(|column| is_such(column.read.kind))
        };
        if holds(ColumnKind::is_date) {
            description.push_str(HOW_DATES_COMPARE);
        }
        if holds(|kind| kind == ColumnKind::Whole) {
            description.push_str(HOW_WHOLE_NUMBERS_DIVIDE);
        }
        description.push_str(WHAT_IS_NOT_THERE);
        description.push_str(WHAT_THE_QUOTES_MEAN);
        for table in &self.tables {
            description.push_str(&table.description(self.most_description_bytes));
        }
        ConnectedTool {
            name: QUERY_TABLE_TOOL.to_string(),
            description,
            parameters: json!({
                "type": "object",
                "properties": {
                    "sql": { "type": "string", "description": "The SELECT statement" }
                },
                "required": ["sql"],
                "additionalProperties": false
            }),
        }
    }

    pub fn call(&self, arguments: &Value, limits: &CallLimits) -> Result<CallResult, CallError> {
        let tables = self.tables.iter().map(Table::to_read).collect();
        call_reader(
            &self.reader,
            ReaderSource::Tables(tables),
            (QUERY_TABLE_TOOL, arguments),
            limits,
        )
    }

    /// The tables a row of totals was left out of.
    pub fn without_their_totals(&self) -> Vec<String> {
        self.tables
            .iter()
            .filter(|table| table.last_row == LastRow::Total)
            .map(|table| table.name.clone())
            .collect()
    }

    /// Which table to write, where a failed statement names none that is
    /// there, such as `FROM table`.
    pub fn table_to_write(&self, arguments: &Value) -> Option<String> {
        let statement = arguments["sql"].as_str().unwrap_or_default().to_lowercase();
        let words: HashSet<&str> = statement
            .split(|letter: char| !letter.is_alphanumeric() && letter != '_')
            .collect();
        if self
            .tables
            .iter()
            .any(|table| words.contains(table.name.as_str()))
        {
            return None;
        }
        Some(match self.tables.as_slice() {
            [table] => format!("The table's name is {0}: write FROM {0}. ", table.name),
            _ => String::from("Write FROM with the name of one of the tables below. "),
        })
    }

    /// Which name to write for each heading a failed statement used as it
    /// stands in the table, such as `In stock` where the column is `in_stock`.
    pub fn headings_used_as_names(&self, arguments: &Value) -> Option<String> {
        let statement = arguments["sql"].as_str().unwrap_or_default().to_lowercase();
        let mut told = String::new();
        for column in self.tables.iter().flat_map(|table| &table.columns) {
            let is_one_word = column
                .written
                .chars()
                .all(|letter| letter.is_alphanumeric() || letter == '_');
            if is_one_word
                || !column.shows_text()
                || !statement.contains(&column.written.to_lowercase())
            {
                continue;
            }
            let one = format!("Write {} for {}. ", column.name, in_quotes(&column.written));
            if told.contains(&one) {
                continue;
            }
            if told.len() + one.len() > MOST_HEADINGS_BYTES {
                break;
            }
            told.push_str(&one);
        }
        (!told.is_empty()).then_some(told)
    }

    /// The names a statement can use, for a model whose statement failed:
    /// those of the tables it named come first.
    pub fn names_for(&self, arguments: &Value) -> String {
        let statement = arguments["sql"].as_str().unwrap_or_default().to_lowercase();
        let mut tables: Vec<&Table> = self.tables.iter().collect();
        tables.sort_by_key(|table| !statement.contains(&table.name));
        let names: Vec<String> = tables.into_iter().map(Table::names).collect();
        let names = names.join("; ");
        if names.len() <= MOST_NAMES_BYTES {
            return format!("There is {names}.");
        }
        let shown = cut_to(&names, MOST_NAMES_BYTES);
        let whole_names = shown.rsplit_once(", ").map_or(shown, |(before, _)| before);
        format!("There is {whole_names} and more.")
    }
}

#[cfg(test)]
#[path = "conversation_tables_tests.rs"]
mod tests;
