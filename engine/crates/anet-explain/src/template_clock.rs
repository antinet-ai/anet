//! The time a conversation is rendered with, one for every rendering of a
//! request and the same in both template engines (specs/0176, RDO-6).

use std::collections::BTreeSet;
use std::fmt::Write;
use std::sync::{Arc, Mutex, PoisonError};

use chrono::{DateTime, Local};

/// A time as chat templates read it, to the second and in the machine's
/// time zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderingTime {
    seconds: i64,
}

impl RenderingTime {
    pub fn now() -> Self {
        Self::from_seconds(Local::now().timestamp())
    }

    pub const fn from_seconds(seconds: i64) -> Self {
        Self { seconds }
    }

    /// The seconds since 1970.
    pub fn seconds(self) -> i64 {
        self.seconds
    }

    /// `None` where the time or `format` cannot be written.
    pub(crate) fn written_as(self, format: &str) -> Option<String> {
        let time: DateTime<Local> = DateTime::from_timestamp(self.seconds, 0)?.into();
        let mut text = String::new();
        write!(text, "{}", time.format(format)).ok()?;
        Some(text)
    }
}

/// Gives a time to the renderings of one request and remembers the formats
/// their template read it in.
#[derive(Debug, Clone)]
pub struct TemplateClock {
    time: RenderingTime,
    formats_read: Arc<Mutex<BTreeSet<String>>>,
}

impl TemplateClock {
    pub fn at(time: RenderingTime) -> Self {
        Self {
            time,
            formats_read: Arc::default(),
        }
    }

    pub fn time(&self) -> RenderingTime {
        self.time
    }

    /// The time in `format`, for a template that asks for it.
    pub(crate) fn read(&self, format: &str) -> Option<String> {
        self.note_read(format.to_string());
        self.time.written_as(format)
    }

    pub(crate) fn note_read(&self, format: String) {
        self.formats_read
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(format);
    }

    /// Whether the template read the time at all.
    pub(crate) fn was_read(&self) -> bool {
        !self
            .formats_read
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }

    /// Whether the template would write the same with `one` as with
    /// `other`. A format only the runtime's template engine can write
    /// counts as different at every second.
    pub(crate) fn reads_the_same(&self, one: RenderingTime, other: RenderingTime) -> bool {
        self.formats_read
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .all(
                |format| match (one.written_as(format), other.written_as(format)) {
                    (Some(one), Some(other)) => one == other,
                    _ => one == other,
                },
            )
    }
}

#[cfg(test)]
#[path = "template_clock_tests.rs"]
mod tests;
