use crate::record::{AlarmEvent, AlarmState};
use chrono::{DateTime, Utc};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TransitionError {
    #[error("ISA-18.2 defines no transition for {event:?} from the {state:?} state")]
    NotDefined {
        state: AlarmState,
        event: AlarmEvent,
    },
    #[error("The event at {time} is earlier than the record's last transition at {last}")]
    EarlierThanLast {
        last: DateTime<Utc>,
        time: DateTime<Utc>,
    },
    #[error(
        "A timed shelving ending at {until} cannot start at {time}, which is not before its end"
    )]
    ShelvingEndsBeforeIt {
        until: DateTime<Utc>,
        time: DateTime<Utc>,
    },
    #[error("The timed shelving ends at {until}, so it cannot expire at {time}")]
    ShelvingNotEnded {
        until: DateTime<Utc>,
        time: DateTime<Utc>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SnapshotError {
    #[error("The condition is disabled, so it reports no alarm state")]
    Disabled,
    #[error("Severity {0} is outside the OPC UA range of 1 to 1000")]
    SeverityOutOfRange(u16),
    #[error("The condition's flags fit no ISA-18.2 state: {0}")]
    InconsistentFlags(&'static str),
    #[error(
        "The condition is reported shelved until {until}, which is not after the event's time {event_time}"
    )]
    ShelvingEnded {
        until: DateTime<Utc>,
        event_time: DateTime<Utc>,
    },
    #[error(transparent)]
    Priority(#[from] PriorityError),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PriorityError {
    #[error("Priority bands must rise from Low to Medium to High to Highest: {0:?}")]
    BandsNotRising(Vec<u16>),
    #[error("Severity {severity} is below the lowest alarm band, which starts at {lowest}")]
    BelowLowestBand { severity: u16, lowest: u16 },
}
