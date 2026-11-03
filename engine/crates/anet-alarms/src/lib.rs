//! Alarm records in the vocabulary of ISA-18.2 and IEC 62682, filled from
//! OPC UA Part 9 conditions, and the alarm load of each operator
//! (specs/0008). The crate holds no clock and offers no way to remove an
//! alarm or a transition: an alarm is only ever ranked and explained, never
//! hidden.
//!
//! The history of a record is read-only; nothing in the crate removes a
//! transition or a record (ALM-4):
//!
//! ```compile_fail
//! use anet_alarms::{AlarmId, AlarmRecord, Priority};
//! use chrono::{TimeZone, Utc};
//! let record = AlarmRecord::new(
//!     AlarmId { source: "TIC-101".into(), condition_name: "High".into(), branch_id: None },
//!     Priority::High,
//!     false,
//!     true,
//!     Utc.with_ymd_and_hms(2026, 11, 3, 10, 0, 0).unwrap(),
//! );
//! record.history().clear();
//! ```

pub mod errors;
pub mod load;
pub mod opcua;
pub mod priority;
pub mod record;

pub use errors::{PriorityError, SnapshotError, TransitionError};
pub use load::{AlarmLoad, FLOOD_THRESHOLD, LoadReport, PERIOD};
pub use opcua::{ConditionSnapshot, ShelvingSnapshot, record_from_snapshot, state_from_snapshot};
pub use priority::{Priority, PriorityBands};
pub use record::{
    Actor, AlarmEvent, AlarmId, AlarmRecord, AlarmState, OperatorId, ShelvingKind, SuppressionKind,
    Transition,
};
