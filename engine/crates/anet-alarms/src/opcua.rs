//! Filling a record from an OPC UA Part 9 condition snapshot (ALM-5), the
//! form most vendors expose alarms in.

use crate::errors::SnapshotError;
use crate::priority::PriorityBands;
use crate::record::{AlarmId, AlarmRecord, AlarmState, Observed, ShelvingKind};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShelvingSnapshot {
    Unshelved,
    OneShot,
    Timed { until: DateTime<Utc> },
}

/// The Part 9 variables of one condition, as read from the server. Optional
/// variables the server does not expose are `None` or false.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConditionSnapshot {
    pub source: String,
    pub condition_name: String,
    pub branch_id: Option<String>,
    pub enabled: bool,
    pub active: bool,
    pub acknowledged: bool,
    pub confirmed: Option<bool>,
    pub suppressed: bool,
    pub out_of_service: bool,
    pub shelving: ShelvingSnapshot,
    pub latched: Option<bool>,
    pub retain: bool,
    pub severity: u16,
    pub event_time: DateTime<Utc>,
    pub message: String,
}

/// The ISA-18.2 state the Part 9 flags describe, by the mapping of
/// specs/0008.
pub fn state_from_snapshot(snapshot: &ConditionSnapshot) -> Result<AlarmState, SnapshotError> {
    if !snapshot.enabled {
        return Err(SnapshotError::Disabled);
    }
    if snapshot.severity == 0 || snapshot.severity > 1000 {
        return Err(SnapshotError::SeverityOutOfRange(snapshot.severity));
    }
    if snapshot.latched == Some(true) && !snapshot.active && !snapshot.retain {
        return Err(SnapshotError::InconsistentFlags(
            "a latched alarm that has cleared must be retained until it is reset",
        ));
    }
    let state = if snapshot.out_of_service {
        AlarmState::OutOfService
    } else if snapshot.suppressed {
        AlarmState::SuppressedByDesign
    } else if snapshot.shelving != ShelvingSnapshot::Unshelved {
        AlarmState::Shelved
    } else if snapshot.latched == Some(true) && !snapshot.active {
        if snapshot.acknowledged {
            AlarmState::LatchedAcknowledged
        } else {
            AlarmState::LatchedUnacknowledged
        }
    } else if snapshot.active {
        if snapshot.acknowledged {
            AlarmState::Acknowledged
        } else {
            AlarmState::Unacknowledged
        }
    } else if !snapshot.acknowledged && snapshot.retain {
        AlarmState::ReturnToNormalUnacknowledged
    } else {
        AlarmState::Normal
    };
    Ok(state)
}

pub fn record_from_snapshot(
    snapshot: &ConditionSnapshot,
    bands: &PriorityBands,
    keep_cleared_while_suppressed: bool,
) -> Result<AlarmRecord, SnapshotError> {
    let state = state_from_snapshot(snapshot)?;
    let priority = bands.priority_for(snapshot.severity)?;
    let shelving = match snapshot.shelving {
        ShelvingSnapshot::Unshelved => None,
        ShelvingSnapshot::OneShot => Some(ShelvingKind::OneShot),
        ShelvingSnapshot::Timed { until }
            if state == AlarmState::Shelved && until <= snapshot.event_time =>
        {
            return Err(SnapshotError::ShelvingEnded {
                until,
                event_time: snapshot.event_time,
            });
        }
        ShelvingSnapshot::Timed { until } => Some(ShelvingKind::Timed { until }),
    };
    Ok(AlarmRecord::observed(
        AlarmId {
            source: snapshot.source.clone(),
            condition_name: snapshot.condition_name.clone(),
            branch_id: snapshot.branch_id.clone(),
        },
        priority,
        Observed {
            state,
            condition_active: snapshot.active,
            acknowledged: snapshot.acknowledged,
            shelving: if state == AlarmState::Shelved {
                shelving
            } else {
                None
            },
            latching: snapshot.latched.is_some(),
        },
        keep_cleared_while_suppressed,
        snapshot.event_time,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::priority::Priority;
    use crate::record::{AlarmEvent, SuppressionKind};
    use chrono::TimeZone;

    fn snapshot() -> ConditionSnapshot {
        ConditionSnapshot {
            source: "PT-205".to_string(),
            condition_name: "HighPressure".to_string(),
            branch_id: None,
            enabled: true,
            active: false,
            acknowledged: true,
            confirmed: None,
            suppressed: false,
            out_of_service: false,
            shelving: ShelvingSnapshot::Unshelved,
            latched: None,
            retain: false,
            severity: 700,
            event_time: Utc.with_ymd_and_hms(2026, 11, 3, 9, 0, 0).unwrap(),
            message: "Pressure high".to_string(),
        }
    }

    /// ALM-5: every state from its flags.
    #[test]
    fn flags_map_to_every_state() {
        type Change = Box<dyn Fn(&mut ConditionSnapshot)>;
        let cases: [(&str, Change, AlarmState); 9] = [
            ("normal", Box::new(|_| {}), AlarmState::Normal),
            (
                "unacknowledged",
                Box::new(|s| {
                    s.active = true;
                    s.acknowledged = false;
                    s.retain = true;
                }),
                AlarmState::Unacknowledged,
            ),
            (
                "acknowledged",
                Box::new(|s| {
                    s.active = true;
                    s.retain = true;
                }),
                AlarmState::Acknowledged,
            ),
            (
                "return to normal unacknowledged",
                Box::new(|s| {
                    s.acknowledged = false;
                    s.retain = true;
                }),
                AlarmState::ReturnToNormalUnacknowledged,
            ),
            (
                "latched unacknowledged",
                Box::new(|s| {
                    s.latched = Some(true);
                    s.acknowledged = false;
                    s.retain = true;
                }),
                AlarmState::LatchedUnacknowledged,
            ),
            (
                "latched acknowledged",
                Box::new(|s| {
                    s.latched = Some(true);
                    s.retain = true;
                }),
                AlarmState::LatchedAcknowledged,
            ),
            (
                "shelved",
                Box::new(|s| {
                    s.active = true;
                    s.shelving = ShelvingSnapshot::OneShot;
                }),
                AlarmState::Shelved,
            ),
            (
                "suppressed by design",
                Box::new(|s| {
                    s.suppressed = true;
                    s.shelving = ShelvingSnapshot::OneShot;
                }),
                AlarmState::SuppressedByDesign,
            ),
            (
                "out of service",
                Box::new(|s| {
                    s.out_of_service = true;
                    s.suppressed = true;
                }),
                AlarmState::OutOfService,
            ),
        ];
        let bands = PriorityBands::new(401, 601, 801, None).unwrap();
        for (name, change, expected) in cases {
            let mut snapshot = snapshot();
            change(&mut snapshot);
            assert_eq!(state_from_snapshot(&snapshot), Ok(expected), "{name}");
            let record = record_from_snapshot(&snapshot, &bands, true)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(record.state(), expected, "{name}");
            assert_eq!(record.priority(), Priority::Medium);
            assert_eq!(record.is_active(), snapshot.active, "{name}");
            assert_eq!(record.history().len(), 1);
            assert_eq!(record.history()[0].event, AlarmEvent::Observed);
            assert_eq!(record.last_transition(), snapshot.event_time);
        }
        // An alarm that was active when it was latched is simply active.
        let mut active_latched = snapshot();
        active_latched.active = true;
        active_latched.acknowledged = false;
        active_latched.latched = Some(true);
        active_latched.retain = true;
        assert_eq!(
            state_from_snapshot(&active_latched),
            Ok(AlarmState::Unacknowledged)
        );
        let record = record_from_snapshot(&active_latched, &bands, true).unwrap();
        assert!(record.is_latching());
    }

    /// specs/0144, LCF-13: a cleared, unacknowledged condition the server no
    /// longer retains is Normal, and its record is acknowledged as Normal
    /// says.
    #[test]
    fn a_snapshot_never_builds_normal_unacknowledged() {
        let mut not_retained = snapshot();
        not_retained.acknowledged = false;
        not_retained.retain = false;
        let bands = PriorityBands::new(401, 601, 801, None).unwrap();
        let record = record_from_snapshot(&not_retained, &bands, true).unwrap();
        assert_eq!(record.state(), AlarmState::Normal);
        assert!(record.is_acknowledged());
    }

    /// specs/0144, LCF-13: a timed shelving that ended by the snapshot's own
    /// time is refused, not built as shelved.
    #[test]
    fn a_snapshot_shelved_past_its_end_is_refused() {
        let bands = PriorityBands::new(401, 601, 801, None).unwrap();
        let mut ended = snapshot();
        ended.active = true;
        ended.shelving = ShelvingSnapshot::Timed {
            until: ended.event_time,
        };
        assert_eq!(
            record_from_snapshot(&ended, &bands, true),
            Err(SnapshotError::ShelvingEnded {
                until: ended.event_time,
                event_time: ended.event_time
            })
        );
    }

    /// ALM-5: the refusals, and the record carries the shelving.
    #[test]
    fn disabled_out_of_range_and_inconsistent_snapshots_are_refused() {
        let mut disabled = snapshot();
        disabled.enabled = false;
        assert_eq!(state_from_snapshot(&disabled), Err(SnapshotError::Disabled));

        for severity in [0, 1001] {
            let mut out_of_range = snapshot();
            out_of_range.severity = severity;
            assert_eq!(
                state_from_snapshot(&out_of_range),
                Err(SnapshotError::SeverityOutOfRange(severity))
            );
        }

        let mut latched_not_retained = snapshot();
        latched_not_retained.latched = Some(true);
        latched_not_retained.acknowledged = false;
        latched_not_retained.retain = false;
        assert!(matches!(
            state_from_snapshot(&latched_not_retained),
            Err(SnapshotError::InconsistentFlags(_))
        ));

        let bands = PriorityBands::new(401, 601, 801, None).unwrap();
        let mut below = snapshot();
        below.severity = 100;
        assert!(matches!(
            record_from_snapshot(&below, &bands, true),
            Err(SnapshotError::Priority(_))
        ));

        let until = Utc.with_ymd_and_hms(2026, 11, 3, 12, 0, 0).unwrap();
        let mut timed = snapshot();
        timed.active = true;
        timed.shelving = ShelvingSnapshot::Timed { until };
        let record = record_from_snapshot(&timed, &bands, true).unwrap();
        assert_eq!(record.suppression(), Some(SuppressionKind::Shelved));
        assert_eq!(record.shelving(), Some(ShelvingKind::Timed { until }));
    }
}
