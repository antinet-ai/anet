//! The alarm record and its ISA-18.2 state machine (ALM-1 to ALM-4,
//! ALM-8). Every transition is one the standard defines; anything else is
//! refused and the record is left as it was.

use crate::errors::TransitionError;
use crate::priority::Priority;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// The nine ISA-18.2 states. The three suppressed states keep the process
/// condition and the acknowledgement in the record, not in the state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AlarmState {
    Normal,
    Unacknowledged,
    Acknowledged,
    ReturnToNormalUnacknowledged,
    LatchedUnacknowledged,
    LatchedAcknowledged,
    Shelved,
    SuppressedByDesign,
    OutOfService,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SuppressionKind {
    Shelved,
    SuppressedByDesign,
    OutOfService,
}

impl AlarmState {
    pub const ALL: [AlarmState; 9] = [
        AlarmState::Normal,
        AlarmState::Unacknowledged,
        AlarmState::Acknowledged,
        AlarmState::ReturnToNormalUnacknowledged,
        AlarmState::LatchedUnacknowledged,
        AlarmState::LatchedAcknowledged,
        AlarmState::Shelved,
        AlarmState::SuppressedByDesign,
        AlarmState::OutOfService,
    ];

    pub fn suppression(self) -> Option<SuppressionKind> {
        match self {
            Self::Shelved => Some(SuppressionKind::Shelved),
            Self::SuppressedByDesign => Some(SuppressionKind::SuppressedByDesign),
            Self::OutOfService => Some(SuppressionKind::OutOfService),
            _ => None,
        }
    }

    pub fn is_suppressed(self) -> bool {
        self.suppression().is_some()
    }

    /// Whether the state itself says the alarm is in alarm (the condition
    /// active). Suppressed states say nothing; the record's condition does.
    pub fn in_alarm(self) -> Option<bool> {
        match self {
            Self::Unacknowledged | Self::Acknowledged => Some(true),
            Self::Normal
            | Self::ReturnToNormalUnacknowledged
            | Self::LatchedUnacknowledged
            | Self::LatchedAcknowledged => Some(false),
            Self::Shelved | Self::SuppressedByDesign | Self::OutOfService => None,
        }
    }

    /// Whether the state itself says the alarm is acknowledged. Suppressed
    /// states say nothing; the record remembers.
    pub fn acknowledged(self) -> Option<bool> {
        match self {
            Self::Normal | Self::Acknowledged | Self::LatchedAcknowledged => Some(true),
            Self::Unacknowledged
            | Self::ReturnToNormalUnacknowledged
            | Self::LatchedUnacknowledged => Some(false),
            Self::Shelved | Self::SuppressedByDesign | Self::OutOfService => None,
        }
    }

    pub fn is_latched(self) -> bool {
        matches!(
            self,
            Self::LatchedUnacknowledged | Self::LatchedAcknowledged
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShelvingKind {
    /// Ends when the condition clears (OPC UA `OneShotShelve`).
    OneShot,
    /// Ends at `until` whatever the condition does (OPC UA `TimedShelve`).
    Timed { until: DateTime<Utc> },
}

/// An opaque operator identifier. The storage spec pseudonymises it before
/// anything is written to disk; this crate only carries it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct OperatorId(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Actor {
    Operator(OperatorId),
    /// The source system or the engine, for condition changes and timers.
    System,
    Maintenance,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AlarmEvent {
    /// The record was created from an observed state (a snapshot).
    Observed,
    ConditionActive,
    ConditionCleared,
    Acknowledge,
    Shelve(ShelvingKind),
    Unshelve,
    /// A timed shelving reached its end.
    ShelvingExpired,
    SuppressByDesign,
    Unsuppress,
    RemoveFromService,
    ReturnToService,
    Reset,
}

/// Source and condition name identify an alarm; the Part 9 branch id tells
/// a kept previous state apart from the current one.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AlarmId {
    pub source: String,
    pub condition_name: String,
    pub branch_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Transition {
    pub from: Option<AlarmState>,
    pub to: AlarmState,
    pub event: AlarmEvent,
    pub time: DateTime<Utc>,
    pub actor: Actor,
}

/// What a snapshot says about an alarm beyond its identity and priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Observed {
    pub state: AlarmState,
    pub condition_active: bool,
    pub acknowledged: bool,
    pub shelving: Option<ShelvingKind>,
    pub latching: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlarmRecord {
    id: AlarmId,
    state: AlarmState,
    priority: Priority,
    /// The process condition as last reported, kept through suppression.
    condition_active: bool,
    /// Kept through suppression so the landing state can be told.
    acknowledged: bool,
    /// Whether the condition became active while suppressed, which makes
    /// the alarm new to the operator when suppression ends.
    activated_while_suppressed: bool,
    /// Whether the condition was active when suppression began, so a
    /// latching alarm that cleared underneath lands latched.
    active_when_suppressed: bool,
    /// Whether an alarm that became active and cleared while suppressed
    /// is shown as Return to Normal Unacknowledged afterwards.
    keep_cleared_while_suppressed: bool,
    latching: bool,
    shelving: Option<ShelvingKind>,
    last_transition: DateTime<Utc>,
    history: Vec<Transition>,
}

impl AlarmRecord {
    /// A record in the Normal state, created when the alarm is first
    /// configured rather than observed.
    pub fn new(
        id: AlarmId,
        priority: Priority,
        latching: bool,
        keep_cleared_while_suppressed: bool,
        created_at: DateTime<Utc>,
    ) -> Self {
        Self::observed(
            id,
            priority,
            Observed {
                state: AlarmState::Normal,
                condition_active: false,
                acknowledged: true,
                shelving: None,
                latching,
            },
            keep_cleared_while_suppressed,
            created_at,
        )
    }

    /// A record in an observed state, as a snapshot reports it.
    pub(crate) fn observed(
        id: AlarmId,
        priority: Priority,
        observed: Observed,
        keep_cleared_while_suppressed: bool,
        time: DateTime<Utc>,
    ) -> Self {
        Self {
            id,
            state: observed.state,
            priority,
            condition_active: observed.condition_active,
            acknowledged: match observed.state.acknowledged() {
                Some(acknowledged_by_state) => acknowledged_by_state,
                None => observed.acknowledged,
            },
            activated_while_suppressed: false,
            active_when_suppressed: observed.state.is_suppressed() && observed.condition_active,
            keep_cleared_while_suppressed,
            latching: observed.latching,
            shelving: observed.shelving,
            last_transition: time,
            history: vec![Transition {
                from: None,
                to: observed.state,
                event: AlarmEvent::Observed,
                time,
                actor: Actor::System,
            }],
        }
    }

    pub fn id(&self) -> &AlarmId {
        &self.id
    }

    pub fn state(&self) -> AlarmState {
        self.state
    }

    pub fn priority(&self) -> Priority {
        self.priority
    }

    /// ISA-18.2 vocabulary: active or cleared.
    pub fn is_active(&self) -> bool {
        self.condition_active
    }

    /// ISA-18.2 vocabulary: acknowledged or unacknowledged.
    pub fn is_acknowledged(&self) -> bool {
        self.acknowledged
    }

    /// ISA-18.2 vocabulary: shelved, suppressed by design or out of service.
    pub fn suppression(&self) -> Option<SuppressionKind> {
        self.state.suppression()
    }

    pub fn shelving(&self) -> Option<ShelvingKind> {
        self.shelving
    }

    pub fn is_latching(&self) -> bool {
        self.latching
    }

    pub fn last_transition(&self) -> DateTime<Utc> {
        self.last_transition
    }

    /// Every transition since the record was created, oldest first.
    pub fn history(&self) -> &[Transition] {
        &self.history
    }

    /// A stable reference to one transition for a decision record
    /// (specs/0011, PIP-7): `<source>/<condition name>[@<branch>]#<index>`,
    /// or `None` past the history.
    pub fn transition_reference(&self, index: usize) -> Option<String> {
        if index >= self.history.len() {
            return None;
        }
        let branch = self
            .id
            .branch_id
            .as_deref()
            .map(|branch| format!("@{branch}"))
            .unwrap_or_default();
        Some(format!(
            "{}/{}{branch}#{index}",
            self.id.source, self.id.condition_name
        ))
    }

    /// Applies an event at `time` by `actor` and returns the new state, or
    /// refuses with the record unchanged (ALM-2, ALM-8).
    pub fn apply(
        &mut self,
        event: AlarmEvent,
        time: DateTime<Utc>,
        actor: Actor,
    ) -> Result<AlarmState, TransitionError> {
        if time < self.last_transition {
            return Err(TransitionError::EarlierThanLast {
                last: self.last_transition,
                time,
            });
        }
        self.check_shelving_time(event, time)?;
        let next = self.next_state(event)?;
        let from = self.state;
        self.commit(event, next);
        self.state = next;
        self.last_transition = time;
        self.history.push(Transition {
            from: Some(from),
            to: next,
            event,
            time,
            actor,
        });
        Ok(next)
    }

    /// A timed shelving must end after the event that starts it and may
    /// expire only once its end is reached, both by the event's own time.
    fn check_shelving_time(
        &self,
        event: AlarmEvent,
        time: DateTime<Utc>,
    ) -> Result<(), TransitionError> {
        match (event, self.shelving) {
            (AlarmEvent::Shelve(ShelvingKind::Timed { until }), _) if until <= time => {
                Err(TransitionError::ShelvingEndsBeforeIt { until, time })
            }
            (AlarmEvent::ShelvingExpired, Some(ShelvingKind::Timed { until }))
                if self.state == AlarmState::Shelved && time < until =>
            {
                Err(TransitionError::ShelvingNotEnded { until, time })
            }
            _ => Ok(()),
        }
    }

    /// The transition table of specs/0008. A suppressed state records the
    /// condition without leaving, except a one-shot shelving, which ends
    /// when the condition clears.
    fn next_state(&self, event: AlarmEvent) -> Result<AlarmState, TransitionError> {
        use AlarmEvent as E;
        use AlarmState as S;
        let refused = || TransitionError::NotDefined {
            state: self.state,
            event,
        };
        let suppressed_entry = |event: AlarmEvent| match event {
            E::Shelve(_) => Some(S::Shelved),
            E::SuppressByDesign => Some(S::SuppressedByDesign),
            E::RemoveFromService => Some(S::OutOfService),
            _ => None,
        };
        let next = match (self.state, event) {
            (S::Normal, E::ConditionActive) => S::Unacknowledged,
            (S::Normal, E::ConditionCleared) => S::Normal,
            (S::Unacknowledged, E::Acknowledge) => S::Acknowledged,
            (S::Unacknowledged, E::ConditionCleared) => self.cleared_state(false),
            (S::Unacknowledged, E::ConditionActive) => S::Unacknowledged,
            (S::Acknowledged, E::ConditionCleared) => self.cleared_state(true),
            (S::Acknowledged, E::ConditionActive) => S::Acknowledged,
            (S::ReturnToNormalUnacknowledged, E::Acknowledge) => S::Normal,
            (S::ReturnToNormalUnacknowledged, E::ConditionActive) => S::Unacknowledged,
            (S::ReturnToNormalUnacknowledged, E::ConditionCleared) => {
                S::ReturnToNormalUnacknowledged
            }
            (S::LatchedUnacknowledged, E::Acknowledge) => S::LatchedAcknowledged,
            (S::LatchedUnacknowledged, E::ConditionActive) => S::Unacknowledged,
            (S::LatchedUnacknowledged, E::Reset) => S::ReturnToNormalUnacknowledged,
            (S::LatchedAcknowledged, E::Reset) => S::Normal,
            (S::LatchedAcknowledged, E::ConditionActive) => S::Unacknowledged,
            (S::Shelved, E::Unshelve) => self.landing_state(),
            (S::Shelved, E::ShelvingExpired) => match self.shelving {
                Some(ShelvingKind::Timed { .. }) => self.landing_state(),
                _ => return Err(refused()),
            },
            (S::Shelved, E::ConditionCleared) => match self.shelving {
                Some(ShelvingKind::OneShot) => self.landing_state_after_clearing(),
                _ => S::Shelved,
            },
            (S::SuppressedByDesign, E::Unsuppress) | (S::OutOfService, E::ReturnToService) => {
                self.landing_state()
            }
            (S::Shelved | S::SuppressedByDesign | S::OutOfService, E::ConditionActive) => {
                self.state
            }
            (S::SuppressedByDesign | S::OutOfService, E::ConditionCleared) => self.state,
            (
                S::Normal | S::Unacknowledged | S::Acknowledged | S::ReturnToNormalUnacknowledged,
                E::Shelve(_) | E::SuppressByDesign | E::RemoveFromService,
            ) => suppressed_entry(event).ok_or_else(refused)?,
            _ => return Err(refused()),
        };
        Ok(next)
    }

    fn cleared_state(&self, acknowledged: bool) -> AlarmState {
        match (self.latching, acknowledged) {
            (true, false) => AlarmState::LatchedUnacknowledged,
            (true, true) => AlarmState::LatchedAcknowledged,
            (false, false) => AlarmState::ReturnToNormalUnacknowledged,
            (false, true) => AlarmState::Normal,
        }
    }

    /// Where a suppressed alarm lands when suppression ends (ALM-3).
    fn landing_state(&self) -> AlarmState {
        self.landing_for(self.condition_active)
    }

    fn landing_state_after_clearing(&self) -> AlarmState {
        self.landing_for(false)
    }

    /// A cleared alarm lands as the clearing would have left it unsuppressed:
    /// a latching alarm that was in alarm during the suppression lands
    /// latched, acknowledged only if the operator acknowledged it while it
    /// was active and it did not become active again unseen.
    fn landing_for(&self, active: bool) -> AlarmState {
        if active {
            return if self.acknowledged && !self.activated_while_suppressed {
                AlarmState::Acknowledged
            } else {
                AlarmState::Unacknowledged
            };
        }
        let new_to_operator = self.activated_while_suppressed && self.keep_cleared_while_suppressed;
        let in_alarm_during_suppression =
            self.active_when_suppressed || self.activated_while_suppressed;
        if !self.acknowledged || new_to_operator {
            if self.latching && in_alarm_during_suppression {
                AlarmState::LatchedUnacknowledged
            } else {
                AlarmState::ReturnToNormalUnacknowledged
            }
        } else if self.latching && self.active_when_suppressed {
            AlarmState::LatchedAcknowledged
        } else {
            AlarmState::Normal
        }
    }

    /// Updates the condition, acknowledgement and shelving the record keeps
    /// alongside the state, for a transition already found valid.
    fn commit(&mut self, event: AlarmEvent, next: AlarmState) {
        match event {
            AlarmEvent::ConditionActive => {
                let was_active = self.condition_active;
                self.condition_active = true;
                // A repeated activation of a condition already active is no
                // new alarm, so it keeps the acknowledgement.
                if self.state.is_suppressed() {
                    if !was_active {
                        self.activated_while_suppressed = true;
                    }
                } else if next == AlarmState::Unacknowledged {
                    self.acknowledged = false;
                }
            }
            AlarmEvent::ConditionCleared => self.condition_active = false,
            AlarmEvent::Acknowledge => self.acknowledged = true,
            AlarmEvent::Shelve(kind) => self.shelving = Some(kind),
            AlarmEvent::Reset => self.acknowledged = next == AlarmState::Normal,
            AlarmEvent::Observed
            | AlarmEvent::Unshelve
            | AlarmEvent::ShelvingExpired
            | AlarmEvent::SuppressByDesign
            | AlarmEvent::Unsuppress
            | AlarmEvent::RemoveFromService
            | AlarmEvent::ReturnToService => {}
        }
        if next.is_suppressed() && !self.state.is_suppressed() {
            self.active_when_suppressed = self.condition_active;
        }
        if !next.is_suppressed() {
            self.shelving = None;
            if self.state.is_suppressed() {
                self.activated_while_suppressed = false;
                self.active_when_suppressed = false;
            }
            if let Some(acknowledged) = next.acknowledged() {
                self.acknowledged = acknowledged;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn at(minute: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 11, 3, 10, minute, 0).unwrap()
    }

    fn operator() -> Actor {
        Actor::Operator(OperatorId("op-1".to_string()))
    }

    fn id() -> AlarmId {
        AlarmId {
            source: "TIC-101".to_string(),
            condition_name: "HighTemperature".to_string(),
            branch_id: None,
        }
    }

    fn record(latching: bool) -> AlarmRecord {
        AlarmRecord::new(id(), Priority::High, latching, true, at(0))
    }

    /// Drives a fresh record into a state through defined transitions.
    fn in_state(state: AlarmState, latching: bool) -> AlarmRecord {
        let mut record = record(latching);
        let steps: &[AlarmEvent] = match state {
            AlarmState::Normal => &[],
            AlarmState::Unacknowledged => &[AlarmEvent::ConditionActive],
            AlarmState::Acknowledged => &[AlarmEvent::ConditionActive, AlarmEvent::Acknowledge],
            AlarmState::ReturnToNormalUnacknowledged => {
                &[AlarmEvent::ConditionActive, AlarmEvent::ConditionCleared]
            }
            AlarmState::LatchedUnacknowledged => {
                &[AlarmEvent::ConditionActive, AlarmEvent::ConditionCleared]
            }
            AlarmState::LatchedAcknowledged => &[
                AlarmEvent::ConditionActive,
                AlarmEvent::Acknowledge,
                AlarmEvent::ConditionCleared,
            ],
            AlarmState::Shelved => &[
                AlarmEvent::ConditionActive,
                AlarmEvent::Shelve(ShelvingKind::OneShot),
            ],
            AlarmState::SuppressedByDesign => &[AlarmEvent::SuppressByDesign],
            AlarmState::OutOfService => &[AlarmEvent::RemoveFromService],
        };
        for (index, event) in steps.iter().enumerate() {
            record
                .apply(*event, at(index as u32 + 1), operator())
                .unwrap_or_else(|error| panic!("{state:?} via {event:?}: {error}"));
        }
        assert_eq!(record.state(), state, "setup for {state:?}");
        record
    }

    /// ALM-1: every state exposes the vocabulary.
    #[test]
    fn every_state_has_its_vocabulary() {
        for state in AlarmState::ALL {
            let latching = state.is_latched();
            let record = in_state(state, latching);
            match state {
                AlarmState::Normal => {
                    assert!(!record.is_active() && record.is_acknowledged());
                }
                AlarmState::Unacknowledged => {
                    assert!(record.is_active() && !record.is_acknowledged());
                }
                AlarmState::Acknowledged => {
                    assert!(record.is_active() && record.is_acknowledged());
                }
                AlarmState::ReturnToNormalUnacknowledged | AlarmState::LatchedUnacknowledged => {
                    assert!(!record.is_active() && !record.is_acknowledged());
                }
                AlarmState::LatchedAcknowledged => {
                    assert!(!record.is_active() && record.is_acknowledged());
                }
                AlarmState::Shelved => {
                    assert_eq!(record.suppression(), Some(SuppressionKind::Shelved));
                    assert_eq!(record.shelving(), Some(ShelvingKind::OneShot));
                }
                AlarmState::SuppressedByDesign => {
                    assert_eq!(
                        record.suppression(),
                        Some(SuppressionKind::SuppressedByDesign)
                    );
                }
                AlarmState::OutOfService => {
                    assert_eq!(record.suppression(), Some(SuppressionKind::OutOfService));
                }
            }
            assert_eq!(record.suppression().is_some(), state.is_suppressed());
        }
    }

    /// ALM-2: the whole transition table, every event against every state.
    #[test]
    fn every_event_follows_the_table_or_is_refused() {
        use AlarmEvent as E;
        use AlarmState as S;
        let shelve = E::Shelve(ShelvingKind::OneShot);
        let events = [
            E::ConditionActive,
            E::ConditionCleared,
            E::Acknowledge,
            shelve,
            E::Unshelve,
            E::ShelvingExpired,
            E::SuppressByDesign,
            E::Unsuppress,
            E::RemoveFromService,
            E::ReturnToService,
            E::Reset,
            E::Observed,
        ];
        // (state, latching) -> expected next state per event, None for a refusal.
        let table: Vec<(S, bool, Vec<Option<S>>)> = vec![
            (
                S::Normal,
                false,
                vec![
                    Some(S::Unacknowledged),
                    Some(S::Normal),
                    None,
                    Some(S::Shelved),
                    None,
                    None,
                    Some(S::SuppressedByDesign),
                    None,
                    Some(S::OutOfService),
                    None,
                    None,
                    None,
                ],
            ),
            (
                S::Unacknowledged,
                false,
                vec![
                    Some(S::Unacknowledged),
                    Some(S::ReturnToNormalUnacknowledged),
                    Some(S::Acknowledged),
                    Some(S::Shelved),
                    None,
                    None,
                    Some(S::SuppressedByDesign),
                    None,
                    Some(S::OutOfService),
                    None,
                    None,
                    None,
                ],
            ),
            (
                S::Unacknowledged,
                true,
                vec![
                    Some(S::Unacknowledged),
                    Some(S::LatchedUnacknowledged),
                    Some(S::Acknowledged),
                    Some(S::Shelved),
                    None,
                    None,
                    Some(S::SuppressedByDesign),
                    None,
                    Some(S::OutOfService),
                    None,
                    None,
                    None,
                ],
            ),
            (
                S::Acknowledged,
                false,
                vec![
                    Some(S::Acknowledged),
                    Some(S::Normal),
                    None,
                    Some(S::Shelved),
                    None,
                    None,
                    Some(S::SuppressedByDesign),
                    None,
                    Some(S::OutOfService),
                    None,
                    None,
                    None,
                ],
            ),
            (
                S::Acknowledged,
                true,
                vec![
                    Some(S::Acknowledged),
                    Some(S::LatchedAcknowledged),
                    None,
                    Some(S::Shelved),
                    None,
                    None,
                    Some(S::SuppressedByDesign),
                    None,
                    Some(S::OutOfService),
                    None,
                    None,
                    None,
                ],
            ),
            (
                S::ReturnToNormalUnacknowledged,
                false,
                vec![
                    Some(S::Unacknowledged),
                    Some(S::ReturnToNormalUnacknowledged),
                    Some(S::Normal),
                    Some(S::Shelved),
                    None,
                    None,
                    Some(S::SuppressedByDesign),
                    None,
                    Some(S::OutOfService),
                    None,
                    None,
                    None,
                ],
            ),
            (
                S::LatchedUnacknowledged,
                true,
                vec![
                    Some(S::Unacknowledged),
                    None,
                    Some(S::LatchedAcknowledged),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(S::ReturnToNormalUnacknowledged),
                    None,
                ],
            ),
            (
                S::LatchedAcknowledged,
                true,
                vec![
                    Some(S::Unacknowledged),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(S::Normal),
                    None,
                ],
            ),
            // Shelved one-shot while active and unacknowledged: clearing ends the shelving.
            (
                S::Shelved,
                false,
                vec![
                    Some(S::Shelved),
                    Some(S::ReturnToNormalUnacknowledged),
                    None,
                    None,
                    Some(S::Unacknowledged),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
            ),
            (
                S::SuppressedByDesign,
                false,
                vec![
                    Some(S::SuppressedByDesign),
                    Some(S::SuppressedByDesign),
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(S::Normal),
                    None,
                    None,
                    None,
                    None,
                ],
            ),
            (
                S::OutOfService,
                false,
                vec![
                    Some(S::OutOfService),
                    Some(S::OutOfService),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(S::Normal),
                    None,
                    None,
                ],
            ),
        ];
        for (state, latching, expected) in table {
            assert_eq!(expected.len(), events.len());
            for (event, expected_next) in events.iter().zip(expected) {
                let mut record = in_state(state, latching);
                let before = record.clone();
                let result = record.apply(*event, at(30), operator());
                match expected_next {
                    Some(next) => {
                        assert_eq!(result, Ok(next), "{state:?} latching={latching} {event:?}");
                        assert_eq!(record.state(), next);
                        assert_eq!(record.history().last().unwrap().event, *event);
                    }
                    None => {
                        assert_eq!(
                            result,
                            Err(TransitionError::NotDefined {
                                state,
                                event: *event
                            }),
                            "{state:?} latching={latching} {event:?}"
                        );
                        assert_eq!(record, before, "a refusal changed the record");
                    }
                }
            }
        }
    }

    /// ALM-3: suppression ends where the process condition says.
    #[test]
    fn suppression_lands_on_the_state_the_condition_dictates() {
        // Active and acknowledged before shelving, unchanged underneath.
        let mut record = in_state(AlarmState::Acknowledged, false);
        record
            .apply(
                AlarmEvent::Shelve(ShelvingKind::Timed { until: at(20) }),
                at(5),
                operator(),
            )
            .unwrap();
        assert_eq!(
            record
                .apply(AlarmEvent::ShelvingExpired, at(20), Actor::System)
                .unwrap(),
            AlarmState::Acknowledged
        );

        // Became active while suppressed by design: new to the operator.
        let mut record = in_state(AlarmState::SuppressedByDesign, false);
        record
            .apply(AlarmEvent::ConditionActive, at(5), Actor::System)
            .unwrap();
        assert_eq!(record.state(), AlarmState::SuppressedByDesign);
        assert!(record.is_active());
        assert_eq!(
            record
                .apply(AlarmEvent::Unsuppress, at(6), Actor::System)
                .unwrap(),
            AlarmState::Unacknowledged
        );

        // Became active and cleared while out of service, with kept history.
        let mut record = in_state(AlarmState::OutOfService, false);
        record
            .apply(AlarmEvent::ConditionActive, at(5), Actor::System)
            .unwrap();
        record
            .apply(AlarmEvent::ConditionCleared, at(6), Actor::System)
            .unwrap();
        assert_eq!(
            record
                .apply(AlarmEvent::ReturnToService, at(7), Actor::Maintenance)
                .unwrap(),
            AlarmState::ReturnToNormalUnacknowledged
        );

        // The same without keeping cleared alarms: back to Normal.
        let mut record = AlarmRecord::new(id(), Priority::Low, false, false, at(0));
        record
            .apply(AlarmEvent::RemoveFromService, at(1), Actor::Maintenance)
            .unwrap();
        record
            .apply(AlarmEvent::ConditionActive, at(2), Actor::System)
            .unwrap();
        record
            .apply(AlarmEvent::ConditionCleared, at(3), Actor::System)
            .unwrap();
        assert_eq!(
            record
                .apply(AlarmEvent::ReturnToService, at(4), Actor::Maintenance)
                .unwrap(),
            AlarmState::Normal
        );

        // Shelved while cleared and unacknowledged: still needs acknowledging.
        let mut record = in_state(AlarmState::ReturnToNormalUnacknowledged, false);
        record
            .apply(AlarmEvent::Shelve(ShelvingKind::OneShot), at(5), operator())
            .unwrap();
        assert_eq!(
            record
                .apply(AlarmEvent::Unshelve, at(6), operator())
                .unwrap(),
            AlarmState::ReturnToNormalUnacknowledged
        );

        // A timed shelving does not expire from a one-shot one.
        let mut record = in_state(AlarmState::Shelved, false);
        assert!(matches!(
            record.apply(AlarmEvent::ShelvingExpired, at(9), Actor::System),
            Err(TransitionError::NotDefined { .. })
        ));
    }

    /// specs/0144, LCF-13: a latching alarm that was in alarm while
    /// suppressed lands latched when the suppression ends, acknowledged only
    /// when the operator acknowledged it active before it was suppressed.
    #[test]
    fn leaving_suppression_applies_latching() {
        let mut acknowledged_then_cleared = in_state(AlarmState::Acknowledged, true);
        acknowledged_then_cleared
            .apply(
                AlarmEvent::Shelve(ShelvingKind::Timed { until: at(20) }),
                at(5),
                operator(),
            )
            .unwrap();
        acknowledged_then_cleared
            .apply(AlarmEvent::ConditionCleared, at(6), Actor::System)
            .unwrap();
        assert_eq!(
            acknowledged_then_cleared
                .apply(AlarmEvent::ShelvingExpired, at(20), Actor::System)
                .unwrap(),
            AlarmState::LatchedAcknowledged
        );

        let mut unacknowledged_then_cleared = in_state(AlarmState::Unacknowledged, true);
        unacknowledged_then_cleared
            .apply(AlarmEvent::SuppressByDesign, at(5), Actor::System)
            .unwrap();
        unacknowledged_then_cleared
            .apply(AlarmEvent::ConditionCleared, at(6), Actor::System)
            .unwrap();
        assert_eq!(
            unacknowledged_then_cleared
                .apply(AlarmEvent::Unsuppress, at(7), Actor::System)
                .unwrap(),
            AlarmState::LatchedUnacknowledged
        );

        let mut active_and_cleared_unseen = in_state(AlarmState::OutOfService, true);
        active_and_cleared_unseen
            .apply(AlarmEvent::ConditionActive, at(5), Actor::System)
            .unwrap();
        active_and_cleared_unseen
            .apply(AlarmEvent::ConditionCleared, at(6), Actor::System)
            .unwrap();
        assert_eq!(
            active_and_cleared_unseen
                .apply(AlarmEvent::ReturnToService, at(7), Actor::Maintenance)
                .unwrap(),
            AlarmState::LatchedUnacknowledged
        );

        let mut one_shot_cleared = in_state(AlarmState::Unacknowledged, true);
        one_shot_cleared
            .apply(AlarmEvent::Shelve(ShelvingKind::OneShot), at(5), operator())
            .unwrap();
        assert_eq!(
            one_shot_cleared
                .apply(AlarmEvent::ConditionCleared, at(6), Actor::System)
                .unwrap(),
            AlarmState::LatchedUnacknowledged
        );

        // Reset before the suppression: nothing was in alarm underneath.
        let mut reset_before = in_state(AlarmState::LatchedUnacknowledged, true);
        reset_before
            .apply(AlarmEvent::Reset, at(5), operator())
            .unwrap();
        reset_before
            .apply(AlarmEvent::SuppressByDesign, at(6), Actor::System)
            .unwrap();
        assert_eq!(
            reset_before
                .apply(AlarmEvent::Unsuppress, at(7), Actor::System)
                .unwrap(),
            AlarmState::ReturnToNormalUnacknowledged
        );
    }

    /// specs/0144, LCF-13: a condition already active that is reported
    /// active again while suppressed is no new alarm, so the operator's
    /// acknowledgement holds when the suppression ends.
    #[test]
    fn a_repeated_activation_while_suppressed_keeps_the_acknowledgement() {
        let mut record = in_state(AlarmState::Acknowledged, false);
        record
            .apply(AlarmEvent::SuppressByDesign, at(5), Actor::System)
            .unwrap();
        record
            .apply(AlarmEvent::ConditionActive, at(6), Actor::System)
            .unwrap();
        assert_eq!(
            record
                .apply(AlarmEvent::Unsuppress, at(7), Actor::System)
                .unwrap(),
            AlarmState::Acknowledged
        );
        assert!(record.is_acknowledged());
    }

    /// specs/0144, LCF-13: a timed shelving is compared with the event's
    /// own time, both when it starts and when it expires.
    #[test]
    fn a_timed_shelving_is_compared_with_the_events_time() {
        let mut record = in_state(AlarmState::Unacknowledged, false);
        let before = record.clone();
        assert_eq!(
            record.apply(
                AlarmEvent::Shelve(ShelvingKind::Timed { until: at(5) }),
                at(5),
                operator()
            ),
            Err(TransitionError::ShelvingEndsBeforeIt {
                until: at(5),
                time: at(5)
            })
        );
        assert_eq!(record, before);
        record
            .apply(
                AlarmEvent::Shelve(ShelvingKind::Timed { until: at(20) }),
                at(5),
                operator(),
            )
            .unwrap();
        let shelved = record.clone();
        assert_eq!(
            record.apply(AlarmEvent::ShelvingExpired, at(19), Actor::System),
            Err(TransitionError::ShelvingNotEnded {
                until: at(20),
                time: at(19)
            })
        );
        assert_eq!(record, shelved);
        assert_eq!(
            record
                .apply(AlarmEvent::ShelvingExpired, at(20), Actor::System)
                .unwrap(),
            AlarmState::Unacknowledged
        );
    }

    /// specs/0011, PIP-7: a transition reference names the alarm and the
    /// index, and stops at the history's end.
    #[test]
    fn transition_references_name_the_alarm_and_the_index() {
        let mut record = record(false);
        record
            .apply(AlarmEvent::ConditionActive, at(1), Actor::System)
            .unwrap();
        assert_eq!(
            record.transition_reference(0).as_deref(),
            Some("TIC-101/HighTemperature#0")
        );
        assert_eq!(
            record.transition_reference(1).as_deref(),
            Some("TIC-101/HighTemperature#1")
        );
        assert_eq!(record.transition_reference(2), None);
        let branched = AlarmRecord::new(
            AlarmId {
                branch_id: Some("b7".to_string()),
                ..id()
            },
            Priority::Low,
            false,
            true,
            at(0),
        );
        assert_eq!(
            branched.transition_reference(0).as_deref(),
            Some("TIC-101/HighTemperature@b7#0")
        );
    }

    /// ALM-4 and ALM-8: the history keeps everything, and time only moves
    /// forward.
    #[test]
    fn history_is_complete_and_time_moves_forward() {
        let mut record = record(false);
        record
            .apply(AlarmEvent::ConditionActive, at(1), Actor::System)
            .unwrap();
        record
            .apply(AlarmEvent::Acknowledge, at(2), operator())
            .unwrap();
        record
            .apply(AlarmEvent::ConditionCleared, at(2), Actor::System)
            .unwrap();
        let events: Vec<AlarmEvent> = record.history().iter().map(|t| t.event).collect();
        assert_eq!(
            events,
            [
                AlarmEvent::Observed,
                AlarmEvent::ConditionActive,
                AlarmEvent::Acknowledge,
                AlarmEvent::ConditionCleared
            ]
        );
        assert_eq!(record.history()[2].actor, operator());
        assert_eq!(record.history()[2].from, Some(AlarmState::Unacknowledged));
        assert_eq!(record.last_transition(), at(2));
        assert_eq!(
            record.apply(AlarmEvent::ConditionActive, at(1), Actor::System),
            Err(TransitionError::EarlierThanLast {
                last: at(2),
                time: at(1)
            })
        );
        assert_eq!(record.state(), AlarmState::Normal);
    }
}
