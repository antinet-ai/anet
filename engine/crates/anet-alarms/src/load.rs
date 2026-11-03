//! Alarm load per operator (ALM-7): annunciations counted in 10-minute
//! periods, with the figures ISA-18.2 uses to judge the load and the flood
//! threshold the standard states.

use crate::record::OperatorId;
use chrono::{DateTime, Duration, TimeZone, Utc};
use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroUsize;

/// ISA-18.2 measures alarm rates per 10 minutes.
pub const PERIOD: Duration = Duration::minutes(10);

/// A period with more than this many annunciations is an alarm flood
/// (ISA-18.2 Table 2, "percentage of 10-minute periods with more than 10
/// alarms").
pub const FLOOD_THRESHOLD: u32 = 10;

#[derive(Debug, Clone, PartialEq)]
pub struct LoadReport {
    pub operator: OperatorId,
    pub current_period: DateTime<Utc>,
    pub current_count: u32,
    pub is_flood: bool,
    pub peak_count: u32,
    pub average_per_period: f64,
    /// Periods counted, including empty ones between the oldest kept
    /// period and now, capped at the history size.
    pub periods: u32,
    pub flood_periods: u32,
    pub flood_percentage: f64,
    pub threshold: u32,
}

#[derive(Debug)]
pub struct AlarmLoad {
    periods_kept: NonZeroUsize,
    counts: HashMap<OperatorId, BTreeMap<DateTime<Utc>, u32>>,
}

impl AlarmLoad {
    /// Keeps the newest `periods_kept` periods per operator; 144 is a day.
    pub fn new(periods_kept: NonZeroUsize) -> Self {
        Self {
            periods_kept,
            counts: HashMap::new(),
        }
    }

    /// The start of the period holding `time`, aligned to the hour.
    pub fn period_start(time: DateTime<Utc>) -> DateTime<Utc> {
        let seconds = PERIOD.num_seconds();
        let aligned = time.timestamp().div_euclid(seconds) * seconds;
        Utc.timestamp_opt(aligned, 0)
            .single()
            .unwrap_or(DateTime::<Utc>::MIN_UTC)
    }

    pub fn record_annunciation(&mut self, operator: &OperatorId, time: DateTime<Utc>) {
        let periods = self.counts.entry(operator.clone()).or_default();
        *periods.entry(Self::period_start(time)).or_insert(0) += 1;
        while periods.len() > self.periods_kept.get() {
            let oldest = *periods
                .keys()
                .next()
                .expect("a non-empty map has a first key");
            periods.remove(&oldest);
        }
    }

    pub fn report(&self, operator: &OperatorId, now: DateTime<Utc>) -> LoadReport {
        let current_period = Self::period_start(now);
        let empty = BTreeMap::new();
        let periods = self.counts.get(operator).unwrap_or(&empty);
        let current_count = periods.get(&current_period).copied().unwrap_or(0);
        let peak_count = periods.values().copied().max().unwrap_or(0);
        let total: u64 = periods.values().map(|count| u64::from(*count)).sum();
        let flood_periods = periods
            .values()
            .filter(|count| **count > FLOOD_THRESHOLD)
            .count() as u32;
        let span = periods
            .keys()
            .next()
            .map_or(1, |oldest| {
                let elapsed = (current_period - *oldest).num_seconds() / PERIOD.num_seconds();
                u32::try_from(elapsed.max(0))
                    .unwrap_or(u32::MAX)
                    .saturating_add(1)
            })
            .min(u32::try_from(self.periods_kept.get()).unwrap_or(u32::MAX))
            .max(1);
        LoadReport {
            operator: operator.clone(),
            current_period,
            current_count,
            is_flood: current_count > FLOOD_THRESHOLD,
            peak_count,
            average_per_period: total as f64 / f64::from(span),
            periods: span,
            flood_periods,
            flood_percentage: 100.0 * f64::from(flood_periods) / f64::from(span),
            threshold: FLOOD_THRESHOLD,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(hour: u32, minute: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 11, 3, hour, minute, 0).unwrap()
    }

    fn operator(name: &str) -> OperatorId {
        OperatorId(name.to_string())
    }

    #[test]
    fn periods_align_to_the_hour() {
        assert_eq!(AlarmLoad::period_start(at(10, 0)), at(10, 0));
        assert_eq!(AlarmLoad::period_start(at(10, 9)), at(10, 0));
        assert_eq!(AlarmLoad::period_start(at(10, 10)), at(10, 10));
        assert_eq!(AlarmLoad::period_start(at(10, 59)), at(10, 50));
    }

    /// ALM-7: a flood at 11, none at 10, and the figures over the kept periods.
    #[test]
    fn load_figures_follow_the_standard() {
        let mut load = AlarmLoad::new(NonZeroUsize::new(6).unwrap());
        let operator_a = operator("a");
        let operator_b = operator("b");
        for _ in 0..10 {
            load.record_annunciation(&operator_a, at(10, 3));
        }
        let report = load.report(&operator_a, at(10, 9));
        assert_eq!(report.current_count, 10);
        assert!(!report.is_flood);
        assert_eq!(report.threshold, 10);
        assert_eq!(report.periods, 1);
        assert_eq!(report.flood_periods, 0);

        load.record_annunciation(&operator_a, at(10, 9));
        let report = load.report(&operator_a, at(10, 9));
        assert_eq!(report.current_count, 11);
        assert!(report.is_flood);
        assert_eq!(report.flood_periods, 1);
        assert_eq!(report.flood_percentage, 100.0);

        // Two quiet periods, then one alarm: four periods, one flood.
        load.record_annunciation(&operator_a, at(10, 35));
        let report = load.report(&operator_a, at(10, 39));
        assert_eq!(report.current_period, at(10, 30));
        assert_eq!(report.current_count, 1);
        assert!(!report.is_flood);
        assert_eq!(report.peak_count, 11);
        assert_eq!(report.periods, 4);
        assert_eq!(report.average_per_period, 3.0);
        assert_eq!(report.flood_periods, 1);
        assert_eq!(report.flood_percentage, 25.0);

        // Another operator is counted apart, and an unknown one reports zero.
        load.record_annunciation(&operator_b, at(10, 35));
        assert_eq!(load.report(&operator_b, at(10, 39)).current_count, 1);
        assert_eq!(load.report(&operator_a, at(10, 39)).current_count, 1);
        let unknown = load.report(&operator("c"), at(10, 39));
        assert_eq!(unknown.current_count, 0);
        assert_eq!(unknown.periods, 1);
        assert_eq!(unknown.average_per_period, 0.0);
    }

    /// ALM-7: the history is bounded to the newest periods.
    #[test]
    fn history_keeps_only_the_newest_periods() {
        let mut load = AlarmLoad::new(NonZeroUsize::new(2).unwrap());
        let operator = operator("a");
        for minute in [0, 10, 20] {
            load.record_annunciation(&operator, at(11, minute));
        }
        let report = load.report(&operator, at(11, 25));
        assert_eq!(report.periods, 2);
        assert_eq!(report.average_per_period, 1.0);
        assert_eq!(report.peak_count, 1);
        let later = load.report(&operator, at(14, 0));
        assert_eq!(later.periods, 2, "the span is capped at the history size");
        assert_eq!(later.current_count, 0);
    }
}
