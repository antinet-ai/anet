//! Tests for specs/0009.

use anet_records::{
    ActionInput, Answer, DecisionId, DecisionInput, DecisionRecords, ExplanationOutcome,
    ExplanationRecord, HELD_OUT_ONE_IN, InputReference, OperatorAction, ReadRecord, RecordsError,
    SiteKey,
};
use anet_test_support::{AccessFixture, private_directory};
use anet_trust::errors::AccessError;
use anet_trust::security_log::{InitialKey, export_records, verify};
use anet_trust::{SecurityLog, SecurityLogConfig, Sha256Digest};
use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn site_key(byte: u8) -> SiteKey {
    SiteKey::from_bytes([byte; 32])
}

struct Site {
    directory: PathBuf,
    /// `None` once closed, so the directory can be reopened: the log holds
    /// an exclusive lock while an instance lives.
    records: Option<DecisionRecords>,
    initial_key: InitialKey,
    access: AccessFixture,
    /// Last, so it is deleted after what holds its files open: Windows
    /// cannot delete a directory while a file in it is pinned.
    _workspace: anet_test_support::TempWorkspace,
}

impl Site {
    fn new(key_byte: u8, retention_days: u32) -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let directory = workspace.path().join("decision-log");
        let access_log_directory = workspace.path().join("access-log");
        let access_directory = workspace.path().join("access");
        private_directory(&directory);
        private_directory(&access_log_directory);
        private_directory(&access_directory);
        let (access_log, _) =
            SecurityLog::create(SecurityLogConfig::new(&access_log_directory)).unwrap();
        let access = AccessFixture::create(&access_directory, access_log, site_key(9));
        let (records, initial_key) = DecisionRecords::create(
            &directory,
            site_key(key_byte),
            retention_days,
            Arc::clone(&access.control),
        )
        .unwrap();
        Self {
            _workspace: workspace.into(),
            directory,
            records: Some(records),
            initial_key,
            access,
        }
    }

    fn records(&self) -> &DecisionRecords {
        self.records.as_ref().expect("the stream is open")
    }

    fn close(&mut self) {
        self.records.take();
    }

    /// Closes the live instance and opens the directory again.
    fn reopen(&mut self, key_byte: u8) -> Result<DecisionRecords, RecordsError> {
        self.close();
        DecisionRecords::open(
            &self.directory,
            site_key(key_byte),
            30,
            Arc::clone(&self.access.control),
        )
    }
}

fn at(day: u32, hour: u32) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 11, day, hour, 0, 0).unwrap()
}

fn digest(byte: u8) -> Sha256Digest {
    Sha256Digest::of_bytes(&[byte])
}

fn decision(time: DateTime<Utc>, transition_index: u64) -> DecisionInput {
    DecisionInput {
        time,
        input: InputReference {
            task: "quality-check".to_string(),
            reference: format!("TIC-101/HighTemperature#{transition_index}"),
            digest: Sha256Digest::of_bytes(format!("input {transition_index}").as_bytes()),
        },
        model_digest: digest(1),
        model_version: 3,
        further_models: Vec::new(),
        runtime_digest: digest(2),
        answer: Answer {
            label: "real".to_string(),
            attributes: [("urgency".to_string(), "high".to_string())].into(),
            assignee: Some("shift-lead".to_string()),
        },
        confidence: Some(0.93),
        threshold: Some(0.8),
        sent_to_person: false,
        caller_request_id: None,
    }
}

fn action(decision: DecisionId, time: DateTime<Utc>, operator: &str) -> ActionInput {
    ActionInput {
        decision,
        time,
        operator: operator.to_string(),
        action: OperatorAction::Reassign {
            assignee: "maintenance".to_string(),
        },
        comment: Some("valve stuck".to_string()),
    }
}

fn files_under(directory: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files.extend(files_under(&path));
        } else {
            files.push(path);
        }
    }
    files
}

fn any_file_contains(directory: &Path, needle: &[u8]) -> bool {
    // A lock file holds no data, and Windows refuses to read the byte range
    // an open log keeps locked.
    let is_lock = |path: &&PathBuf| {
        path.extension()
            .is_some_and(|extension| extension == "lock")
    };
    files_under(directory)
        .iter()
        .filter(|path| !is_lock(path))
        .any(|path| {
            std::fs::read(path)
                .unwrap()
                .windows(needle.len())
                .any(|window| window == needle)
        })
}

/// REC-1, REC-2, REC-4: a decision and an action round-trip through the
/// sealed stream, and the operator's identifier is in no file.
/// specs/0118, PCC-10: a decision's caller request ID is written only when
/// there is one, so records written before it still read.
#[test]
fn a_caller_request_id_is_kept_only_when_given() {
    let without = decision(at(1, 0), 1);
    let text = serde_json::to_string(&without).unwrap();
    assert!(!text.contains("caller_request_id"), "{text}");
    let read: DecisionInput = serde_json::from_str(&text).unwrap();
    assert_eq!(read, without);

    let mut with = decision(at(1, 0), 2);
    with.caller_request_id = Some("req-0002".to_string());
    let text = serde_json::to_string(&with).unwrap();
    let read: DecisionInput = serde_json::from_str(&text).unwrap();
    assert_eq!(read.caller_request_id.as_deref(), Some("req-0002"));
}

#[test]
fn decisions_and_actions_round_trip_sealed() {
    let mut site = Site::new(7, 30);
    let input = decision(at(3, 10), 4);
    let id = site.records().record_decision(input.clone()).unwrap();
    site.records()
        .record_action(action(id, at(3, 11), "operator jane.doe@plant"))
        .unwrap();

    assert!(!any_file_contains(&site.directory, b"jane.doe"));
    assert!(!any_file_contains(&site.directory, b"TIC-101"));
    assert!(!any_file_contains(&site.directory, b"valve stuck"));
    assert!(!any_file_contains(&site.directory, &[7u8; 32]));

    let head = site.records().log().head().unwrap();
    let records = site
        .records()
        .read(&site.access.engineer, 1, head.seq)
        .unwrap();
    let decisions: Vec<_> = records
        .iter()
        .filter_map(|record| match record {
            ReadRecord::Decision { record, .. } => Some(record),
            _ => None,
        })
        .collect();
    assert_eq!(decisions.len(), 1);
    assert_eq!(decisions[0].id, id);
    assert_eq!(decisions[0].decision, input);
    let actions: Vec<_> = records
        .iter()
        .filter_map(|record| match record {
            ReadRecord::Action { record, .. } => Some(record),
            _ => None,
        })
        .collect();
    assert_eq!(actions.len(), 1);
    assert_eq!(actions[0].decision, id);
    assert_eq!(actions[0].time, at(3, 11));
    assert_eq!(
        actions[0].operator,
        site.records().pseudonym("operator jane.doe@plant").unwrap()
    );
    assert_eq!(
        actions[0].action,
        OperatorAction::Reassign {
            assignee: "maintenance".to_string()
        }
    );
    assert_eq!(actions[0].comment.as_deref(), Some("valve stuck"));
    assert!(
        matches!(records[0], ReadRecord::Other { seq: 1, ref event } if event == "log_created")
    );

    let reopened = site.reopen(7).unwrap();
    let again = reopened.read(&site.access.engineer, 1, head.seq).unwrap();
    assert_eq!(again, records);
}

/// specs/0012 EXP-4: an explanation record round-trips sealed, names its
/// writer, and is reported as shredded with its plaintext fields only once
/// its day's key is gone.
#[test]
fn explanations_round_trip_sealed() {
    let mut site = Site::new(9, 2);
    let id = site
        .records()
        .record_decision(decision(at(1, 10), 1))
        .unwrap();
    let written = ExplanationRecord {
        decision: id,
        time: at(1, 10),
        explainer_digest: digest(4),
        explainer_version: 7,
        generation: Some(anet_records::GenerationFacts {
            seed: 1234,
            cached_prefix_used: false,
            speculation_used: false,
            cache_precision: None,
        }),
        outcome: ExplanationOutcome::Written {
            text_digest: Sha256Digest::of_bytes(b"The valve on line 3 reads high."),
        },
    };
    site.records().record_explanation(written.clone()).unwrap();
    let later = site
        .records()
        .record_decision(decision(at(9, 10), 2))
        .unwrap();
    let failed = ExplanationRecord {
        decision: later,
        time: at(9, 10),
        explainer_digest: digest(4),
        explainer_version: 7,
        generation: None,
        outcome: ExplanationOutcome::Failed {
            error: "the explanation model is not loaded".to_string(),
        },
    };
    site.records().record_explanation(failed.clone()).unwrap();
    assert!(!any_file_contains(&site.directory, b"not loaded"));

    let head = site.records().log().head().unwrap();
    let explanations: Vec<_> = site
        .records()
        .read(&site.access.engineer, 1, head.seq)
        .unwrap()
        .into_iter()
        .filter_map(|record| match record {
            ReadRecord::Explanation { record, .. } => Some(record),
            _ => None,
        })
        .collect();
    assert_eq!(explanations, vec![written.clone(), failed.clone()]);

    site.records()
        .shred_day(
            &site.access.configure_admin,
            at(1, 10).date_naive(),
            at(9, 12),
        )
        .unwrap();
    let records = site
        .records()
        .read(&site.access.engineer, 1, head.seq)
        .unwrap();
    assert!(matches!(
        &records[2],
        ReadRecord::Shredded { seq: 3, event, time, decision, .. }
            if event == "explanation_recorded" && *time == at(1, 10) && *decision == id
    ));
    assert!(matches!(&records[4], ReadRecord::Explanation { record, .. } if *record == failed));

    let reopened = site.reopen(9).unwrap();
    assert_eq!(
        reopened.read(&site.access.engineer, 1, head.seq).unwrap(),
        records
    );
}

/// REC-1: a log that cannot record returns the error and writes nothing.
#[test]
fn a_blocked_log_refuses_the_decision() {
    let site = Site::new(7, 30);
    // A directory where the key state's temporary file goes stops the log
    // from evolving its key, so the next record fails (specs/0003).
    std::fs::create_dir(site.directory.join("key.state.tmp")).unwrap();
    let result = site.records().record_decision(decision(at(3, 10), 1));
    assert!(matches!(result, Err(RecordsError::Log(_))), "{result:?}");
}

/// REC-3: pseudonyms are stable per site key, differ between keys, and do
/// not carry the identifier.
#[test]
fn pseudonyms_are_keyed_hashes() {
    let mut site_a = Site::new(1, 30);
    let site_b = Site::new(2, 30);
    let first = site_a.records().pseudonym("jane").unwrap();
    assert_eq!(first, site_a.records().pseudonym("jane").unwrap());
    assert_ne!(first, site_a.records().pseudonym("john").unwrap());
    assert_ne!(first, site_b.records().pseudonym("jane").unwrap());
    assert_eq!(first.0.len(), 64);
    assert!(first.0.bytes().all(|b| b.is_ascii_hexdigit()));
    assert!(!first.0.contains("jane"));
    assert_eq!(site_a.reopen(1).unwrap().pseudonym("jane").unwrap(), first);
}

/// REC-4 and REC-6: a shredded day reads back as shredded, the current day
/// and days within retention cannot be shredded, and the shredding is in
/// the stream.
#[test]
fn shredding_a_day_leaves_only_plaintext_fields() {
    let mut site = Site::new(7, 2);
    let old = site
        .records()
        .record_decision(decision(at(1, 9), 1))
        .unwrap();
    let recent = site
        .records()
        .record_decision(decision(at(4, 9), 2))
        .unwrap();
    assert_eq!(
        site.records().readable_days(),
        [
            NaiveDate::from_ymd_opt(2026, 11, 1).unwrap(),
            NaiveDate::from_ymd_opt(2026, 11, 4).unwrap()
        ]
    );
    let now = at(4, 12);
    let day = |d: u32| NaiveDate::from_ymd_opt(2026, 11, d).unwrap();

    assert!(matches!(
        site.records()
            .shred_day(&site.access.configure_admin, day(4), now),
        Err(RecordsError::NotShreddable {
            reason: "it is today or later",
            ..
        })
    ));
    assert!(matches!(
        site.records()
            .shred_day(&site.access.configure_admin, day(3), now),
        Err(RecordsError::NotShreddable {
            reason: "it is within the retention period",
            ..
        })
    ));
    assert!(matches!(
        site.records()
            .shred_day(&site.access.configure_admin, day(2), now),
        Err(RecordsError::NotShreddable {
            reason: "it is within the retention period",
            ..
        })
    ));
    site.records()
        .shred_day(&site.access.configure_admin, day(1), now)
        .unwrap();
    assert!(matches!(
        site.records()
            .shred_day(&site.access.configure_admin, day(1), now),
        Err(RecordsError::NotShreddable { .. })
    ));
    assert_eq!(site.records().readable_days(), [day(4)]);

    let head = site.records().log().head().unwrap();
    let records = site
        .records()
        .read(&site.access.engineer, 1, head.seq)
        .unwrap();
    assert!(matches!(
        &records[1],
        ReadRecord::Shredded { seq: 2, event, time, decision, day: shredded }
            if event == "decision_recorded" && *time == at(1, 9) && *decision == old && *shredded == day(1)
    ));
    assert!(matches!(&records[2], ReadRecord::Decision { record, .. } if record.id == recent));
    assert!(matches!(&records[3], ReadRecord::Other { event, .. } if event == "records_shredded"));

    let reopened = site.reopen(7).unwrap();
    assert_eq!(
        reopened.read(&site.access.engineer, 1, head.seq).unwrap(),
        records
    );
}

/// REC-5: a changed body, a changed key file and another site key are
/// refused by name.
#[test]
fn changed_bytes_and_other_keys_are_refused() {
    let mut site = Site::new(7, 30);
    site.records()
        .record_decision(decision(at(3, 10), 1))
        .unwrap();
    let head = site.records().log().head().unwrap();

    let result = site
        .reopen(8)
        .unwrap()
        .read(&site.access.engineer, 1, head.seq);
    assert!(
        matches!(&result, Err(RecordsError::Unreadable { seq: 2, reason }) if reason.contains("day key does not open")),
        "{result:?}"
    );

    let key_file = site.directory.join("day-keys.json");
    let original = std::fs::read_to_string(&key_file).unwrap();
    let start = original.find("\"2026-11-03\": \"").unwrap() + "\"2026-11-03\": \"".len();
    let mut changed = original.clone().into_bytes();
    changed[start + 20] = if changed[start + 20] == b'A' {
        b'B'
    } else {
        b'A'
    };
    std::fs::write(&key_file, &changed).unwrap();
    let result = site
        .reopen(7)
        .unwrap()
        .read(&site.access.engineer, 1, head.seq);
    assert!(
        matches!(&result, Err(RecordsError::Unreadable { seq: 2, reason }) if reason.contains("day key does not open")),
        "{result:?}"
    );
    std::fs::write(&key_file, original).unwrap();

    // The sealed body itself: change one character inside it. The security
    // log's own chain catches the change first, as it should.
    let record_file = files_under(&site.directory)
        .into_iter()
        .find(|path| {
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("security-")
        })
        .unwrap();
    let text = std::fs::read_to_string(&record_file).unwrap();
    let position = text.find("\"sealed\":\"").unwrap() + "\"sealed\":\"".len() + 30;
    let mut bytes = text.into_bytes();
    bytes[position] = if bytes[position] == b'A' { b'B' } else { b'A' };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&record_file, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    std::fs::write(&record_file, bytes).unwrap();
    let result = site.reopen(7);
    assert!(matches!(result, Err(RecordsError::Log(_))), "{result:?}");
}

/// GEN-4 (specs/0010): the id binds the input's hash, so the same task and
/// reference with different input bytes are different decisions.
#[test]
fn decision_ids_bind_the_input_hash() {
    let site = Site::new(7, 30);
    let mut first = decision(at(3, 10), 1);
    let mut second = first.clone();
    second.input.digest = Sha256Digest::of_bytes(b"other bytes");
    let first_id = site.records().record_decision(first.clone()).unwrap();
    let second_id = site.records().record_decision(second).unwrap();
    assert_ne!(first_id, second_id);
    first.model_version = 4;
    assert_eq!(
        site.records().record_decision(first).unwrap(),
        first_id,
        "the version is not part of the id"
    );
}

/// REC-7: about one decision in ten is held out, chosen from its own id.
#[test]
fn one_in_ten_decisions_is_held_out() {
    let site = Site::new(7, 30);
    let mut held_out = 0;
    let count = 400;
    for index in 0..count {
        let id = site
            .records()
            .record_decision(decision(at(3, 10), index))
            .unwrap();
        if id.0.as_bytes()[31].is_multiple_of(HELD_OUT_ONE_IN) {
            held_out += 1;
        }
    }
    let head = site.records().log().head().unwrap();
    let marked = site
        .records()
        .read(&site.access.engineer, 1, head.seq)
        .unwrap()
        .iter()
        .filter(|record| matches!(record, ReadRecord::Decision { record, .. } if record.held_out))
        .count();
    assert_eq!(marked, held_out);
    assert!(
        (20..=60).contains(&held_out),
        "{held_out} of {count} held out is not near one in ten"
    );
    let same = site
        .records()
        .record_decision(decision(at(3, 10), 0))
        .unwrap();
    let first = site.records().read(&site.access.engineer, 2, 2).unwrap();
    assert!(matches!(&first[0], ReadRecord::Decision { record, .. } if record.id == same));
}

/// REC-9: the auditor's functions, which `anet-audit` wraps, verify and
/// export the stream with the initial key.
#[test]
fn the_stream_verifies_as_a_security_log() {
    let site = Site::new(7, 30);
    let id = site
        .records()
        .record_decision(decision(at(3, 10), 1))
        .unwrap();
    site.records()
        .record_action(action(id, at(3, 11), "jane"))
        .unwrap();
    let head = site.records().log().head().unwrap();
    let mut exported = Vec::new();
    export_records(&site.directory, 1, head.seq, &mut exported).unwrap();
    let verified = verify(exported.as_slice(), &site.initial_key, Some(head)).unwrap();
    assert_eq!(verified.head, head);
    assert_eq!(verified.first_seq, 1);
    let text = String::from_utf8(exported).unwrap();
    assert!(text.contains("\"event\":\"decision_recorded\""));
    assert!(text.contains("\"event\":\"operator_action_recorded\""));
    assert!(text.contains("\"sealed\":\""));
}

/// specs/0014, ACC-23: reading needs `ReadDecisionRecords` and shredding
/// `ShredRecords`; the refusals are the access layer's.
#[test]
fn reading_and_shredding_need_their_permits() {
    let site = Site::new(7, 1);
    site.records()
        .record_decision(decision(at(1, 10), 1))
        .unwrap();
    let head = site.records().log().head().unwrap();
    for session in [
        &site.access.operator,
        &site.access.product,
        &site.access.training,
        &site.access.security_admin,
    ] {
        let result = site.records().read(session, 1, head.seq);
        assert!(
            matches!(
                result,
                Err(RecordsError::Access(AccessError::Refused { .. }))
            ),
            "{} read the records",
            session.principal()
        );
    }
    for session in [
        &site.access.observer,
        &site.access.supervisor,
        &site.access.engineer,
        &site.access.configure_admin,
        &site.access.audit,
    ] {
        assert_eq!(
            site.records().read(session, 1, head.seq).unwrap().len(),
            head.seq as usize
        );
    }
    let day = at(1, 10).date_naive();
    for session in [
        &site.access.engineer,
        &site.access.security_admin,
        &site.access.training,
    ] {
        let result = site.records().shred_day(session, day, at(3, 12));
        assert!(
            matches!(
                result,
                Err(RecordsError::Access(AccessError::Refused { .. }))
            ),
            "{} shredded",
            session.principal()
        );
    }
    assert_eq!(site.records().readable_days(), [day]);
    site.records()
        .shred_day(&site.access.product, day, at(3, 12))
        .unwrap();
    assert!(site.records().readable_days().is_empty());
}

/// VDE-5: a decision with further models and without a score or threshold
/// round-trips, and the shape written before them still reads.
#[test]
fn optional_scores_and_further_models_round_trip() {
    let mut several_models = decision(Utc::now(), 7);
    several_models.further_models = vec![anet_records::ModelReference {
        digest: digest(9),
        version: 2,
    }];
    several_models.confidence = None;
    several_models.threshold = None;
    let text = serde_json::to_string(&several_models).unwrap();
    assert_eq!(
        serde_json::from_str::<DecisionInput>(&text).unwrap(),
        several_models
    );

    let older = serde_json::to_value(decision(Utc::now(), 8)).unwrap();
    assert!(older.get("further_models").is_none());
    let read: DecisionInput = serde_json::from_value(older).unwrap();
    assert_eq!((read.confidence, read.threshold), (Some(0.93), Some(0.8)));
    assert!(read.further_models.is_empty());
}

#[test]
fn an_answer_outside_its_bounds_is_refused_before_anything_is_written() {
    let site = Site::new(1, 30);
    let head_before = site.records().log().head().unwrap();
    let cases: [(Answer, &str); 4] = [
        (Answer::labelled(""), "the label must be 1 to 128 bytes"),
        (
            Answer::labelled("x".repeat(129)),
            "the label must be 1 to 128 bytes",
        ),
        (
            Answer {
                attributes: [(String::new(), "high".to_string())].into(),
                ..Answer::labelled("real")
            },
            "the attribute name",
        ),
        (
            Answer {
                attributes: (0..17)
                    .map(|index| (format!("a{index}"), "v".to_string()))
                    .collect(),
                ..Answer::labelled("real")
            },
            "at most 16 attributes",
        ),
    ];
    for (answer, expected) in cases {
        let mut input = decision(at(3, 9), 1);
        input.answer = answer;
        let error = site.records().record_decision(input).unwrap_err();
        assert!(
            matches!(&error, RecordsError::InvalidAnswer(reason) if reason.contains(expected)),
            "{error}"
        );
    }
    assert_eq!(site.records().log().head().unwrap(), head_before);
}

fn day_of_november(day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(2026, 11, day).unwrap()
}

/// Rewrites the closed stream's key file as JSON.
fn edit_key_file(site: &Site, edit: impl FnOnce(&mut serde_json::Value)) {
    let path = site.directory.join("day-keys.json");
    let mut key_file: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    edit(&mut key_file);
    std::fs::write(&path, serde_json::to_vec_pretty(&key_file).unwrap()).unwrap();
}

/// specs/0120 LCS-11: a day key is used only once its key file is on disk,
/// so a record sealed after a failed write still reads back after a restart.
#[cfg(unix)]
#[test]
fn a_day_key_that_could_not_be_written_seals_nothing() {
    use std::os::unix::fs::PermissionsExt;
    let set_mode = |directory: &Path, mode: u32| {
        std::fs::set_permissions(directory, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    let mut site = Site::new(7, 30);

    set_mode(&site.directory, 0o500);
    let refused = site.records().record_decision(decision(at(1, 9), 1));
    set_mode(&site.directory, 0o700);
    assert!(matches!(refused, Err(RecordsError::Io { .. })));
    assert!(site.records().readable_days().is_empty());

    let id = site
        .records()
        .record_decision(decision(at(1, 9), 1))
        .unwrap();
    let head = site.records().log().head().unwrap();
    let reopened = site.reopen(7).unwrap();
    let records = reopened.read(&site.access.engineer, 1, head.seq).unwrap();
    assert!(
        records
            .iter()
            .any(|record| matches!(record, ReadRecord::Decision { record, .. } if record.id == id))
    );
}

/// specs/0120 LCS-13: nothing is recorded into a shredded day, and the day's
/// old records still read back as shredded.
#[test]
fn a_record_stamped_into_a_shredded_day_is_refused() {
    let site = Site::new(7, 2);
    site.records()
        .record_decision(decision(at(1, 9), 1))
        .unwrap();
    site.records()
        .shred_day(&site.access.configure_admin, day_of_november(1), at(4, 12))
        .unwrap();

    assert!(matches!(
        site.records().record_decision(decision(at(1, 10), 2)),
        Err(RecordsError::DayShredded { day }) if day == day_of_november(1)
    ));
    assert!(site.records().readable_days().is_empty());

    let head = site.records().log().head().unwrap();
    let records = site
        .records()
        .read(&site.access.engineer, 1, head.seq)
        .unwrap();
    assert!(matches!(&records[1], ReadRecord::Shredded { seq: 2, .. }));
}

/// specs/0120 LCS-12, LCS-14: a shredding cut off after the key was removed
/// and before its event is finished by the next call, once.
#[test]
fn a_shredding_cut_off_before_its_event_is_finished_by_a_retry() {
    let mut site = Site::new(7, 2);
    site.records()
        .record_decision(decision(at(1, 9), 1))
        .unwrap();
    site.close();
    edit_key_file(&site, |key_file| {
        key_file["days"].as_object_mut().unwrap().clear();
        key_file["shredded"] = serde_json::json!({ "2026-11-01": "owed" });
    });
    // The reopened stream keeps records for 30 days.
    let after_retention = Utc.with_ymd_and_hms(2027, 1, 10, 12, 0, 0).unwrap();
    let records = site.reopen(7).unwrap();
    let shredded_events = |records: &DecisionRecords| {
        let head = records.log().head().unwrap();
        records
            .read(&site.access.engineer, 1, head.seq)
            .unwrap()
            .into_iter()
            .filter(|record| {
                matches!(record, ReadRecord::Other { event, .. } if event == "records_shredded")
            })
            .count()
    };
    assert_eq!(shredded_events(&records), 0);

    records
        .shred_day(
            &site.access.configure_admin,
            day_of_november(1),
            after_retention,
        )
        .unwrap();
    assert_eq!(shredded_events(&records), 1);

    assert!(matches!(
        records.shred_day(
            &site.access.configure_admin,
            day_of_november(1),
            after_retention
        ),
        Err(RecordsError::NotShreddable {
            reason: "it is already shredded",
            ..
        })
    ));
    assert_eq!(shredded_events(&records), 1);
}

/// specs/0120 LCS-15: a key file written before the shredded days were kept
/// opens with its keys and nothing shredded.
#[test]
fn a_key_file_from_before_opens_with_its_keys() {
    let mut site = Site::new(7, 30);
    let id = site
        .records()
        .record_decision(decision(at(1, 9), 1))
        .unwrap();
    let head = site.records().log().head().unwrap();
    site.close();
    edit_key_file(&site, |key_file| {
        key_file.as_object_mut().unwrap().remove("shredded");
    });

    let reopened = site.reopen(7).unwrap();
    assert_eq!(reopened.readable_days(), [day_of_november(1)]);
    let records = reopened.read(&site.access.engineer, 1, head.seq).unwrap();
    assert!(matches!(&records[1], ReadRecord::Decision { record, .. } if record.id == id));
}

/// specs/0120 LCS-12: a day is keyed or shredded, never both.
#[test]
fn a_key_file_with_a_day_both_keyed_and_shredded_is_refused() {
    let mut site = Site::new(7, 30);
    site.records()
        .record_decision(decision(at(1, 9), 1))
        .unwrap();
    site.close();
    edit_key_file(&site, |key_file| {
        key_file["shredded"] = serde_json::json!({ "2026-11-01": "recorded" });
    });

    assert!(matches!(
        site.reopen(7),
        Err(RecordsError::KeyFile { reason, .. }) if reason.contains("2026-11-01")
    ));
}

/// specs/0144, LCF-2 as amended: an action is refused for a decision never
/// recorded and for one a confirm or a dismiss closed, each with its own
/// error; reassigns leave the decision open for its assignee. The rule
/// holds after a reopen, after the index is rebuilt from the stream, and
/// after an index entry was cut off part-way.
#[test]
fn a_decision_stays_open_through_reassigns_until_confirmed_or_dismissed() {
    let mut site = Site::new(7, 30);
    let never_recorded = DecisionId(digest(99));
    let refused = site
        .records()
        .record_action(action(never_recorded, at(3, 11), "jane"));
    assert!(
        matches!(refused, Err(RecordsError::DecisionNeverRecorded(id)) if id == never_recorded),
        "{refused:?}"
    );

    let confirmed = site
        .records()
        .record_decision(decision(at(3, 10), 1))
        .unwrap();
    let dismissed = site
        .records()
        .record_decision(decision(at(3, 10), 2))
        .unwrap();
    let open = site
        .records()
        .record_decision(decision(at(3, 10), 3))
        .unwrap();
    for (id, closing) in [
        (confirmed, OperatorAction::Confirm),
        (dismissed, OperatorAction::Dismiss),
    ] {
        site.records()
            .record_action(action(id, at(3, 11), "jane"))
            .unwrap();
        site.records()
            .record_action(action(id, at(3, 12), "john"))
            .unwrap();
        site.records()
            .record_action(closing_action(id, at(3, 13), closing))
            .unwrap();
    }
    site.records()
        .record_action(action(open, at(3, 11), "jane"))
        .unwrap();

    let check = |records: &DecisionRecords| {
        for (id, by) in [(confirmed, "confirm"), (dismissed, "dismiss")] {
            for after in [
                action(id, at(3, 14), "jane"),
                closing_action(id, at(3, 14), OperatorAction::Confirm),
            ] {
                let refused = records.record_action(after);
                assert!(
                    matches!(
                        &refused,
                        Err(RecordsError::DecisionClosed { decision, closed_by })
                            if *decision == id && *closed_by == by
                    ),
                    "{refused:?}"
                );
            }
        }
        assert!(matches!(
            records.record_action(action(never_recorded, at(3, 14), "jane")),
            Err(RecordsError::DecisionNeverRecorded(_))
        ));
    };
    check(site.records());

    let index_directory = site.directory.join("decision-index");
    let reopened = site.reopen(7).unwrap();
    check(&reopened);
    drop(reopened);

    std::fs::remove_dir_all(&index_directory).unwrap();
    let rebuilt = site.reopen(7).unwrap();
    check(&rebuilt);
    drop(rebuilt);

    let bucket = index_directory.join(format!("bucket-{:02x}", open.0.as_bytes()[0]));
    let mut cut_off = std::fs::read(&bucket).unwrap();
    cut_off.extend_from_slice(&[0xAB; 17]);
    std::fs::write(&bucket, cut_off).unwrap();
    let trimmed = site.reopen(7).unwrap();
    check(&trimmed);
    trimmed
        .record_action(action(open, at(3, 14), "john"))
        .unwrap();
    trimmed
        .record_action(closing_action(open, at(3, 15), OperatorAction::Dismiss))
        .unwrap();
    assert!(matches!(
        trimmed.record_action(closing_action(open, at(3, 16), OperatorAction::Confirm)),
        Err(RecordsError::DecisionClosed {
            closed_by: "dismiss",
            ..
        })
    ));
}

fn closing_action(
    decision: DecisionId,
    time: DateTime<Utc>,
    closing: OperatorAction,
) -> ActionInput {
    ActionInput {
        decision,
        time,
        operator: "jane".to_string(),
        action: closing,
        comment: None,
    }
}

/// specs/0144, LCF-2: an index rebuilt after the action's day was shredded
/// cannot read which action it was, and takes it as closing the decision.
#[test]
fn an_action_in_a_shredded_day_closes_its_decision() {
    let mut site = Site::new(7, 2);
    let id = site
        .records()
        .record_decision(decision(at(1, 10), 1))
        .unwrap();
    site.records()
        .record_action(action(id, at(1, 11), "jane"))
        .unwrap();
    site.records()
        .shred_day(
            &site.access.configure_admin,
            at(1, 10).date_naive(),
            at(9, 12),
        )
        .unwrap();
    std::fs::remove_dir_all(site.directory.join("decision-index")).unwrap();
    let rebuilt = site.reopen(7).unwrap();
    let refused = rebuilt.record_action(action(id, at(9, 13), "jane"));
    assert!(
        matches!(
            &refused,
            Err(RecordsError::DecisionClosed { closed_by, .. })
                if *closed_by == "an action whose day was shredded"
        ),
        "{refused:?}"
    );
}
