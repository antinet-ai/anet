# 0040 Vision evidence at rest

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The rest of the "recorded results" item of specs/0031 Scope, split from specs/0034: alarm pictures and clips stored encrypted and kept only for the site's retention period; camera reconnects with a growing delay; the threshold each target passed carried into its decision record. AGENTS.md section 2 (encrypt stored records), section 3 (log the decision's confidence and threshold), section 7 (keep only what is needed, delete on a schedule) |
| Affects | `anet-serve` (`vision/protocol.rs` and `vision/supervisor.rs`: the media key and the retention days in the hello; `vision/decisions.rs`: the threshold); `vision/src` (`util/SealedMedia`: sealed evidence files; the picture, face picture and clip writers; the media route, the webhook and upload readers; `service/infra/impl/StorageSpace.cc`: deletion by age; `flow/channel/AlgChannelDemuxStream.cc`: reconnect delay; `flow/detect/AiDetector.cc`, `flow/alarm/AreaAlarmTargetAlarm.cc`, `util/dto/ClientMsgEvent`: the threshold); tests; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah by delegation, 2026-11-15 |

## Problem and outcome

Alarm pictures show people at work, and clips show them for up to 200 seconds. Today the worker writes both as plain JPEG and MP4 files in its data directory and keeps them until the disk fills, so a copied disk, a backup or another reader of the directory has every face the cameras flagged, for as long as space allows. A camera that drops off the network is retried every second for ever, and the decision record of specs/0034 cannot say which threshold a target passed.

The outcome: every alarm picture and clip is written sealed under a key the service derives from the site key, readable only by the worker that holds it, and deleted with its alarm once it is older than the site's records retention; a lost camera is retried after a delay that doubles to a minute; and each target carries the threshold it passed into the decision record.

## Intent

Seal evidence where it is written and open it only where it is read, delete it by age, slow down reconnects, and carry the threshold out of the detector.

## Context

Each fact says whether it was read from source, read from our code or decided. All were checked on 2026-11-15.

- Read from source: alarm pictures are written by `TaskAlarm::UploadImage` and face pictures by `TaskFaceAlarm` with `util::WriteFile` under `GetEventPath`; clips are muxed by FFmpeg into `<id>_video.tmp` and renamed to `<id>_video.mp4` when they end (`AlgMp4RecordWriter`).
- Read from source: the files are read by the media route (`ServiceChannel::SendFile`), the webhook (`AlarmPushServiceImpl::ReadFileBase64`) and the file-server upload (`HttpRequest::AddMimeFile` through `FilePost`); the export routes only build URLs.
- Read from source: `StorageSpace::DoClean` deletes the oldest alarms with their files only when free space falls below the reserve; nothing deletes by age.
- Read from source: a privacy mosaic per task already exists (`PrepareAlarmImage`, `util::AlarmImagePrivacy`) and fails closed, so it is not changed here.
- Read from source: a stream that fails to open is retried every second (`AlgChannelDemuxStream.cc`), and the camera's state is already reported per channel.
- Read from source: `AiDetector` compares each target with its label's threshold (`target.confidence.confidence >= confidenceEl.confidence`), and `AreaAlarmTargetAlarm` builds the event's targets from the detections without it.
- Read from our code: `ServeSettings::records_retention_days` (30 by default) sets how long decision records are kept.

## Scope

In: sealing alarm pictures, face pictures and clips; the three readers; deletion by age; the reconnect delay; the threshold from `AiDetector`. Out: library pictures (`weblibPic`), which are a separate store under `ManageVisionLibraries` and wait for the impact assessment of specs/0030; overview and track JSON files, which hold coordinates and no image; thresholds from the other detectors (Dino, the picture detector), which stay null.

## Requirements

| ID | Requirement |
|---|---|
| VEV-1 | The service SHALL derive a 32-byte media key from the site key with the label `anet-vision media v1` and hand it, with `records_retention_days`, to the worker in the hello; the worker SHALL keep the key in memory only. |
| VEV-2 | The worker SHALL write every alarm picture, face picture and clip as a sealed media file: a header, then the content in 64 KiB chunks, each AES-256-GCM under the media key with a nonce made of a per-file random value and the chunk index, so any chunk opens alone and no chunk can be moved or dropped unseen. A clip SHALL be sealed when its recording ends and its plain temporary file removed. |
| VEV-3 | The media route, the webhook and the file-server upload SHALL read sealed media through one reader that opens chunks as needed, so ranges and streams keep their bounded memory; a sealed file that fails to open SHALL fail the read, naming the file. |
| VEV-4 | The worker SHALL delete, with their files, alarms older than the retention days, at least every ten minutes, through the same path the space cleaner uses. |
| VEV-5 | A stream that fails to open SHALL be retried after 1 second, doubling to at most 60 seconds, reset when it opens or its URL changes. |
| VEV-6 | `AiDetector` SHALL keep the threshold each target passed; the event target SHALL carry it as `threshold`; the alarm's `decision` SHALL carry the threshold of its most confident target, or null; the service SHALL record it. |
| VEV-7 | `security/threat-model.md` SHALL state what is sealed, under which key, and for how long it is kept. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| VEV-1 | Linux: the stub sees both values in the hello; the real-worker key check of specs/0033 extends to the media key. | Run 2026-11-15 in Linux: `outbound_connections_are_chosen_by_the_site_and_recorded` sees a 64-character media key distinct from the secrets key and 30 retention days in the hello; after the real worker runs, neither derived key is in any file of its data or install directory. |
| VEV-2 | Catch2: a sealed file holds no plaintext, reads back whole and by any range, and a changed, moved or truncated chunk fails; a picture written by `UploadImage` is sealed. | Run 2026-11-15: Catch2 `Sealed media holds no plaintext and reads back whole and by any range` for 0, 1, 65,536 and 196,625 bytes; a changed byte, two swapped chunks, a dropped last chunk and a plain file all fail; a clip sealed when it ends leaves no plain file. The MP4 recorder suite (20 cases) reads its finished clips through the sealed reader. |
| VEV-3 | Catch2: the channel streams a sealed file and ranges of it as plaintext; the webhook reader and an upload part read plaintext. | Run 2026-11-15: Catch2 `Sealed alarm media streams as its content, whole and by range`: 200,000 bytes and a range across a chunk boundary stream as plaintext through the channel. The webhook reader and upload parts call the same reader; they were built, not run, since both are outbound kinds no test switches on against a server. |
| VEV-4 | Catch2: alarms older than the retention days are deleted with their files and newer ones kept. | Run 2026-11-15: Catch2 `Alarms older than the retention are deleted with their media, newer ones kept`: with 30 days, a 31-day-old alarm and its sealed picture are deleted through the alarm service and a 1-day-old one is kept; the existing locked-delete test still passes. |
| VEV-5 | Catch2 or code read: the delay sequence and its reset. | Run 2026-11-15: Catch2 `A stream that fails to open is retried after a doubling delay`: 1 s, 2 s, 32 s, then 60 s; the wait ends at once on a URL change, which resets the count (code read). |
| VEV-6 | Catch2: a detected target carries its threshold into the event and the decision; Linux: the record holds it. | Run 2026-11-15 in Linux: `alarms_are_recorded_as_decisions_and_acted_on` records the alarm's threshold 0.5; `AiDetector` keeps the label threshold each target passed and the event carries it (code read and built; the alarm suites pass). |
| VEV-7 | The threat model's diff. | Done 2026-11-15: the threat model gains the evidence row. |

## Design

**Chunks.** 64 KiB of content per chunk keeps a range read to at most two chunks more than it returns, and the overhead to 16 bytes in 64 KiB. The header holds a magic, the format version and the per-file random value; the nonce is the random value and the chunk index, and the last chunk is marked in its associated data, so truncation fails.

**Why a separate media key.** It keeps credentials and evidence under different keys from the same root, so either can change without the other.

**Why clips are sealed when they end.** FFmpeg writes the container by path and seeks back to finish it, so the plain temporary file exists while a clip records (at most 200 seconds) and is replaced by the sealed file when it closes; a crash leaves a temporary file, which the cleaner removes with its alarm.

**Alternatives considered.** *Store evidence in `anet-records`.* Its day keys would make retention a key deletion, but every picture would cross the channel twice and the records log would grow by the clips; the worker's own deletion meets the same schedule. *Encrypt the filesystem.* Not verifiable by the engine, and needs privileges it does not hold (specs/0039).

**Trade-offs.** Reading evidence now costs a decryption; a site's existing plain files are not readable as sealed ones, which affects only development data, since the tier has not reached a site.

## Risks and open questions

1. **The plain temporary clip.** Decided: accepted for the length of one recording, as above.

## Status log

- 2026-11-15: Drafted and approved by Ibrahim Rayamah by delegation ("I give you permission to write, approve, implement, move on to next").
- 2026-11-15: Implemented. Checks run: macOS clippy on `anet-serve`; Linux arm64 clippy and all 19 tests of `tests/vision.rs` but the never-ready test, with the rebuilt RV1126B worker; Catch2: the new sealed media, retention and reconnect cases, the channel, MP4, alarm and cleaner suites after formatting, and the full suite before the MP4 tests learned to open sealed clips (then the same 8 known failures plus those 11, now passing). Not run: the webhook and upload readers against a live server.
