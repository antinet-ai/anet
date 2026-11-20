# 0043 Vision live view

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The live view part of the specs/0031 Scope item "the console, live view and GB28181 through `anet-serve` over TLS", after the console of specs/0042. AGENTS.md section 2 (authenticate every caller; open only the local ports that are needed; cap CPU and memory), section 5 (operator screens) |
| Affects | `anet-serve` (`vision/protocol.rs`: the live messages; `vision/supervisor.rs` and `vision/stream.rs`: live streams under credit; `api/vision.rs` and `api/mod.rs`: `GET /v1/vision/live/{channel}/{algorithm}`); `vision/src` (`flow/stream`: the FLV publisher writing to the service instead of RTMP; `service/media`: viewers fed by live requests; `network/channel/ServiceChannel`: the live messages; `api`: the live-stream routes); `vision/web` (the two players); tests; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah by delegation, 2026-11-19 ("finish all") |

## Problem and outcome

The console of specs/0042 shows cameras, alarms and recordings, but its live screens are blank: the imported worker publishes each live view over RTMP to an SRS media server that specs/0031 removed, and the players fetch the picture from that server's own ports (8080, 1985) or over WebRTC. An operator who wants to see what a camera sees, or check a detection box on the moving picture, cannot.

The outcome: an operator opens a camera's live view in the console and sees the picture, with the detection overlay when a task is chosen, carried over the same TLS connection and session as the rest of the console; nothing listens on another port, and the stream ends when the operator leaves the screen.

## Intent

Carry each live view as HTTP-FLV through `anet-serve`: the worker muxes FLV in memory and sends it on the service channel under credit, and the service streams it to the browser.

## Context

Checked on 2026-11-19.

- Read from source: a live view is a `StreamViewer` per channel and task; it draws the overlay, encodes H.264 (or passes the camera's H.264 through when there is no task) and hands each access unit to `RtmpStreamPusher`, which muxes FLV with FFmpeg's `flv` muxer into `avio_open(rtmp://...)`. `LiveStreamServiceImpl` shares one viewer among requests for the same channel and task, caps encoders at 8, and stops a viewer whose `StreamKeepAlive` heartbeats stop.
- Read from source: the console's two players (`components/flvjs.vue`, `bigScreen/components/flvVideo.vue`) ask `LiveStream/RequestLiveStream` for URLs, build them from the answer's ports, prefer WebRTC (`utils/whepPlayer.js`) and fall back to `flv.js`, and send `StreamKeepAlive` while they play.
- Read from our code: the service has file streams under credit (specs/0038): pieces of at most `vision_piece_bytes` with a window of `vision_stream_window`, at most `vision_max_streams` at once, cancelled after `vision_stream_idle_seconds` without progress. A live stream has no size or digest and does not end by itself.
- Read from source: FLV needs its file header, the metadata tag and the AVC sequence header before any video tag, and a player can start only at a keyframe.
- Cited: `flv.js` plays HTTP-FLV through Media Source Extensions with `fetch`, which sends the session cookie to the same origin; the CSP of specs/0042 allows `connect-src 'self'` and `media-src 'self' blob:`.

## Scope

In: live view as HTTP-FLV through the service; the worker's FLV publisher writing into the channel; one viewer shared by every live request for a channel and task, with late joiners started at a keyframe; the console's players; refusing the WebRTC and RTMP paths.

Out: WebRTC (it needs a UDP media port and ICE, which this service does not open); audio; GB28181 (specs/0044); recording, which already exists.

## Requirements

| ID | Requirement |
|---|---|
| LIV-1 | WHEN a caller with `ViewVision` sends `GET /v1/vision/live/{channel}/{algorithm}.flv`, where each name is 1 to 64 letters, digits, `-` or `_` (the algorithm `-` meaning no task), the service SHALL ask the worker for that live view and answer 200 with `Content-Type: video/x-flv`, `Cache-Control: no-store`, `X-Content-Type-Options: nosniff` and a body that streams until either side ends it; IF a name is malformed, THEN 404 without asking the worker. |
| LIV-2 | The worker SHALL answer a live request with `LiveStart`, then the stream as `LivePiece` messages of at most the hello's piece size, each only under credit the service granted; a viewer that cannot start SHALL answer with the reason (404 for an unknown camera or task, 503 at the encoder cap), and a stream that stops SHALL end with `LiveEnd` and its reason. |
| LIV-3 | Every live stream of one viewer SHALL begin with that viewer's FLV header, metadata and sequence header, followed by tags from a keyframe on; no tag SHALL be split or skipped within a stream. |
| LIV-4 | IF the worker holds more than its bound of unsent bytes for one live request, THEN it SHALL end that stream with `LiveEnd` reason `behind` rather than drop bytes inside it; other streams of the same viewer SHALL continue. |
| LIV-5 | WHEN the caller closes the connection or stops reading for `vision_stream_idle_seconds`, the service SHALL cancel the live request; the worker SHALL stop feeding it and stop the viewer when its last live request ends. |
| LIV-6 | A live stream SHALL take one of the `vision_max_streams` stream permits for its whole life; at the limit the next is 503. |
| LIV-7 | The worker SHALL publish no RTMP and open no connection for live view: `RequestLiveStream` SHALL answer `protocol` `http-flv` with `flvUrl` `/v1/vision/live/{channel}/{algorithm}.flv` and no other URL or port, and SHALL start no viewer; `StreamKeepAlive` and `StreamStop` SHALL refuse with an error saying that a live stream ends when its connection closes. |
| LIV-8 | The console's players SHALL play `flvUrl` on the console's own origin with `flv.js`, send no keep-alive, and offer no WebRTC. |
| LIV-9 | `security/threat-model.md` SHALL describe the live route and its bounds. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| LIV-1 | Linux service test with the stub worker: the headers and a streamed body; malformed names 404 without a request reaching the stub; 403 without `ViewVision`. | Run on Linux arm64 container (`anet-linux-build`, privileged, own cgroup), 2026-11-21: `live_views_stream_through_the_service` passed in the full `tests/vision.rs` run (25 of 25): `video/x-flv` with `nosniff` and a streamed body; `.flv`, `a.b.flv` and an encoded slash answer 404 `unknown_live_view` without reaching the stub; a security admin, who lacks `ViewVision`, is answered 403. |
| LIV-2 | Protocol unit tests of the messages; stub tests: unknown camera 404, cap 503, a piece without credit ends the worker as a violation. | Same run: protocol unit tests in `anet-serve` (69 passed on macOS 2026-11-20); the stub answers an unknown camera 404, a busy worker 503 `vision_worker_busy`, and `a_live_piece_without_credit_ends_the_worker` passed. |
| LIV-3 | Catch2: two subscribers to one publisher fed the test keyframe and frames, the second joining late, each receive a parseable FLV beginning with the header and then a keyframe tag. | Run on the native arm64 RV1126B build (`anet-vision-native-arm64`), 2026-11-21: "A reader that joins before the header gets it, then tags from the next keyframe" passed, with the rest of `[live-hub]`. |
| LIV-4 | Catch2: a subscriber that never drains is ended `behind` while another keeps receiving. | Same run: "A reader past its bound is ended behind while another keeps reading" passed. |
| LIV-5 | Stub test: a client that disconnects causes a cancel; Catch2: the viewer stops after its last subscriber. | Same Linux run: closing the client records a cancel at the stub; Catch2 "A live view streams under credit from its header and ends as its reader or reason says" and "Stopping the publisher ends every reader and forgets the header" passed. |
| LIV-6 | Stub test at `vision_max_streams` 1: a second live request is 503. | Same Linux run: at `vision_max_streams` 1 a second live request answers 503 `vision_streams_full`. |
| LIV-7 | Catch2: `RequestLiveStream`'s answer, and the refusals of the two routes. | Same Catch2 run: the `MessageLiveStreamHandler` cases and `[ApiRouter]` passed. Found and fixed here: the two retired routes had been unregistered, so they answered "route not found" rather than their refusal; they are registered again and answered by `RefusalFor`. |
| LIV-8 | `npm test` with a player check: the URL, no keep-alive, no WebRTC. | Run 2026-11-20 on macOS: `npm test` 79 of 79, whose `realtime_preview_behavior_check` plays the `flvUrl` the route answers; a search of `vision/web/src` finds no `StreamKeepAlive` call and no `RTCPeerConnection`. |
| LIV-9 | The threat model's diff. | The threat model's live route rows, committed in a0e8dfc. |

## Design

**HTTP-FLV through the service.** The worker already muxes FLV for RTMP; writing the same muxer into memory instead of a socket keeps its codec handling and overlay drawing, and `flv.js`, which the console already ships, plays it. The bytes travel on the service channel under the credit scheme of specs/0038, so a slow browser slows only its own stream and the service's memory per stream stays bounded.

**One viewer, many readers.** The imported service shares one encoder per channel and task. The publisher keeps the bytes that start an FLV stream and hands them to each new reader, which then starts at the next keyframe; this keeps the encoder count where specs/0031 capped it however many operators watch.

**Ending instead of dropping.** FLV cannot lose bytes in the middle, so a reader that falls behind is ended whole and the player reconnects, starting cleanly at a keyframe.

**The connection is the session.** A live stream lives as long as the browser reads it, so the heartbeat routes have nothing left to do and refuse, which keeps an old client from believing it holds a stream.

**Alternatives considered.** *WebRTC through the service.* Rejected for now: it needs a UDP port, ICE and DTLS, a second network surface. *HLS segments.* Rejected: seconds of delay and segment files on disk. *Fragmented MP4 over WebSocket.* Rejected: `flv.js` is already in the console and its tests, and the service has no WebSocket.

**Trade-offs.** HTTP-FLV over TLS adds about a second of delay compared with WebRTC on a local network. Reversible: a later spec can add WebRTC beside it.

## Risks and open questions

1. **Hardware encoders.** The overlay path needs the chip's H.264 encoder; the Linux container has none, so a real picture through a real camera is owed to the boards (TODO.md, on-device checks). The pass-through path and the muxer are tested here.

## Status log

- 2026-11-19: Drafted and approved by Ibrahim Rayamah by delegation ("finish all"). Decided under that delegation, as the strictest option verifiable here: HTTP-FLV through the service's own connection, no WebRTC or other port; ending a reader that falls behind rather than dropping bytes; the heartbeat routes refused.
- 2026-11-20: Built, paused before its evidence by Ibrahim Rayamah (low disk). Run on Linux arm64: the C++ suites `[live-hub],[rtmp],[live-stream],[LiveStreamHandler],[service-channel]`, 2,680 assertions in 37 test cases, passed, with the new hub, pusher and channel live tests; on macOS: `npm test` 81 of 81 and `npm run build`, the `anet-serve` unit tests and clippy. Not yet run: `tests/vision.rs` on Linux with the two live tests (`live_views_stream_through_the_service`, `a_live_piece_without_credit_ends_the_worker`) and the real worker's new refusal texts; then the evidence rows. The heartbeat-era test `StreamViewer construction failure releases preview timing registration` was removed: the RTMP connect failure it forced no longer exists.
- 2026-11-21: Implemented. Evidence as above; the C++ filter of 103 cases and all 25 `tests/vision.rs` tests pass. The whole Catch2 suite (1,534 cases) leaves 8 failures, none in this spec's code: RKNN and RGA preprocessing and the codec capability cases need the board, and two archive cases need `unzip`, which the test image lacks (TODO.md).
