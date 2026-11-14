# 0038 Vision streamed answers

| Field | Value |
|---|---|
| Status | Approved (revision 2) |
| Implements | TODO.md "Streamed answers (specs/0031, Risks 6)": files from the vision worker reach the caller in bounded pieces, so their size no longer depends on memory. Ordered after specs/0031 and before specs/0034 (recorded results), which makes event clips and exports a main feature. AGENTS.md section 2 (cap the engine's memory), section 3 (explain every decision, keep the records an operator or auditor needs) |
| Affects | `anet-serve` (`vision/protocol.rs` three messages, `vision/supervisor.rs` a stream route and credit, `api/vision.rs` streamed bodies, `anet-trust` `ServeSettings` vision bounds); `vision/src/network/channel/ServiceChannel` (file answers sent in pieces under credit, cancellation); `engine/crates/anet-serve/tests/vision.rs`; `vision/test/test_service_channel.cc`; the fuzz target `vision_protocol`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-15 |

## Problem and outcome

After an incident, an operator, an engineer or an auditor needs the footage and the records behind it: the event's video clip, an export of the alarms of a shift, a log bundle for the vendor. Since specs/0031 every file the vision worker answers with is held whole in the worker's memory and again in the service's, so any file over 64 MiB fails with `vision_answer_too_large`, and a few large files at once take hundreds of megabytes of an engine budget of about 2 GB on the minimum machine. The imported engine had neither problem, because its HTTP server streamed files from disk.

The outcome: any media file or export the worker can open reaches the caller, whatever its size, while the memory either process spends on it stays below a small fixed amount per stream. Measured by: a 1 GiB file arrives intact (SHA-256 compared) through `GET /v1/vision/media/{path}`; the service's and the worker's resident memory grow by less than the per-stream bound while it does; a caller that stops reading slows only its own stream; a caller that disconnects stops the worker reading the file.

## Intent

Send file answers as a declared, credited sequence of bounded pieces over the existing channel, and relay them to the caller as an HTTP body stream, so size stops being a memory question.

## Context

Each fact says whether it was read from source, read from our code, measured, cited or decided. All were checked on 2026-11-15.

- Read from our code: the service reads each packet whole (`vision::protocol::read_message` over `worker::protocol::read_packet`, up to `ServeSettings::MAX_REQUEST_BYTES` plus 1 MiB) and keeps the answer in an `Answer` until the request finishes (`vision/supervisor.rs`); `api/vision.rs` refuses an answer over `vision_max_answer_bytes`, at most 64 MiB, before building the response.
- Read from our code: the worker reads the whole file into one string before sending it (`ServiceChannel::SendFile`, `vision/src/network/channel/ServiceChannel.cc`) and refuses a file over 64 MiB with 413.
- Read from our code: one reader thread routes every packet from the worker; a reader that blocked on one slow caller would stall every request and event (specs/0031 VW-13 relies on it never blocking).
- Read from source: the imported HTTP server streamed file answers from disk and honoured `Range` requests (`HttpServerThread.cc`, `range_request`), and deleted a temporary export after sending it.
- Read from source: the frame layout (specs/0028 WRK-7) carries any number of packets with the same request number one after another, so pieces need no new framing.
- Read from source: an event clip is the alarm's pre-roll plus post-roll, each at most 100 seconds (`SystemServiceImpl.cc`), so at most 200 seconds of one camera's stream; the engine records no continuous footage, so clips, alarm and log exports and layout archives are its largest files.
- Cited: surveillance streams run at about 2 to 4 Mbps for 1080p H.264 and about half that for H.265, so a 200-second clip is about 50 to 100 MB at 1080p and up to about 400 MB for a 4K stream at 16 Mbps ([CamCloud](https://blog.camcloud.com/camera-storage-calculator-free-estimate-cctv-ip-camera-storage/), [Western Digital](https://www.westerndigital.com/en-in/solutions/cctv/blog/what-is-h265-and-how-does-it-save-storage-space)). A clip at the default 1080p settings already exceeds the 64 MiB of specs/0031.
- Cited: a browser's video element seeks with HTTP `Range` requests answered `206 Partial Content` with `Content-Range`, and Safari on iOS and Chrome need range support to play HTML5 video well; a server may ignore `Range` and answer the whole file with 200, and answers 416 to a range past the end (RFC 9110; [http.dev](https://http.dev/range-request), [MDN-style guide](https://evertpot.com/http/206-partial-content)). Vendors put such players in their own applications before specs/0035 exists.
- Cited: UK police guidance expects footage to be securable for review or export and exported video to replay without loss of quality ([UK Police Requirements for CCTV v3.0](https://assets.publishing.service.gov.uk/media/65f4b481811225001a579f80/UK_Police_Requirements_for_CCTV_v3.0.pdf)); an evidence clip is reviewed by seeking to the moment, not watched from the start.
- Cited: eMMC on Rockchip-class boards reads at about 150 to 270 MB/s sequentially ([Radxa](https://docs.radxa.com/en/rock5/rock5b/getting-started/interface-usage/emmc_module)) and UFS on RK3576 at about 790 MB/s ([Forlinx](https://www.forlinx.net/industrial-news/rk3576-ufs-storage-performance-analysis-662.html)); even a 10 MB/s SD card reads a 1 MiB piece in a tenth of a second.
- Read from our code: specs/0031 measured that the worker's media and export paths open files without following links and check they are regular files; streaming keeps those checks and only changes how the bytes leave.

## Scope

In: file answers of the vision API routes and media; credit-based flow from worker to service; cancellation when the caller goes; the declared size and digest; the bounds as settings; tests, fuzzing, threat model.

In: single-range `Range` requests on media and file answers, so a player can seek inside a clip. Out: multi-range requests (answered with the whole file, as RFC 9110 allows); streaming request bodies, since large uploads already go in pieces through the imported chunked upload (`Model/UploadTemp`, the management chunk route) and their 10 MiB bound per piece stays; JSON answers, which stay single packets under the body bound; the language-model worker of specs/0028.

## Requirements

| ID | Requirement |
|---|---|
| VSA-1 | WHEN the worker answers with a file, it SHALL send `AnswerStart` with the status, the file's name and its size in bytes, then `AnswerPiece` packets of at most the piece bound each, then `AnswerEnd` with the SHA-256 of the bytes sent, all with the request's number; it SHALL read the file in pieces and never hold more than one piece of it. |
| VSA-2 | The service SHALL grant each stream credit in pieces, at most the stream window at a time, and the worker SHALL send no piece beyond its credit. IF a piece arrives without credit, a piece is over its bound, the bytes exceed the declared size, the stream ends short of it, or the digest differs, THEN the service SHALL end the worker as a protocol violation (specs/0031 VW-3) and fail the stream. |
| VSA-3 | The service's reader SHALL never block on a caller: a piece is queued for its stream within the credit granted, and the stream's queue never holds more than the window. |
| VSA-4 | WHEN the caller stops reading, the service SHALL stop granting credit to that stream only; WHEN the caller disconnects or the stream waits for its caller longer than the idle bound, the service SHALL send `Cancel` and the worker SHALL stop reading the file within one piece and delete it if it was a temporary export. |
| VSA-5 | `api/vision.rs` SHALL answer a file as an HTTP body stream with `Content-Length` set to the declared size, the headers of specs/0031 VW-11 and VW-14, and SHALL end the body with an error (the connection closed without completing the length) when the stream fails after the status was sent. |
| VSA-6 | `ServeSettings` SHALL hold the piece bound (default 1 MiB), the stream window (default 4 pieces), the most streams at once across the service (default 16) and the largest declared size (default 4 GiB, settable up to 64 GiB), each validated; a stream beyond the most at once SHALL be answered 503 before the worker is asked. `vision_max_answer_bytes` SHALL then bound JSON answers only. |
| VSA-7 | The worker SHALL keep a temporary export until its stream ends or is cancelled, and delete it then, as the imported HTTP server did. |
| VSA-8 | The request wait of specs/0031 VW-20 SHALL apply to `AnswerStart`; between pieces the service SHALL apply the idle bound (default 30 s) and fail the stream and record nothing new when the worker exceeds it, ending the worker only if it then sends a piece without credit. |
| VSA-10 | WHEN a media or file request carries one byte range (`bytes=a-b`, `bytes=a-` or `bytes=-n`), the service SHALL pass it to the worker, which SHALL stream only those bytes from that offset; the service SHALL answer `206 Partial Content` with `Content-Range` and `Content-Length` of the range, and advertise `Accept-Ranges: bytes` on every file answer. IF the range starts past the end, THEN it SHALL answer 416 with `Content-Range: bytes */<size>`; IF the header holds more than one range or is malformed, THEN it SHALL answer the whole file with 200. The declared size and digest of VSA-1 and VSA-2 SHALL then cover the range sent. |
| VSA-9 | `security/threat-model.md` SHALL state the per-stream and total memory bound and what a worker that streams falsely can still do. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| VSA-1 | Catch2: a file of 3.5 pieces arrives as start, four pieces and end with the right digest; the worker's resident memory during a 1 GiB file stays under two pieces above its idle level. | Not yet run. |
| VSA-2 | Rust unit tests of the stream state machine for each violation; a stub worker that sends beyond credit, past its size, short, or with a wrong digest is ended with the reason recorded. | Not yet run. |
| VSA-3 | A stub worker streams to a caller that never reads while another request and an event stream proceed. | Not yet run. |
| VSA-4 | A caller that disconnects mid-file: the stub and the real worker receive `Cancel` and stop; a temporary export is deleted. | Not yet run. |
| VSA-5 | A 1 GiB media file through the service compared by SHA-256; a stream failed mid-file ends the HTTP body short of `Content-Length`. | Not yet run. |
| VSA-6 | Settings validation tests; the 17th stream is 503. | Not yet run. |
| VSA-7 | An export streamed and one cancelled: both temporary files are gone. | Not yet run. |
| VSA-8 | A stub that pauses longer than the idle bound between pieces: the stream fails and the worker keeps serving. | Not yet run. |
| VSA-9 | The threat model's diff. | Not yet run. |
| VSA-10 | Requests for the first, a middle and the last range of a clip compared with the file's bytes; a range past the end is 416; two ranges and a malformed header give the whole file with 200; a browser-style sequence of open-ended ranges plays through. | Not yet run. |

## Design

**Shape.** The channel already carries packets of many requests interleaved; a file becomes a short run of packets for one request. The service keeps a small state per stream (declared size, bytes so far, credit left, a running SHA-256, a bounded queue to the HTTP body) and the reader only moves pieces into queues and credit back to the worker, so it never waits on a caller.

**Credit.** After `AnswerStart` the service grants the window; each piece the HTTP body takes returns one credit with a `Credit {pieces}` message. Memory per stream is at most the window times the piece bound in the service and one piece in the worker: 4 MiB and 1 MiB by default, 64 MiB and 16 MiB at the most streams at once. Credit, not TCP-style backpressure on the socket, is needed because one socket carries every request.

**Messages.** Worker to service: `AnswerStart {status, file {name}, size}`, `AnswerPiece {}` with the bytes as the binary part, `AnswerEnd {sha256}`. Service to worker: `Credit {pieces}`, `Cancel {}`. All struct variants with unknown fields refused, as in specs/0031.

**Why a digest and a declared size.** The service cannot otherwise tell a truncated or padded file from a whole one, and the caller has already been sent a status and a length. The declared size gives the caller a correct `Content-Length`; the digest lets the service tell a worker that changed bytes mid-stream from a healthy one and end it.

**Alternatives considered.**
- *Hand the caller an open descriptor of the file (`SCM_RIGHTS`) and let the service read it.* Fastest, but the service would read files the worker chose under the engine's account, and a descriptor to a pipe or device would make the service block or parse what the worker controls. Rejected while the worker shares the engine's account.
- *Let the service read media from disk itself.* The same files are readable by the service's account, but it would duplicate the worker's link and type checks and widen what the key-holding process opens. Rejected.
- *Raise the 64 MiB limit.* Keeps the memory spikes and still fails some files. Rejected.
- *Socket backpressure only.* One slow caller would stop the reader and every other request. Rejected.

**Range.** A range is an offset and a length the worker reads from, so with pieces it costs a few lines more than the whole file; leaving it to specs/0035 would leave evidence clips unseekable in vendors' players and unplayable in Safari until then. Multi-range answers (`multipart/byteranges`) are not used by video players and are left out.

**The largest file.** 4 GiB by default is ten times the largest clip the engine records at 4K and covers its exports; a site that exports more raises it, up to 64 GiB. It bounds how long a worker can keep a stream going, not memory, which the window bounds.

**Trade-offs.** A few more messages and a small state machine on both sides, in return for files of any size at bounded memory, and seeking now rather than with the console.

**Reversible later.** The piece bound, window, stream count and idle bound are settings.

## Risks and open questions

1. **The largest declared size.** Decided: 4 GiB by default, settable up to 64 GiB (Design, The largest file).
2. **Range requests.** Decided: single ranges are in this spec (VSA-10); multi-range stays out.
3. **Slow disks on the devices.** Decided: closed. Storage on the target boards reads a 1 MiB piece in well under a second (Context), so the 30-second idle bound measures a stalled worker or caller, not a disk; a first start on each board stays in TODO.md with the other on-device checks.

## Status log

- 2026-11-15: Drafted at Ibrahim Rayamah's request ("make it extra spec") after the discussion of what the 64 MiB answer limit of specs/0031 costs: large evidence clips and exports cannot be retrieved, and whole files spike memory. Numbered 0038 because 0032 to 0037 are named in specs/0031 Scope; it lands before 0034.
- 2026-11-15: Approved by Ibrahim Rayamah as drafted ("approve but don't build yet"). Answers to Risks and open questions, as drafted: (1) the 64 GiB default stands, its ceiling to be fixed when the spec is built; (2) no seeking until specs/0035; (3) stays a recorded risk. Implementation is held until the user asks for it.
- 2026-11-15: Revision 2, approved by Ibrahim Rayamah by delegation ("decide those with research and also considering our industry context"), before any code. Research in Context. Decided: the largest declared size defaults to 4 GiB and may be raised to 64 GiB, because the engine's largest real files are event clips of at most 200 seconds (about 100 MB at 1080p, 400 MB at 4K) and exports; single-range `Range` requests move into this spec as VSA-10, because evidence clips are reviewed by seeking, browsers seek with ranges and Safari needs them to play, and pieces make ranges cheap; the slow-disk risk is closed, since board storage reads a piece in well under a second. Implementation stays held until the user asks.
