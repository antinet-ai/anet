# 0075 Home site example: a camera and a power plug on anet

| Field | Value |
|---|---|
| Status | Approved |
| Implements | A runnable example of the inference layer on real devices; AGENTS.md section 2 (no outbound connections unless a spec defines them, authenticate every program), section 3 (the operator decides, every decision explained and logged), section 6 (never act on a machine by itself) |
| Affects | New `engine/crates/anet-objects` (the object-detection task) and its registration in `anet-cli`; new `examples/home-site/` (`agent/`, `web/`, `import/`, `setup-site.sh`, `run.sh`); `.gitignore`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-18 ("yes good" to the detector design, "we need to do this rn ... for a demo"); 2026-11-19 for HOME-14 and HOME-15 ("I want it to be like a real-time video", "we only track humans and dangerous objects hazards , fire") |

## Problem and outcome

A buyer, a vendor or a new engineer cannot see what Antinet does without a factory. Every claim (local inference, decisions with a confidence, a person who confirms, records of it all) stays a slide. A site's shape fits in a home: a camera that gives visual data over RTSP and a power plug that gives energy data over its local API, both read by one computer that runs the models and shows predictions, decisions and control.

The outcome: on this Mac, with the Mercusys camera and the Tapo P115 plug on the home network, one command starts the example. Within a minute it shows the live camera and the plug's live power; within ten minutes it shows the first energy decision from the sensor-pattern task with its confidence, and a camera observation from a local vision-language model; a decision the model is unsure of comes with a local explanation and is confirmed or dismissed in one tap, and that action lands in anet's decision records; the plug turns on or off only when a person taps. Nothing leaves the home network while it runs.

## Intent

Show the anet inference layer end to end on two real home devices, through the engine's own service and SDK, behind an interface taken from the viralweb app.

## Context

Each fact says whether it was measured, read from source or cited.

- **Camera.** Mercusys cameras serve RTSP on port 554 at `rtsp://<ip>:554/stream1` (high quality) and `/stream2` (low quality) once a camera account is made in the Mercusys app under Device Settings > Advanced Settings > Camera Account; ONVIF is on port 2020 (cited, mercusys.com FAQ 1168 and 1190). `ffmpeg` is installed here (`/opt/homebrew/bin/ffmpeg`, measured).
- **Camera timestamps.** The MC200 sends `stream2` steadily, one packet about every 60 ms (16.7 frames a second), but its timestamps are not in order: every 1.4 to 2.5 seconds they step back about 0.4 seconds and later forward again (measured 2026-11-19 with `ffprobe` on the packets: arrival gap median 60 ms and at most 187 ms, timestamp gap up to 374 ms and negative). A reader that trusts them drops the six or seven frames of each step back; the agent's stream showed 12 frames a second with a stall of 0.4 to 0.55 seconds at each step.
- **Plug.** The `tapo` library (`~/Desktop/tapo`, version 0.13.0, Rust core with a Python binding) speaks the plug's local protocol and lists the P115 as supported, with `on`, `off`, `get_device_info`, `get_current_power` and `get_energy_usage` (read from source). The local protocol authenticates with the TP-Link account's email and password; the handshake runs on the local network and needs no internet once the plug is set up (read from source; to be confirmed on the device, see Risks).
- **Sensor task.** `anet serve` registers `anet_sensors::PatternTask` (`anet-cli/src/main.rs`); a case is one sensor's 513 samples, oldest first, with the time of the newest; the task's site settings carry a reference series for the noise floor, urgency bands and scoring modes; the verdict carries a confidence (read from source, specs/0013, specs/0023). Decide, explanation and act are in the Python SDK (`sdk/python`, specs/0055, read from source).
- **Detector.** The vision tier ships YOLOv8n trained on COCO as `prod_X86_9275710_YOLOV8_V1.0.0/model.onnx`: input `images` [1, 3, 640, 640], output `output0` [1, 84, 8400], no suppression in the graph (read from the file). The vision tier itself runs on Linux only; on this Mac only an emulated x86 build exists, five to ten times slower (vision/README.md, specs/0030 notes). The decision runtime (OpenVINO) runs ONNX natively here (specs/0024).
- **Interface.** viralweb's `apps/web` is a Next.js 16 app with about 150 dependencies tied to MySQL, sign-in, billing and object storage (read from source). Its interface lives in `packages/ui` (Button, Card, Dialog, Switch, Select, Input, Table, Spinner and others), the dashboard shell (`app/(org)/dashboard/_components/Navbar`, `Contexts.tsx`), `app/globals.css`, the Tailwind preset and the Neue Montreal fonts (read from source).

## Scope

In:

- `engine/crates/anet-objects`: an object-detection task on the decision loop. A case is a camera name, a frame time and a base64 PNG or JPEG, decoded by `anet-media`, letterboxed to the detector's square; the verdict is the strongest box's label with its score as the confidence (or `nothing` with one minus the strongest score), and each kept box is an attribute.
- `examples/home-site/import/`: imports vendor-signed decision bundles into a stopped site's store as an Engineer, since the service has no import route for them yet.
- `examples/home-site/agent/`: a Python program (uv project, locked) that reads the camera and the plug, sends work to anet through the Python SDK, and serves a small local HTTP API to the screen.
- `examples/home-site/web/`: viralweb's interface layer copied in and stripped: `packages/ui`, the dashboard shell, global CSS, Tailwind preset, fonts and theme switch. Everything tied to sign-in, the database, billing, analytics, storage, video and AI providers is deleted, not stubbed. Three screens: Overview (camera, power, latest decisions), Decisions (the list, each with explanation and Confirm or Dismiss), Devices (connection state and the plug switch).
- One script that starts both, and the setup steps for the anet site (models imported and signed, the task configured, a program key for the agent).

Out:

- The vision tier (`anet serve --vision`), which runs on Linux only today. The detector runs on the decision loop instead.
- A service route to import decision bundles; recorded in TODO.md.
- Fire and smoke. The detector here was trained on COCO, which has no such kind; tracking them needs a detector trained on fire and smoke, imported and signed like this one, after which they are two more tracked kinds in the settings. Recorded in TODO.md.
- Training on the labels. The labels are recorded; the training loop is not built.
- Sign-in on the screen. The screen and the agent listen on `127.0.0.1` only.

## Requirements

- **HOME-1** The agent SHALL read the camera only over RTSP at the address and camera account given in its environment, and the plug only over the tapo local protocol at the address given there.
- **HOME-2** The agent SHALL make no network connection other than to the camera, the plug and the anet socket, and the agent and the screen SHALL listen on `127.0.0.1` only.
- **HOME-3** IF a credential is missing from the environment, THEN the agent SHALL refuse to start and name the missing variable. Credentials SHALL never be written to a log, a record, a file of the example or a response to the screen.
- **HOME-4** The agent SHALL sample the plug's power once a second and, from the first full window on, submit every new 513-sample window to the sensor-pattern task through anet and keep the decision with its label, urgency and confidence.
- **HOME-5** WHILE fewer than 513 samples are held, the screen SHALL show how many are held, and no decision.
- **HOME-6** (withdrawn 2026-11-18: a detector replaces the vision-language model) 
- **HOME-12** The agent SHALL send the newest camera frame to anet's `object-detection` task each time the last detection returns, show every frame as it arrives, and show the boxes, labels and confidence over the live picture.
- **HOME-13** The `object-detection` task SHALL refuse a case whose image is not base64 PNG or JPEG or exceeds the site's pixel bound, and outputs that are not one finite f32 tensor of [1, 4 + labels, anchors]; it SHALL suppress overlapping boxes of one class above the site's overlap limit.
- **HOME-14** The `object-detection` task SHALL report only the kinds of object the site's settings name as tracked: no box, count, answer or confidence SHALL come from another kind. It SHALL refuse settings whose tracked kinds are empty, repeated or not among the detector's labels. The example tracks `person`, `knife` and `scissors`, the people and dangerous objects this detector knows.
- **HOME-15** The agent SHALL pass on every frame the camera sends, in arrival order, whatever the camera's timestamps say, and SHALL neither drop nor repeat a frame to fit a frame rate. IF the camera sends no frame for 10 seconds while its connection stays open, THEN the agent SHALL say so on the screen and connect again.
- **HOME-7** WHEN a decision is shown, the screen SHALL offer Confirm and Dismiss, and WHEN the person taps one, the agent SHALL record it through anet's act route. The explanation SHALL come from anet's explanation route.
- **HOME-8** The plug SHALL change state only when a person taps the switch on the screen. No decision, observation or timer SHALL change it.
- **HOME-9** IF the camera, the plug or anet fails, THEN the screen SHALL show one plain sentence for that source and its last good value with its time, and SHALL never show made-up or default values.
- **HOME-10** The screen SHALL be built from viralweb's copied components, with no sign-in, database, billing, analytics or external font, script or image request.
- **HOME-11** The agent SHALL authenticate to anet with a program key of a role that may decide, explain and act on the sensor task and run chat, and nothing more.

## Verification

| ID | How | Evidence |
|---|---|---|
| HOME-1, 2 | Run with the real devices; list the agent's and the browser's sockets (`lsof -i -P -p`) and the browser's network log | Owed |
| HOME-3 | Agent unit tests | Run 2026-11-18: `uv run --locked pytest` 3 passed (missing variable named, credentials quoted in the URL and absent from the settings' repr, JPEG size read). ffmpeg errors have the URL replaced before logging |
| HOME-4, 5 | Agent unit test of the window buffer; real run until the first decision, with its record read back | Owed |
| HOME-12 | Real run with the camera | Run 2026-11-19 with the MC200 (stream2, 1280×720 at 15 fps): 13 frames a second and 11 to 12 detections a second reach the browser through the screen, boxes drawn over the live picture (bed, bowl, mouse, person). anet alone sustained 17.9 detections a second on a real frame (median 51 ms, p95 96 ms) |
| HOME-13 | `cargo test -p anet-objects` | Run 2026-11-18: 8 passed (letterbox geometry and planes, reference, suppression, verdict and attributes, empty frame, malformed outputs, config and case checks). Through the service on this Mac: a test-video frame gave `person` 0.442 with its box, 49 to 69 ms per decision once the explanation model had loaded |
| HOME-14 | `cargo test -p anet-objects`; real run with untracked objects in view | Run 2026-11-19: 9 passed, with the new test that an untracked kind gives no box, answer or confidence and that empty, repeated and unknown tracked kinds are refused. Real run tracking `person`, `knife`, `scissors`: a frame with furniture and no person answered `nothing` at 0.98 with no box, where the run before drew `bowl` and `mouse`. A real knife or scissors in view is owed |
| HOME-15 | Real run: frames a second and the longest gap at the agent and through the screen, against the camera's packets | Run 2026-11-19. Camera packets: 15 a second, gap median 60 ms, p95 119 to 128 ms. Before: 12 frames a second through the screen, gap p95 407 ms, a stall of 0.4 to 0.55 s every 1.4 to 2.5 s. After, 30 s through the screen: 14 to 17 frames every second, gap median 61 ms, p95 118 ms, longest 338 ms; detections 13 to 16 a second (9 to 10 for three seconds). Painted frames counted in the browser for 40 s: 14 to 17 every second, gap median 67 ms, p95 117 ms, longest 150 ms. After the freeze fix, 660 s through the screen on one ffmpeg process: 12 to 17 frames every second, mean 14.99, gap median 61 ms, p95 119 ms, longest 477 ms, no line on ffmpeg's error stream. ffmpeg stopped by hand (`kill -STOP`): after 10 s the camera's source read "The camera sent no picture for 10 seconds." and a new ffmpeg was sending frames 9 s later |
| HOME-7 | Real run: confirm one decision, read it back from `/v1/records` | Owed |
| HOME-8 | Code review (one call site for on and off) and a real tap | Owed |
| HOME-9 | Real run: unplug the camera, power off the plug, stop anet; read the screen | Owed |
| HOME-10 | `next build`; dependency list; browser network log on load | `next build` run 2026-11-18: five routes, TypeScript clean. 12 runtime dependencies, none for sign-in, database, billing or analytics; fonts are local files. Network log owed with the real run |
| HOME-11 | The role grants listed; a call outside it refused | Owed |

## Design

- **Detector on the decision loop, not the vision tier.** The vision tier needs Linux; on this Mac it would run emulated. The decision loop already gives a confidence, a record per frame, the explanation for unsure cases and the operator's action, so the detector became one more task beside the sensor-pattern task. Boxes are given in the detector's square because `interpret` sees only outputs; the screen maps them back with the frame size.
- **Tracked kinds in the task, not on the screen.** A filter on the screen would leave every bowl and mouse in the records and in the answer's label and confidence. The task takes `tracked_labels`, a subset of its labels, and scores each anchor over those kinds only, so the records, the answer and the screen agree. The confidence that nothing is there is one minus the strongest tracked score.
- **Arrival order, not camera time.** ffmpeg stamps each packet with the clock at arrival (`-use_wallclock_as_timestamps 1`) and writes every decoded frame (`-fps_mode passthrough`). The encoder keeps the stream's fine time base (`-enc_time_base demux`): on the default, one tick a frame, two frames inside one tick get the same time and ffmpeg reports an error for each. The agent reads ffmpeg's errors as they come and ends a stream that goes quiet; the first version of this change did neither, the unread errors filled the pipe after about nine minutes and ffmpeg stopped sending frames while still running (found 2026-11-19 from the frozen screen). Rejected: reordering by the camera's timestamps, which would show frames out of order and add 0.4 seconds of delay.
- **Agent in Python.** The Python SDK is the only SDK with the decision loop today, and the tapo library has a Python binding, so one small process does data collection and inference calls. FastAPI on uvicorn serves the screen; frames come from one long-lived `ffmpeg` reading `stream2` and writing the latest JPEG. Rejected: a Rust agent (`anet-client` has no decision calls yet), and putting the agent inside the Next.js server (no tapo binding for Node).
- **Screen from viralweb, not rebuilt.** The user's direction: take the existing interface code and change it. Only the interface layer comes over; the app's data layer cannot run without its database and services.
- **Noise floor.** The first full window, taken while the plug's load runs normally, becomes the task's reference series through the site settings; the bands start at the values of specs/0013's tests and are shown as settings, not hidden.
- **Models.** The sensor scorer is the TSPulse export (`models/sensor-pattern`), the detector the vision tier's YOLOv8n, both signed with a vendor key made for the example. The explanation model is Qwen3-4B Q4_K_M, imported and signed by the site.
- **Reversible.** The example sits outside the engine and can be deleted whole.

## Risks and open questions

- Whether the P115's local handshake works with the internet unplugged is unverified until tried on the device.
- Every camera frame is a decision record, one a second; a day is 86,400 records. The site's retention schedule applies; a rate setting may be wanted.
- The power of a home plug is mostly flat or steps; the task may flag every step. That is what the example shows, and Dismiss records it.
- The camera account and the TP-Link password must be typed into the environment by the person, never by an agent.

## Status log

- 2026-11-18: Draft.
- 2026-11-18: Changed to a detector on the decision loop and approved by Ibrahim Rayamah for the demo.
- 2026-11-19: HOME-14 (tracked kinds) and HOME-15 (every frame, in arrival order) added on Ibrahim Rayamah's direction, after measuring the camera's timestamps.
- 2026-11-23: `examples/home-site` removed from this repository. The example lives on as roomnet (`github.com/iBz-04/roomnet`, folder `app/`), which installs anet, `anet-sign` and the signed models from the public release page (specs/0079, specs/0086) and needs no checkout of this repository. Owed checks of this spec move with it.
