# scenario-bench

`scenario-bench` is the AnetVision scenario task load-testing tool. It runs on a control PC and uses the device HTTP API to import the algorithm layout, prepare video channels, bind tasks, add concurrent load in steps, sample runtime metrics and write reports.

Its goal is a reproducible, explainable capacity-limit conclusion, for example: "for this device, software version, algorithm layout and input video, the capacity limit is 15 channels; 16 channels failed because the average discard rate exceeded the threshold."

For the design background see [docs/guide/scenario-benchmark-design.md](../../docs/guide/scenario-benchmark-design.md).

## Requirements

- Node.js >= 20
- The control PC can reach the Web/API address of the device under test
- The target scenario task has been laid out in the AnetVision Web page and its algorithm layout template exported
- The scenario package contains the exported algorithm layout template and the input video

Install dependencies:

```bash
cd tools/scenario-bench
npm install
```

## Quick start

Run `doctor` first to confirm that the scenario package, video, output directory and device login are all in order:

```bash
node src/cli.js doctor \
  --scenario scenarios/no-helmet-99898-fps5-20260630 \
  --output reports/no-helmet-99898-fps5-host22 \
  --device http://192.168.0.22 \
  --user admin \
  --password admin
```

In automated environments, pass a short-lived device token through an environment variable so credentials stay out of the shell history and the reports:

```bash
export ANET_VISION_BENCH_TOKEN='<short-lived-token>'
node src/cli.js doctor \
  --scenario scenarios/no-helmet-99898-fps5-20260630 \
  --device http://192.168.0.22 \
  --token-env ANET_VISION_BENCH_TOKEN
```

Once the checks pass, run the load test:

```bash
node src/cli.js run \
  --device http://192.168.0.22 \
  --user admin \
  --password admin \
  --scenario scenarios/no-helmet-99898-fps5-20260630 \
  --output reports/no-helmet-99898-fps5-host22 \
  --cleanup \
  --verbose
```

The output directory contains:

| File | Description |
| --- | --- |
| `report.html` | Human-readable report with the capacity conclusion, evaluation criteria, channel results and threshold details |
| `summary.json` | Machine-readable summary, suited to batch aggregation or version comparison |
| `metrics.json` | Full sample data, with per-tick channel metrics and hardware resources |
| `metrics.partial.json` | Temporary sample file updated every 30 seconds during the run; it covers abnormal interruptions without letting evidence writes disturb the sampling period |

During a long stability run you can audit the temporary samples at read-only checkpoints. A checkpoint never stops the task, and it never reports "duration not yet reached" as a pass:

```bash
node src/cli.js checkpoint \
  --input reports/rk3576-12h/metrics.partial.json \
  --identity reports/rk3576-12h/identity.txt \
  --output reports/rk3576-12h/checkpoint-12h.json \
  --gate-hours 12 \
  --max-gap-sec 120 \
  --min-fps-ratio 0.9 \
  --expected-preview-streams 4 \
  --expected-decoder-backend rockchip-mpp-rga \
  --expected-encoder-backend rockchip-mpp-rga \
  --min-rga-bound-native-int8-frames 1 \
  --min-rknn-mpp-dmabuf-frames 1 \
  --min-rknn-rga-crop-dmabuf-frames 1 \
  --max-rga-bound-requantize-avg-ms 2
```

There are only three outcomes: `IN_PROGRESS` means the duration has not been reached and every other gate is fine (exit code 3); `FAIL` means continuity, load, resources or the native media path failed (exit code 1); `PASS` is produced only when the duration is reached and every required check passes (exit code 0). `gate-hours` starts counting from the first observation where the target channel count, active channel count and unique channel count all reach the configured load; login, connection setup and the partial ramp count only toward `runAgeSec`, not toward the `fullLoadCoverageSec` used for acceptance. The audit covers sampling gaps and freshness, a fixed channel count, per-channel FPS and dropped frames, CPU/memory/disk, memory pool growth, MPP/RGA/RKNN failures and counter rollbacks, deferred copy-out accounting, the OSD/encode/publish frame flow and SRS publish streams. For the native RKNN path it can also require MPP DMA-BUF input, classification-crop DMA-BUF, INT8 direct binding on every forward pass and the average time of the required sign-bit conversion. The SHA-256 of the input and candidate identity files is written into the result.

## Creating a scenario package

A scenario package depends on an algorithm layout template exported beforehand. The tool does not generate this template: lay out the scenario task once in the AnetVision Web page, then export it from the platform.

Recommended flow:

1. On the device under test, or a device with the same software version, create the target scenario task in the Web page.
2. Configure the algorithm flow, atomic capabilities, thresholds, FPS, alarm nodes, schedule and other business parameters.
3. Confirm the task runs correctly on a single video channel.
4. Export the algorithm layout template from the platform and save it as `algorithm-template.json`.
5. Use `init-scenario` to assemble the template, input video and load steps into a scenario package.

Before the load test starts, `scenario-bench` calls `algorithm/layout/save` to import this exported layout template into the device under test. The same scenario package can therefore be reused to compare devices of the same model or software version; if the algorithm version, layout structure or business parameters change, export the template again.

`init-scenario` builds a scenario package from the exported algorithm template and a video:

```bash
node src/cli.js init-scenario \
  --name my-scenario \
  --template C:/path/to/algorithm-template.json \
  --video C:/path/to/input.mp4 \
  --output scenarios/my-scenario \
  --display-name "No Safety Helmet Detection - fps5" \
  --algorithm-id 99898 \
  --schedule-id e89c6c6385e5454b35cde0d1653vg
```

Run this right after generating it:

```bash
node src/cli.js doctor --scenario scenarios/my-scenario --output reports/my-scenario
```

## Scenario package layout

A scenario package is a directory, and `scenario.yml` is its only configuration entry point. Single-task and multi-task scenarios use the same model: a single task is just a `tasks` list with one element.

| File | Description |
| --- | --- |
| `scenario.yml` | Scenario name, channel pool, task list, capacity scan range and thresholds |
| `algorithm-template.json` or another template JSON | Algorithm layout template exported from the platform; each task can name its own template |
| `*.mp4` | Local input video for `local` mode |

`scenario.yml` example:

```yaml
name: "no-helmet-99898-fps5"
displayName: "No Safety Helmet Detection (algorithm 99898, fps5)"
sampleIntervalSec: 3

channels:
  mode: local
  repeatCount: 0
  sources:
    - name: "no-helmet-01"
      file: "LX0000000007.mp4"

tasks:
  - id: no-helmet
    displayName: No Safety Helmet Detection
    type: cv
    algorithmId: "99898"
    scheduleId: "e89c6c6385e5454b35cde0d1653vg"
    template: algorithm-template.json

loadProfile:
  - channels: 1
    holdSec: 30
  - channels: 24
    holdSec: 30

thresholds:
  pass:
    maxCriticalPathLatencyMs: 200
    maxDetectorLatencyMs: 150
    avgDiscardRate: 0.05
    maxPacketDiscardRate: 0.01
```

The default run mode is `--profile capacity`: the tool expands `loadProfile` into a contiguous channel scan. The configuration above scans up to 24 channels, running `1,2,3,...,24`. `holdSec` takes the hold time of the neighbouring configured step; in a normal scenario keep them all equal. If a step omits `holdSec`, the tool fills in a default by workload type: 30s for pure CV scenarios and 60s for scenarios with a VLM task. An explicit value always wins.

Core semantics:

- `channels` defines the channel pool and video sources; `repeatCount: 0` loops the local video.
- `tasks` defines the algorithm tasks that can be bound to channels; each task has its own algorithm template, schedule and task type.
- The tool parses templates automatically: a template with `DA_00003`/`PDA_00003` is recognized as an observable VLM task,
  with no manual `type` change.
- `BA_00004.enableLlmReview=1` is a nested review inside the alarm node. RunningDetail does not expose
  the count or duration of that internal call, so the tool refuses such scenarios before the run instead of falling back to detector
  metrics and producing a report that looks normal but is wrong.
- `bindings` is optional and defines the task-to-channel binding matrix; when omitted, every task binds to every channel in the current step.
- Single-task and multi-task runs share one execution path: import all task templates -> create the channel pool -> add channels step by step -> batch-bind tasks per the binding matrix -> sample -> evaluate -> write the report.

`bindings[].channels` accepts:

| Form | Meaning |
| --- | --- |
| `all` | Bind every channel in the current step |
| `[1, 2, 3]` | Bind channels 1, 2 and 3 (1-based) |
| `{ from: 1, to: 8 }` | Bind channels 1 through 8 |

The report gives both an overall capacity conclusion and a per-task summary. Overall capacity still means "the maximum number of channels this workload sustains stably under the current thresholds"; the per-task summary shows which task becomes the bottleneck first in a multi-task load test.

### Task strategies and VLM

`tasks[].type` selects the evaluation strategy:

| type | Strategy | Default criteria |
| --- | --- | --- |
| `cv` | Classic vision algorithm | Detection/critical path latency and discard rate; the runtime FPS fuse trips at half the 1-channel baseline |
| `vlm` | Vision-language model analysis | Analysis FPS attainment rate, sample missing rate and optional end-to-end latency; no baseline-halving at runtime |

A template with `DA_00003`/`PDA_00003` is recognized as VLM automatically; if that node configures `fps`, the tool
extracts it as `targetFps`. When the template has none, give it explicitly, for example 0.2fps:

```yaml
tasks:
  - id: vlm
    displayName: 0.8B VLM analysis
    type: vlm
    algorithmId: "12345"
    scheduleId: "e89c6c6385e5454b35cde0d1653vg"
    template: vlm-template.json
    targetFps: 0.2

thresholds:
  taskTypes:
    vlm:
      minFpsRatio: 0.8
      maxMissingRate: 0
      maxEndToEndLatencyMs: 30000
      avgDiscardRate: 0.05
```

In `local` mode, a direct VLM task injects `targetFps` as `param.videoReadFps`,
so demux pulls frames at the analysis rate and a model running at around 0.1fps is not flooded by the source video's native frame rate.
When a VLM scenario omits `loadProfile[].holdSec`, the hold defaults to 60s, which leaves enough observation time for model loading, low-frequency inference completion counts and stable-window statistics; for longer steady-state runs set 120s or more explicitly.

Thresholds merge in this order: strategy defaults -> `thresholds.pass` -> `thresholds.taskTypes.<type>` or `thresholds.strategies.<type>` -> `thresholds.tasks.<taskId>`. CV and VLM can therefore use different rules within one workload. VLM does not inherit the global `maxDetectorLatencyMs`, `maxCriticalPathLatencyMs` or `maxAvgNodeLatencyMs`; configure end-to-end latency explicitly under `taskTypes.vlm` or `tasks.<taskId>`.

## Commands

### `doctor`

Pre-run checks. By default it checks the local environment and the scenario package; given device parameters, it also checks device login and device information.

```bash
node src/cli.js doctor --scenario <dir> [--output <dir>] [--device <url> --user <u> --password <p>]
```

Checks include:

- Node.js version
- `scenario.yml`, the algorithm template and the local video files
- Algorithm ID, target FPS, video mode and concurrency steps
- The `layout/save` payload can be built
- The local video files exist
- The output directory is writable
- Device login and device information query

### `run`

Runs the full load test.

```bash
node src/cli.js run --device <url> --user <u> --password <p> --scenario <dir> --output <dir> [options]
```

Common options:

| Option | Description |
| --- | --- |
| `--cleanup` | Delete the channels created by this run when it ends; recommended |
| `--verbose` | Log every sample, for troubleshooting |
| `--skip-import` | Skip `algorithm/layout/save`; use only when the layout already exists on the device |
| `--no-reuse` | Never reuse existing bench channels; always create new ones |
| `--profile <mode>` | `capacity` (default) scans channel counts contiguously up to the limit; `configured` runs the steps exactly as written in `scenario.yml` |
| `--ramp-batch-size <n>` | Channels added per ramp batch, default 1 |
| `--ramp-batch-delay-sec <n>` | Delay between ramp batches, default 15 seconds |
| `--token-env <name>` | Read a short-lived token from the named environment variable; use either this or `--user/--password` |
| `--preview <mode>` | `none`, `raw` or `algorithm`; default `none` |
| `--preview-streams <n\|all>` | Number of channels per step with preview enabled; default all |
| `--preview-clients <n>` | Concurrent decoding clients per preview stream; default 1 |
| `--media-base <url>` | HTTP-FLV service base URL; required when preview is enabled |
| `--srs-api <url>` | SRS API base URL, used to collect publish stream and client counts |

When real preview clients are enabled, the tool runs an `ffmpeg -version` preflight before device login, layout import and channel creation;
the dedicated `preview` command also preflights `ffprobe`. If either is missing or
not executable the run fails immediately, so test-environment problems surface before the device holds temporary configuration.

### Preview load matrix

Formal acceptance should cover at least these four loads. They isolate, in turn, the algorithm baseline, the single-channel media cost, the media cost that grows with channel count, and the cost of distributing one stream to several clients:

| Mode | Options | What it verifies |
| --- | --- | --- |
| A | `--preview none` | Algorithm capacity baseline, without the preview path |
| B | `--preview algorithm --preview-streams 1 --preview-clients 1` | Decode, OSD, encode and publish cost of one algorithm preview |
| C | `--preview algorithm --preview-streams all --preview-clients 1` | Preview on every channel; run at 1/4/8/target-limit channels |
| D | `--preview algorithm --preview-streams 1 --preview-clients 4` | Multi-client playback of one stream and SRS distribution |

Example:

```bash
node src/cli.js run \
  --device http://192.168.0.22 \
  --token-env ANET_VISION_BENCH_TOKEN \
  --scenario scenarios/my-scenario \
  --output reports/my-scenario-preview-d \
  --profile configured \
  --preview algorithm \
  --preview-streams 1 \
  --preview-clients 4 \
  --media-base http://192.168.0.22:18088 \
  --srs-api http://192.168.0.22:1985 \
  --cleanup
```

### `preview`

Runs the dedicated media acceptance check on a deterministic test channel that is already running. The command really probes and decodes HTTP-FLV instead of only checking API return values. It covers H.264 encoding, resolution, frame and timestamp continuity, algorithm OSD pixel differences, multiple clients on one stream, SRS publish/client counts, front-end disconnect and back-end stop, resource release, invalid channels and algorithms, and optionally repeated start/stop of one stream.

```bash
node src/cli.js preview \
  --device http://192.168.0.22 \
  --token-env ANET_VISION_BENCH_TOKEN \
  --channel LX0000000007 \
  --algorithm 7463 \
  --mode both \
  --media-base http://192.168.0.22:18088 \
  --srs-api http://192.168.0.22:1985 \
  --clients 4 \
  --lifecycle-iterations 1000 \
  --min-overlay-pixel-delta 1 \
  --output reports/preview-validation
```

The output contains `preview-validation.json`, `preview-validation.md` and PPM captures of representative raw and algorithm frames. The command cleans up by default; after acceptance, still confirm that `activePreviewStreams` and `activePreviewPublishers` are back at their baseline.

### `init-scenario`

Creates a new scenario package.

```bash
node src/cli.js init-scenario --name <name> --template <algorithm-template.json> --video <file> [options]
```

Common options:

| Option | Description |
| --- | --- |
| `--output <dir>` | New scenario directory, default `scenarios/<name>` |
| `--display-name <name>` | Display name in the report |
| `--algorithm-id <id>` | Algorithm ID; derived from the template when omitted |
| `--schedule-id <id>` | Schedule ID |
| `--target-fps <n>` | Written to `tasks[].targetFps` when the template does not expose a target FPS |

`init-scenario` recognizes direct VLM nodes (`DA_00003`/`PDA_00003`) in the template: a VLM scenario gets `type: vlm` and a default step hold of 60s; other CV scenarios default to 30s.

## Evaluation criteria

The report is built around the channel-count limit. The default `capacity` mode starts at 1 channel, adds one channel at a time and holds while sampling, until it reaches the configured limit or a failure or fuse trips.

| Concept | Meaning |
| --- | --- |
| Capacity limit | The last contiguous channel count that ran completely with every report threshold PASS |
| Channel PASS/FAIL | Verdict for one channel count against the `thresholds` in `scenario.yml` |
| Bottleneck stop | Runtime protection fuse that stops adding load before the device becomes unusable |
| Baseline FPS | Minimum processing FPS in the stable window of step 1; detection throughput for CV, inference completion throughput for direct VLM |

For example, in one run:

- 1-15 channels all PASS
- At 16 channels the average discard rate is `0.0418 > 0.02`, so 16 channels FAIL
- The tool stops adding load

The accurate conclusion is then "capacity limit 15 channels". The failing channel count and its reasons stay in the report details.

To run only the steps listed in `scenario.yml`, use `--profile configured` explicitly. That mode can only report the verified configured points, not a contiguous capacity limit.

## Metric aggregation

Each step samples continuously. To reduce transient jitter right after channels are bound, the report summary uses only the samples from the second half of each step as the stable window.

Main metric definitions:

| Metric | Aggregation |
| --- | --- |
| Processing FPS | Detection throughput for CV tasks; for direct VLM tasks, inference completion throughput from the difference in cumulative completions over the stable window, so a low-frequency task is not misjudged by a single 0 FPS sample |
| Detection FPS | Upstream CV detection throughput; diagnostic only, never used as the processing throughput of a VLM task |
| VLM average latency | `durationAvgUs` of the Qwen3VL node in RunningDetail, converted to milliseconds |
| Average discard rate | Mean discard rate of each channel over its stable window, then averaged across channels; the report PASS/FAIL uses this value |
| Worst channel discard rate | Mean discard rate of each channel over its stable window, then the maximum across channels; helps locate a single bad channel, not used for the default capacity verdict |
| Detection node latency | Mean within each channel's stable window, then the maximum across channels |
| Critical path latency | For CV: decode, detection, tracking, classification and judgment; direct VLM tasks also add the Qwen3VL node's average time |
| NPU/CPU/memory peak | Hardware resource peak within the stable window |
| Media stage time | Preprocess, inference, postprocess, OSD and publish time from differences of cumulative counters |
| First frame time | Average and maximum time from preview publisher start to the first published frame |
| Preview lifecycle | Peak active preview streams/publishers, peak raw/algorithm previews, and start/stop/failure count deltas |
| SRS distribution | Peak active publish streams and playback clients |

Media stage metrics come from the platform-neutral cumulative counters in `QueryHardwareResource.resData.accelerator`. The report takes the difference between the first and last sample of each stable window and shows missing values explicitly; missing telemetry is never disguised as 0. Reports with preview enabled also include a media stage table that separates algorithm inference, OSD, publishing and SRS distribution.

The report PASS/FAIL uses the `thresholds` in `scenario.yml`. The runtime bottleneck stop uses separate protection rules; typical rules are:

- Minimum stable-window FPS below 50% of the step-1 baseline
- Runtime channel average discard rate above 5% for consecutive samples
- CPU, NPU or memory high for consecutive samples

VLM mode also validates the data: when direct VLM node telemetry is missing, it does not fall back to the upstream detector
metrics to report PASS. Because the platform interface cannot observe the review embedded in `BA_00004`, ScenarioBench refuses
to run such scenarios and states why.

## Input modes

`local` mode is the main supported mode: the tool uploads a local video to the device, then creates a local video channel. It suits capacity benchmarks because the input is fixed, which keeps comparisons across versions and devices stable.

`rtsp-fidelity` and `rtsp-deterministic` are reserved modes for later extension to production RTSP fidelity or controlled RTSP push streams.

## Layout import

By default a run calls `algorithm/layout/save` to import `algorithm-template.json` into the device. This file should come from the export package of a scenario task already configured in the Web page, and holds the algorithm flow, atomic capabilities, node parameters and task configuration. The tool never designs or generates an algorithm flow; it only imports an existing layout and load-tests it.

The tool normalizes the payload of the platform-exported template where needed, for example converting `algorithmCategory` and `algorithmUsage` to strings to match the back-end DTO.

Use `--skip-import` only when you have confirmed that the layout already exists on the device. If the import is skipped and the device has no such layout, task binding may fail and the samples will lack valid data.

## Recommendations

- Run `doctor` before every formal load test.
- Use `--cleanup` for formal load tests so leftover channels do not affect later tests.
- Use a separate output directory for each device, software version, algorithm template or input video.
- When citing results, prefer `summary.json` and the conclusion at the top of `report.html`.
- For version trend comparisons, aggregate `summary.json`; do not parse the HTML.

## Video sample algorithm measurement (anet-vision-accuracy, protocol v4)

`anet-vision-accuracy` does one thing: it sends video samples to a real AnetVision device and, from the persisted events, counts
the positive hit rate, the negative no-alarm rate and the PASS/FAIL of each sample. It is not a frame-level annotation tool; it does not compute
Precision, Recall, F1 or mAP, and it does not act as a product gate, baseline approval or release certification.

### Preparing a suite

Private suites and videos live outside the repository. The repository only provides
the schema and anonymized examples under `accuracy/schema/` and `accuracy/examples/`. A draft can be generated from a legacy folder layout:

```bash
node src/accuracy-cli.js init-suite \
  --input-root /private/dataset \
  --output /private/suite-draft \
  --target-chip bm1688
```

The draft never creates fake taskConfig files and never guesses algorithm or schedule IDs. After filling in those device-required values, rename
`suite.draft.yml` to `suite.yml`. Each case needs a relative video path, a SHA-256 and an event expectation:

```json
{"id":"helmet-positive-0001","task":"no-helmet","file":"videos/no-helmet/positive-0001.mp4","sha256":"<sha256>","expectation":{"minEvents":1},"tags":["quick"]}
```

Positive samples usually use `minEvents: 1` and negative samples `maxEvents: 0`. A suite needs no gates or
trial policy; old suites may keep those two fields, but they are ignored at run time.

### Checking and running

```bash
export ANET_VISION_ACCURACY_TOKEN='<short-lived-token>'

node src/accuracy-cli.js doctor \
  --profile full \
  --concurrency 4 \
  --suite /private/suite/suite.yml \
  --data-root /private/dataset \
  --target-chip bm1688 \
  --device "${ANET_VISION_DEVICE_URL}" \
  --token-env ANET_VISION_ACCURACY_TOKEN

node src/accuracy-cli.js run \
  --profile full \
  --concurrency 4 \
  --suite /private/suite/suite.yml \
  --data-root /private/dataset \
  --target-chip bm1688 \
  --device "${ANET_VISION_DEVICE_URL}" \
  --token-env ANET_VISION_ACCURACY_TOKEN \
  --output /private/runs/helmet-v1
```

`--user <account> --password-stdin` also works. The command does not accept a plain-text `--password`.

`doctor` preflights only the samples actually selected, and checks video readability, hashes, device login, algorithm, schedule, upload space
and Event/Page. Existing `acc-*` objects on the device only raise a warning and do not stop measurement on new unique channels.

Each sample gets one valid result. Infrastructure ERRORs can be retried per the suite default, but an algorithm FAIL is never
run a second time automatically; the FAIL itself is the data being counted. Hit rates use only valid PASS/FAIL, and ERROR is shown separately.
A complete measurement exits 0 even with FAILs; it exits 2 only when the measurement cannot be completed
or strict trial cleanup fails.

`--profile quick` selects representative samples tagged `quick`, and `--profile full` runs the full selection.
`--case`, `--task` and `--tag` filter directly. Concurrency defaults to 4 and can be 1, 2 or 4; it parallelizes only CV cases,
and VLM always runs one at a time after CV completes. Concurrency never changes result eligibility, because the tool has no eligibility or baseline concept.

Each trial uses a unique channel, waits for Decode/Detector readiness and reads events from Event/Page within the observation window,
then filters again by channel, algorithm and time and removes duplicates. It may finish early once an irreversible conclusion is reached, but still waits for the event set to settle.
Every trial deletes its own task and channel and checks that they are gone; a cleanup failure makes that case ERROR.

The early-stop check is controlled by `defaults.earlyStopPollIntervalSec`, default 1 second; an explicit value in the suite takes precedence.

### Results

Each run writes:

| File | Description |
| --- | --- |
| `run.private.json` | Full cases, trials, events, actual configuration hashes and cleanup results |
| `run.partial.json` | Rate-limited atomic resume checkpoint; holds the result hash once complete |
| `summary.json` | Anonymized samples, algorithms, configuration, micro/macro metrics and timings |
| `report.html` | Result report viewable offline |
| `integrity.json` | Hash list of the generated files and images |
| `artifacts/alerts/` | Alarm images, stored by content hash when present |

`run.private.json` and `summary.json` are saved first. A failure in summary validation, HTML or integrity generation only warns
and never erases a completed measurement. The summary contains no passwords, tokens, device addresses, serial numbers, internal channel IDs, absolute paths
or alarm URLs.

### Comparison and threshold diagnostics

Compare several measurements of the same selected videos:

```bash
node src/accuracy-cli.js compare \
  --reference /private/runs/reference/summary.json \
  --candidate /private/runs/algorithm-b/summary.json \
  --candidate /private/runs/concurrency-2/summary.json \
  --output /private/comparisons/algorithm-and-speed
```

Comparison requires only that the selected video samples match. Algorithm ID, actual taskConfig hash, concurrency, software version, source mode,
target chip and tool version are all shown as dimensions of change, never as grounds to refuse the comparison. The output is
`comparison.json`, `report.html` and `integrity.json`.

`render` redraws a report offline from `summary.json`. `diagnose-threshold` scans the thresholds the suite lists explicitly for any measured FAIL
case; it runs each value three times to show whether it is stable or flaky, but never changes the suite,
the device default configuration or the formal measurement results.

`local` uploads the original video directly and is the default path. `rtsp-deterministic` is an optional dedicated check of the ingest path;
the comparison tool shows source-mode differences explicitly and never turns them into a product eligibility restriction.

## Current limitations

- Mainly `local` video mode has been verified so far.
- Reports are static HTML and do not yet include resource charts.
- Business closed-loop checks such as events, MQTT and HTTP push are not yet part of the default verdict.
- `metrics.json` is large; it suits programmatic analysis rather than direct reading.
