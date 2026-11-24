---
title: Reproducible Scenario Task Benchmark Tool Design
description: Design of a performance and stability benchmark tool for AnetVision scenario tasks, covering the control PC architecture, scenario package format, execution flow, API reuse, report output and implementation plan.
prev:
  text: Test Scope and Cases
  link: /guide/test-cases
next: false
---

# Reproducible Scenario Task Benchmark Tool Design

## 1. Background and Goals

AnetVision already has unit tests, CI build checks, a push test service for its interfaces, and the performance and stability requirements defined in the test case document. For real business scenarios, however, such as phone-use detection, tripwire detection, hard-hat detection and area intrusion, there is still no benchmark tool that is reproducible, comparable and able to generate reports automatically.

This design proposes a benchmark tool for scenario tasks. The tool runs on a control PC and drives the edge device through the existing HTTP API, the MQTT/HTTP push capability and the video source controls.

The goal is not to build another full configuration platform, but to build a reproducible test flow around exported scenario task templates:

```text
Scenario template + video samples + concurrency steps + metric sampling + automatic verdict + report output
```

## 2. Overall Architecture

The benchmark tool should run on a control PC, not on the edge device.

```text
Control PC
  ├─ scenario-bench benchmark tool
  ├─ Test video / RTSP streamer
  ├─ HTTP/MQTT event receiver
  ├─ Report generator
  └─ Scenario package and report archive

        HTTP API / MQTT / RTSP

Edge device AnetVision
  ├─ anet-vision
  ├─ Web/API service
  ├─ Scenario task execution
  ├─ Model inference and event reporting
  └─ Hardware resource sampling
```

The control PC handles benchmark orchestration, video source preparation, event reception and report generation. The edge device only runs the AnetVision services and model tasks, so the benchmark tool's own resource use does not distort the device's performance data.

## 3. Runtime Boundaries

### The control PC is responsible for

- Unpacking and parsing the exported scenario package.
- Importing or updating the pipeline layout template.
- Creating or reusing video channels.
- Binding the same scenario task to many channels in one batch.
- Starting and stopping tasks according to the load steps.
- Periodically sampling task running details and hardware resources.
- Receiving HTTP/MQTT alarm events.
- Generating JSON and HTML test reports, leaving room for XLSX and chart reports later.

### The edge device is responsible for

- Serving the AnetVision HTTP API.
- Running the video ingest, decode, inference, OSD and event reporting pipeline.
- Serving task running details at `/gtw/vision/Task/RunningDetail`.
- Serving hardware resource metrics at `/gtw/vision/System/QueryHardwareResource`.
- Pushing events to the HTTP/MQTT receiver on the control PC.

## 4. Scenario Package Format

A reproducible benchmark scenario should be defined as a directory, not as a single exported JSON file.

```text
scenarios/play-phone/
  algorithm-template.json
  scenario.yml
  play-phone.mp4
```

### Algorithm template JSON

This file comes from a scenario task or pipeline layout package exported by the system. For example, the "phone-use detection" export contains:

- `algorithmCode`
- `algorithmName`
- `algorithmCategory`
- `algorithmUsage`
- `algorithmMetadata`
- `algorithmProcessdata`
- `atomicList`
- `confVersionId`
- `confVersionName`
- `remark`

These fields map directly onto the existing layout save endpoint `/gtw/vision/algorithm/layout/save`.

### scenario.yml

`scenario.yml` is the single configuration entry point. It describes the channel pool, the task list, the capacity sweep range and the verdict thresholds. Single-task and multi-task runs use the same model; a single-task run simply has one element in `tasks`.

```yaml
name: play-phone
displayName: Phone-use detection
sampleIntervalSec: 5

channels:
  mode: local
  repeatCount: 0
  sources:
    - name: play-phone-01
      file: play-phone.mp4

tasks:
  - id: play-phone
    displayName: Phone-use detection
    type: cv
    algorithmId: "22"
    scheduleId: "e89c6c6385e5454b35cde0d1653vg"
    template: algorithm-template.json

loadProfile:
  - channels: 1
    holdSec: 60
  - channels: 4
    holdSec: 120
  - channels: 8
    holdSec: 120
  - channels: 16
    holdSec: 600

thresholds:
  pass:
    maxCriticalPathLatencyMs: 200
    maxDetectorLatencyMs: 150
    avgDiscardRate: 0.02
    maxPacketDiscardRate: 0.01
```

### Input modes

`channels.mode` describes where the video comes from. There are three modes, each serving a different test purpose rather than being better or worse than the others.

::: tip Measured findings on the frame rate baseline
`configObject.params.fps` on the `AA_00001` node of the layout template (for example `3`) is the frame-sampling throttle of the model node. On real hardware in `local` mode, however, the local file is **decoded and pushed at the source video's native frame rate, at full speed** (about 42 fps measured, while the layout sets fps=3); the model node's fps throttle does not take effect at the demux layer. Therefore:

- For CV tasks, `targetFps` (the layout value) is still the denominator of `minFpsRatio`, but in local mode it means a **lower-bound baseline** (measured fps is always far above it, the ratio is usually ≫ 1 and the threshold always passes; it only serves as a safety net to catch the case where the task cannot run at all).
- For direct VLM tasks, the tool injects `targetFps` as `param.videoReadFps` (`CHANNEL_SOURCE_FPS` in `Keys.h`), so demux reads frames at the analysis rate and tasks running at around 0.1 fps are not flooded by the source video's native frame rate.
- For workloads that include a VLM, `loadProfile[].holdSec` defaults to 60 s when omitted; pure CV workloads still default to 30 s. Explicit settings always take precedence; for example, write 120 s when a longer steady-state window is needed.
- CV capacity is still judged mainly by **whether measured fps drops and the discard rate rises as the channel count grows**; VLM capacity is judged by completed-inference throughput within the steady window, the sampling-miss rate and, optionally, end-to-end latency.
:::

| mode | Purpose | Covers | Does not cover | Verdict focus |
| --- | --- | --- | --- | --- |
| `local` | Short capacity baseline, reproducible comparison (MVP default) | NPU/CPU/application memory/model memory, eMMC, short-term pipeline stability | RTSP ingest resilience, long-run loops, `packetDiscardUtilization` (always 0) | FPS ceiling, discard rate, resource curves |
| `rtsp-fidelity` | Production-fidelity validation | RTSP decoding, packet loss, stream drop and reconnect, network resilience | Input reproducibility (affected by the network and source, weak for comparison) | Packet loss rate, reconnect count, ingest stability |
| `rtsp-deterministic` | Reproducible and uses the network ingest path (a compromise) | Local files packaged as RTSP through ffmpeg/MediaMTX: controlled content over the full network ingest path | Busy/idle fluctuation of real cameras | Both capacity metrics and ingest metrics |

Recommendations:

- `local`: the only mode for the MVP and for routine short regression runs. Inputs are identical, so cross-version and cross-device comparisons are valid, with no network jitter as a confounding variable. By default a local video is read only once and the task stops automatically when it ends; however, the tool injects `param.videoRepeatCount=0` through `taskConfig.params` in `ApplyParamsBatch` (see `CHANNEL_SOURCE_REPEAT` in `Keys.h`; `AlgChannelDemux` treats `video_repeat_count_ <= 0` as an infinite loop), so local videos loop continuously and keep generating load. This can be overridden with `channels.repeatCount` in `scenario.yml` (for example `1` for a single-pass check). Even so, replaying the same short clip keeps scene complexity constant and `packetDiscardUtilization` always at 0, so this mode only suits isolated capacity tests and should not be the default for 24 h/72 h long-run tests.
- `rtsp-fidelity`: dedicated validation of the ingest pipeline, scheduled separately from capacity benchmarks and judged by different criteria (packet loss and reconnects, not the FPS ceiling).
- `rtsp-deterministic`: use it when you need both reproducibility and network resilience testing. It requires an additional streaming service; see the runtime dependencies in Section 8.

```yaml
channels:
  mode: local            # local | rtsp-fidelity | rtsp-deterministic
  repeatCount: 0
  sources:
    # local mode: video file local to the device (Camera/AddVideo).
    # file: points to a file on the control machine running the benchmark tool. The tool first queries the upload capabilities, then uploads in chunks,
    #       and finally calls Camera/AddVideo with the server-issued uploadId to create the channel.
    # By security boundary, a caller-supplied device-side filePath is not accepted.
    - name: play-phone-01
      file: play-phone.mp4
```

## 5. Core Execution Flow

```text
1. Log in to the device and obtain a token
2. Query device information (devInfoList) and record the device model, software version and SN
3. Parse the scenario package algorithm-template.json (including the second JSON.parse and fps extraction)
4. Import or update the pipeline layout template (layout/save, or skip with --skip-import)
5. Create video channels (local: chunked uploadTemp upload → Camera/AddVideo; rtsp: Camera/Add)
6. Bind incrementally per step: each step calls ApplyParamsBatch on the newly added channels (with videoRepeatCount=0, starting and looping automatically)
7. During each step's hold period, periodically sample RunningDetail + HardwareResource
8. Receive or query event results
9. When the steps end, turn everything off with one BatchSwitchTask and remove the channels created in this run (--cleanup)
10. Write metrics.json, summary.json and report.html
```

## 6. Mapping to Existing APIs

### Login

```text
POST /gtw/vision/login/dologin
```

Used to obtain the authentication data required by later requests.

### Device information

```text
POST /gtw/vision/System/QueryDeviceInfo
```

Used to record the device model, firmware version, software version, device SN and uptime.

### Hardware resources

```text
POST /gtw/vision/System/QueryHardwareResource
```

The current implementation can return:

- `cpuUtilization`
- `generalMemoryUtilization`
- `npuUtilization`
- `modelMemoryUtilization`
- `pictureMemoryUtilization`
- `TPPMemoryUtilization`
- `eMMCUtilization`
- `packetDiscardUtilization`

### Importing or updating the pipeline layout

In the MVP phase, the tool should parse the exported JSON and then call:

```text
POST /gtw/vision/algorithm/layout/save
```

A proper import endpoint can be added later:

```text
POST /gtw/vision/algorithm/layout/import
```

The frontend already calls this endpoint, but the backend route and the import method on `IAlgorithmLayout` have not been implemented yet.

### Video channels

Regular channel:

```text
POST /gtw/vision/Camera/Add
```

Local video channel: creating the channel takes **two steps** (verified on real hardware). Every request must carry the `mtk` of the current login session.

Step one: query `uploadCapabilities` first, then upload in chunks according to the `maxChunkSize` returned by the server. The current default chunk is 8 MB (8 × 1024 × 1024 bytes); this is only a per-request limit, not a cap on the total video size:

```text
POST /gtw/vision/atomic/model/uploadCapabilities
POST /gtw/vision/atomic/model/uploadTemp
# First chunk fields: file(blob), purpose=video, chunkIndex=0, totalChunks,
#                     totalSize, chunkSize, clientRequestId
# Later chunks additionally carry the uploadId returned by the server
# Response fields: resData.uploadId, nextChunkIndex, complete
```

`clientRequestId` must stay stable across retries and restart recovery for the same file. The `uploadId` returned by the server is an opaque identifier; the client must not derive or access the device's temporary paths.

Step two: create the local video channel with the final `uploadId`:

```text
POST /gtw/vision/Camera/AddVideo
```

Current HTTP contract:

```json
{
  "channelName": "Benchmark Channel 01",
  "channelCode": "benchmark-01",
  "uploadId": "<server-issued-upload-id>"
}
```

The backend checks that the session belongs to the current user, that its purpose is `video` and that the content has not been replaced, then takes the path and size from the managed file. `filePath`/`contentLength` remain only as a legacy compatibility entry point; new tools must not send or record server file system paths.

The response field `resData.id` is the video channel ID (`videoChannelId`).

### Task binding

Save or update a single channel:

```text
POST /gtw/vision/Task/SaveOrUpdate
```

Copy to many channels:

```text
POST /gtw/vision/Task/ApplyParamsBatch
```

Multi-channel copy suits the benchmark tool. It applies the same `taskConfig`, `scheduleId` and `algorithmId` to several `targetChannelIds` and enables the tasks automatically. `taskConfig.params` is also passed down to the channel layer (`AlgChannel::SetParams`) and can carry dynamic parameters such as `param.videoRepeatCount` (loop count, 0 = infinite) and `param.videoReadFps` (frame read rate).

The request body must include a top-level `channelId` (taken from `targetChannelIds[0]`); otherwise `j.at("channelId")` in `MsgChannelTask::from_json` fails with code 24 (invalid parameter):

```json
{
  "channelId": "LX0000000001",
  "algorithmId": "15",
  "scheduleId": "e89c6c6385e5454b35cde0d1653vg",
  "taskConfig": {
    "params": [{ "key": "param.videoRepeatCount", "value": "0" }],
    "areas": []
  },
  "targetChannelIds": ["LX0000000001", "LX0000000002"]
}
```

### Binding strategy: incremental binding (measured finding)

The binding strategy for stepped benchmarks was changed in a key way after validation on real hardware. The original plan was "bind all channels at once → turn all off → turn on step by step", but testing showed that **once a local (local file) video task has been stopped with `TaskStop`, `SwitchTask(enable=1)` does not reopen demux and the task does not resume** (`CameraServiceImpl::MonitorCameraEntity` calls `TaskStop` on `AlgDemuxReadEnd` and sets `is_enabled_=false`; `TaskStop` tears down demux, and `TaskStart` does not restart a local file that has been read to the end). The OFF→ON path therefore does not work for local videos.

The MVP uses **incremental binding** instead: each load step calls `ApplyParamsBatch` only on the channels added in that step (with `videoRepeatCount=0`, starting automatically and looping continuously), and channels already bound keep running without interruption. During the whole benchmark, **running channels are never switched OFF→ON**; everything is turned off with one `BatchSwitchTask` only at the final teardown. Each local video is thus started once and loops until the benchmark ends, so sampling is valid throughout.

`taskId` follows the convention `videoChannelId + "_" + algorithmCode` (for example `LX0000000001_15`). The tool computes it locally and filters `RunningDetail` by `taskId`, with no extra query needed.

A later engineering phase can add a task endpoint that "saves in batch without enabling", so that rtsp mode can also use the bind-all-then-enable-step-by-step strategy.

### Starting and stopping tasks

Single channel:

```text
POST /gtw/vision/Task/SwitchTask
```

Batch:

```text
POST /gtw/vision/Task/BatchSwitchTask
```

Example:

```json
{
  "tasks": [
    {
      "id": "bench-01",
      "channelId": "channel-01",
      "algorithmId": "22",
      "enable": 1
    }
  ]
}
```

### Task running details

```text
POST /gtw/vision/Task/RunningDetail
```

The request body needs only one field, which filters the task IDs to sample. Note that it takes `taskId`, not `channelId`:

```json
{ "tasks": ["task-01", "task-02"] }
```

The tool must record the `channelId -> taskId` mapping during task binding. Reports can still be presented per channel, but calls to `RunningDetail` must filter by `taskId`.

This endpoint can return, per task, the action state, queue throughput, discard counts, alarm counts and node timing information. The benchmark tool can compute throughput and stability from these fields:

- `insertCountPeriod`
- `processCountPeriod`
- `discardCountPeriod`
- `periodMs`
- `holdCount`
- `alarmCount`
- `nodeDurationInfos`

Implementation notes:

- The endpoint **silently filters out tasks with 2 or fewer actions**, so they do not appear in the response. If a channel yields no samples during a benchmark, the usual cause is that the scenario has too few action nodes, not that the task failed to start. The tool should count the expected channels before sampling, compare that with the number in the response and mark missing channels as "sampling miss" to avoid a false verdict.
- `processCountPeriod / (periodMs / 1000)` can be used to estimate the measured processing frame rate and compare it with the fps set in the layout template. Note that `periodMs` is a cumulative window (counted from task start), not a fixed period; a more robust method is to take the difference of the cumulative `processCount` between two consecutive samples and divide by the sampling interval. Both methods agree in measurements.
- The timing field of `nodeDurationInfos` is **`durationAvgUs` (microseconds)**; divide by 1000 to get milliseconds. In the report, `maxAvgNodeLatencyMs` is the sum of `durationAvgUs` over all nodes (an approximation of end-to-end pipeline time).
- The endpoint currently **does not return task-level measured FPS or consecutive frame-drop statistics** (the source data has `maxTaskFps` and `continuousDiscardCountMax`, but they are not mapped into the external response). The "measured FPS" in the report is therefore an estimate, and the stability metric for the longest consecutive discard duration can only be supported after the backend enhancements in Phase 3.

### Event validation

System event query:

```text
POST /gtw/vision/event/page
```

Event export:

```text
POST /gtw/vision/event/ExportAlarm
```

HTTP push configuration:

```text
POST /gtw/vision/System/SetHttpInterfaceParam
```

MQTT push configuration:

```text
POST /gtw/vision/System/SetMqttAdapterParam
```

For event reception there is the existing `test/push-test-service` (HTTP receiver plus a built-in MQTT broker), but it only shows events live in the frontend UI over socket.io and **exposes no statistics endpoint that a program can query** (for example, the number of events received in a time range). The benchmark tool needs after-the-fact statistics rather than live viewing, so the service cannot be reused as is. Choose one of:

1. Add a `/stats` endpoint to `test/push-test-service` (event counts aggregated by scenarioId / time window) and have the benchmark tool read it; or
2. Have the tool ship its own lightweight HTTP/MQTT receiver (counting only and writing JSONL to disk), without reusing the existing service.

Option 1 is recommended to avoid duplicating work. Note that the service's actual path is `test/push-test-service` (its own README wrongly says `scripts/push-test-service`).

## 7. Report Metrics

### Basic information

- Test time
- Tester or executing machine
- Device model
- Software version
- Firmware version
- Scenario name
- Algorithm ID and algorithm version
- Video specification
- Concurrency steps

### Performance metrics

- Channel count per step
- Average FPS per channel
- Minimum FPS per channel
- Total processed FPS
- Queue insert, process and discard counts
- Discard rate
- Average node latency
- Maximum node latency
- Alarm count

### Resource metrics

- CPU utilization curve
- Memory utilization curve
- NPU utilization curve
- Model memory, picture memory and TPP memory curves
- Disk utilization
- System packet loss rate

### Stability metrics

- Task error count
- Task restart count
- Device API timeout count
- Event push failure count
- Memory growth slope
- Longest consecutive discard duration

### Verdict

Every threshold should output:

- Threshold
- Measured value
- Result: PASS or FAIL
- Failure reason

## 8. Tool Implementation Proposal

Add:

```text
tools/scenario-bench/
  package.json
  README.md
  src/
    cli.js
    anet-vision-client.js
    logger.js
    scenario-package.js
    channel-manager.js
    task-runner.js
    task-strategies.js
    metrics-sampler.js
    report-writer.js
```

Module responsibilities:

- `anet-vision-client.js`: wraps the AnetVision HTTP API. Request headers carry `mtk`/`token`; the authentication convention follows the frontend's `web/src/utils/request.js`.
- `logger.js`: command-line log output.
- `scenario-package.js`: parses `scenario.yml` and the task template. Values of fields such as `algorithmProcessdata` and `atomicList` in the template may be JSON strings and need a second `JSON.parse`; the frame rate baseline is taken from the `fps` entry in `configObject.params` of the `AA_00001` node.
- `channel-manager.js`: creates, queries and reuses video channels. `local` mode uses `Camera/AddVideo`; `rtsp-*` modes use `Camera/Add`.
- `task-runner.js`: task binding, batch start/stop and stepped benchmarks. Concurrent multi-channel start/stop must handle ordering, timeouts and rollback on failure.
- `task-strategies.js`: encapsulates the throughput, latency and threshold verdict strategies for CV and VLM.
- `metrics-sampler.js`: samples running details and hardware resources. Note that tasks with 2 or fewer actions are silently filtered out by RunningDetail.
- `report-writer.js`: writes JSON and HTML reports.

`event-listener.js`, `streamer.js`, XLSX reports and chart reports are later extensions and are not part of the current default tool surface.

### Runtime dependencies

- `local` mode (MVP default): no extra dependencies; only the video samples need to be uploaded to the device.
- `rtsp-deterministic` mode: the control PC needs ffmpeg and MediaMTX (or rtsp-simple-server).
- `rtsp-fidelity` mode: real cameras or an independent streaming source.

## 9. Command-Line Example

```bash
node tools/scenario-bench/src/cli.js run \
  --device http://192.168.1.10:8080 \
  --user admin \
  --password admin \
  --scenario scenarios/play-phone \
  --output reports/play-phone-20260630
```

## 10. Implementation Plan

### Phase 1: MVP

- Parse `scenario.yml` and the task template JSON (handling the second parse of field values that are JSON strings, and extracting the layout fps as the throughput baseline).
- Call `/algorithm/layout/save` to import or update the layout.
- Support `local` mode (chunked `uploadTemp` upload + `Camera/AddVideo`, looping with `videoRepeatCount=0`) as the default and only video source mode for short capacity baselines.
- Bind tasks incrementally with `ApplyParamsBatch` (each step binds only the newly added channels; running channels are not interrupted).
- Run stepped benchmarks (incremental binding + hold-period sampling + final turn-off of all tasks).
- Sample `RunningDetail` and `QueryHardwareResource` (marking channels missing because tasks with 2 or fewer actions are filtered out).
- Output `metrics.json` and a basic HTML report.

### Phase 2: Report improvements and pipeline validation

- Add XLSX reports.
- Add resource curve charts.
- Add a node latency ranking.
- Add PASS/FAIL threshold verdicts (comparing thresholds such as `minFpsRatio` against the layout fps).
- Use `test/push-test-service` to count HTTP/MQTT events (it needs a `/stats` endpoint).
- Add the `rtsp-fidelity` and `rtsp-deterministic` modes for dedicated validation of ingest packet loss and reconnect counts; long-run tests should primarily use the looping stream of `rtsp-deterministic` mode.

### Phase 3: Engineering

- Implement the backend `/algorithm/layout/import`.
- Add OFF→ON restart support for local videos (today a local task cannot be started again after it stops, and incremental binding is the only workaround; once added, rtsp mode can also use the bind-all-then-enable-step-by-step strategy).
- Enhance `RunningDetail` to return task-level measured FPS, consecutive frame-drop statistics, stream liveness and last frame time directly.
- Support comparison across multiple devices.
- Support nightly long-run tests.
- Include historical reports in version baseline comparisons.

## 11. Risks and Notes

- Scenario templates must be versioned, so that changes to the algorithm template do not make performance results incomparable. The top-level `configVersionList` of the export package can serve as the algorithm version baseline.
- Video samples must be fixed, so that differences in the input source are not mistaken for performance fluctuations. `local` mode is the most reproducible and should be the baseline mode for short cross-version and cross-device comparisons.
- `local` mode already supports looped playback (`param.videoRepeatCount=0`), but a local video task **cannot be switched OFF and then ON again** (demux does not restart the local file). The benchmark therefore uses incremental binding, never turns tasks off during the run and turns everything off only at the final teardown. Replaying the same short clip keeps scene complexity constant, fires events at the same moment in every loop and keeps `packetDiscardUtilization` at 0, so it only suits isolated capacity tests and cannot simulate the busy/idle fluctuation of a real deployment.
- In `local` mode, CV tasks are still **fed at the source video's native frame rate, at full speed** by default (about 42 fps measured; the layout setting of fps=3 does not take effect at the demux layer). Direct VLM tasks automatically get `param.videoReadFps=targetFps` injected; otherwise full-speed input would push low-frequency large models into high latency that does not match manual testing.
- The default step hold time for VLMs is 60 s, so that model loading, low-frequency completion counts and sampling boundaries are not magnified in a 30 s window; longer steady-state runs should still set a longer time explicitly in the scenario package.
- In `rtsp-*` modes, the streaming load on the control PC must be monitored so the video source does not itself become the bottleneck.
- Long-run tests should record device restarts, service restarts and API timeouts.
- The first version should not expose too many business parameters, so the benchmark tool does not turn into another configuration system.

## 12. Conclusion

The current codebase already has most of the basic capabilities a scenario task benchmark needs, including channel creation, batch task binding, task start/stop, running detail sampling, hardware resource sampling and event push validation. What actually needs to be added is the automated orchestration tool on the control PC, the scenario package format and standard report output.

The recommendation is to deliver `scenario-bench` first as an external tool, complete a reproducible benchmark loop for one typical scenario, and then gradually add the backend import endpoint and finer-grained runtime metrics.
