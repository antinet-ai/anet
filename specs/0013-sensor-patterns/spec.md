# 0013 Sensor patterns

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The product description's second System 1 decision model: IBM's TSPulse for sensor patterns, exported to OpenVINO IR, signed, loaded by the decision runtime of specs/0005 and run as a task on the pipeline of specs/0011; the TODO.md goals "Give TSPulse a runtime", "Laya and TSPulse ports", "Real tasks" and "Memory factors on real models" for the sensor side; AGENTS.md section 3 (every decision logged with the model version, the operator decides) and section 6 (Antinet never triggers machine actions) |
| Affects | New crate `anet-sensors`; new tool `tools/anet-sensor-export` (Python); `anet-decide` (`model.rs`, `errors.rs`); `engine/Cargo.toml`; specs/0010 (GEN-5 withdrawn, see the status log) |
| Approved by | Ibrahim Rayamah, 2026-11-04, who delegated the draft's review and asked for the strictest option that can be verified here |

## Intent

A factory's sensor stream is judged one window at a time by a signed TSPulse model on the decision runtime: the task says whether the newest samples are abnormal against the sensor's own noise, how urgent that is, and how sure it is, so that the sensor application runs the same loop, records and explanations as the alarm application, with the model's exact scoring procedure fixed in the exported graph and checked against the vendor's own code at export time.

## Context

Each fact says whether it was measured, read from source or decided. All were checked on 2026-11-04.

### The model

- Read from the checkpoint `ibm-granite/granite-timeseries-tspulse-r1` (branch `main`, commit `2e64fcdc`, local copy under `models/granite-timeseries-tspulse-r1`, Apache-2.0): `TSPulseForReconstruction`, 1,084,330 parameters, `context_length` 512, `patch_length` 8, `prediction_length` 16, `mask_type` `var_hybrid`, `mask_ratio` 0.7, `scaling` `revin`, `fft_remove_component` `last`, `fuse_fft` true. The model card recommends this variant for anomaly detection.
- Read from `granite-tsfm` 0.3.12 (`modeling_tspulse.py`): with the checkpoint's own `mask_type`, the backbone draws a random mask on every forward pass, in evaluation mode too, so the raw checkpoint is not deterministic. The vendor's anomaly notebook loads it with `mask_type="user"` and `num_input_channels=1`; then the mask is the caller's `past_observed_mask`, and the model is a pure function of its inputs. Measured here: two forward passes on the same input give equal outputs.
- Read from `tsfm_public/toolkit/time_series_anomaly_detection_pipeline.py` and `models/tspulse/utils/ad_helpers.py`: the vendor scores a window in up to three modes. Forecast: the squared difference between the next sample and the first step of `forecast_output`. Time reconstruction and frequency reconstruction: the mean squared difference, over the last `aggregation_length` context points, between the input and `reconstruction_outputs` or `reconstructed_ts_from_fft`, where each patch of those points is reconstructed with only that patch masked (`patchwise_stitched_reconstruction`, one forward pass per patch, batched). The modes are combined with `max` by default. The vendor's defaults are `aggregation_length` 32 in the pipeline and 64 in the notebook, `least_significant_scale` 0.01 and `least_significant_score` 0.2; `adjust_boundary` sets a minimum score of `least_significant_scale × var(diff(reference))`, times √2 for the forecast mode and `1 + patch_length` for the reconstruction modes, scales scores above it by `1 / least_significant_score`, and then min-max scales the whole series' scores. The model card asks for 1,536 to 2,048 points for stable detection; the pipeline turns such a series into overlapping windows of 512 plus the forecast horizon.
- Read from the same helper: `preprocess` standardises the target columns with a `StandardScaler` fitted on the whole series handed to the pipeline.
- Read from the configuration: `mode` and `decoder_mode` are `common_channel`, so channels do not mix and a model instantiated with one channel carries the same weights as one with many.

### Export

- Measured here with `openvino` 2026.4.1, `torch` 2.11.0, `transformers` 5.22.1: `ov.convert_model` on the model fails on `torch.fft.rfft`, `torch.complex` concatenated with another complex tensor, `torch.fft.irfft` (the PyTorch frontend carries complex values as a marker that `cat` and `reshape` do not accept) and `Tensor.unfold`, and the traced shapes come out dynamic. With `rfft` and `irfft` replaced during tracing by multiplications with real DFT matrices, `torch.complex` by a pair of real tensors, and the patching `unfold` (stride equal to patch length) by a reshape, conversion succeeds in about three seconds with static shapes, the patched PyTorch model differs from the untouched one by at most 2.5 × 10⁻⁷, and the IR run at f32 precision differs from the untouched model by at most one part in a million relative to the output's scale on six random windows of scales 3 to 18 and offsets 0 to 50.
- Measured here: the OpenVINO CPU plugin on this Mac (arm64) reports `INFERENCE_PRECISION_HINT` `f16` by default, and the IR run at that precision differs from PyTorch by up to 3 × 10⁻³ relative and overflows to infinity on windows with an offset of 30 and a scale of 12, because the DFT sums and their squares exceed f16's range. Read from the OpenVINO documentation: the hint defaults to `bf16` on x86 CPUs with native bf16 support and to `f32` elsewhere, so the same model would give different confidences on different factory machines unless the precision is pinned. `anet-decide` today sets only the thread count and pinning (specs/0005 DEC-10).
- Measured here: one inference of the exported graph (nine rows: the unmasked window and eight masked copies) takes 13.8 ms at f32 with one inference thread on this Mac; the IR is 486 KB of XML and 6.2 MB of weights (f32, uncompressed).

### Our code

- Read from our code: `anet_pipeline::Task::interpret(&self, outputs)` sees the model's outputs only, not the case, so a task that must compare outputs with its input needs the comparison inside the graph or a trait change. `DecisionModel` carries f32, i32 and i64 tensors with static shapes (specs/0005) and compiles with `INFERENCE_NUM_THREADS` and `ENABLE_CPU_PINNING`, reading both back (DEC-10). `anet_records::Answer` is `is_real`, a free `urgency` string and an optional assignee. The decision record's input reference is the task's name, an opaque reference and the SHA-256 of the input tensors (specs/0010 GEN-4).
- Read from our code: specs/0010 GEN-5 forbids the words `alarm` and `sensor` in any crate but `anet-alarms`; a second application crate needs that rule restated.
- Read from our code: `anet_trust::sign::validate_file_name` accepts any plain ASCII file name in the bundle directory, so a provenance file can be signed with the IR.
- Cited, AGENTS.md: section 3 asks that every decision is logged with the model version and explained, and that where each model's training data came from is recorded (the model card lists TSPulse's sources); section 6 says Antinet never triggers machine actions.
- Decided: calibrated thresholds and confidences come from the training side later (TODO.md). Until then the task's confidence is a documented function of the distance between the window's error and the sensor's noise floor, and the site's threshold on it decides what goes to a person.
- Decided: the task works in the sensor's own units, without the vendor's series-wide standardisation, because the model normalises each window itself (RevIN) and the noise floor is computed in the same units as the errors.
- Decided: one sensor per decision. A site with many sensors makes one window per sensor.

## Scope

In scope: the export tool, the pinned inference precision in `anet-decide`, the `anet-sensors` crate (window, noise floor, urgency bands, the task), the tests on the exported model, and the memory measurement on Linux.

Out of scope, recorded in TODO.md: where sensor windows come from (the intake decision), calibrated thresholds from training, adapters for this model, site tuning of the floor scale and the bands, explanations tuned to sensor wording, smoothing across consecutive windows, and the Windows run.

## Requirements

Written in EARS form. These terms are used:

- **A window** is 513 consecutive samples of one sensor, oldest first: the 512-sample context and the next sample.
- **The scored points** are the last 64 context samples (positions 448 to 511) and the next sample (position 512).
- **An error** is a mean squared difference in the square of the sensor's units: the forecast error between the next sample and the model's one-step forecast; the time error and the frequency error between the last 64 context samples and their reconstruction from the time head or the frequency head, each patch of eight reconstructed with only that patch masked.
- **The noise floor** is the site's scale times the population variance of the first differences of a reference series of the sensor; the floor of the forecast mode is the noise floor times √2, and of each reconstruction mode the noise floor times 9 (one plus the patch length), as the vendor's `adjust_boundary`.
- **The ratio** of a mode is its error divided by its floor; **the combined ratio** is the largest ratio over the enabled modes.

| ID | Requirement |
|---|---|
| SEN-1 | The export tool SHALL produce from the TSPulse reconstruction checkpoint one IR model with a single f32 input `window` of shape [1, 513, 1] and three f32 outputs of shape [1], `forecast_error`, `time_error` and `frequency_error`, whose values are the three errors of the window as defined above. |
| SEN-2 | WHEN the export tool has written the IR, it SHALL run it on OpenVINO at f32 precision on at least sixteen random windows of several scales and offsets and on one constant window, compare each output with the error computed from the untouched PyTorch model, and IF any output differs by more than one part in ten thousand of the window's variance, or the constant window's outputs are not all below 10⁻⁶, THEN it SHALL remove the IR and fail naming the output and the difference. |
| SEN-3 | The export tool SHALL write next to the IR a `provenance.json` naming the checkpoint directory, the SHA-256 of its `config.json` and `model.safetensors`, its git commit where the directory is a git checkout, the versions of granite-tsfm, torch, transformers and openvino that ran, the window layout, and the largest difference of SEN-2; and the tool SHALL run only with the dependency versions its lock file pins. |
| SEN-4 | WHEN a decision model is compiled, `anet-decide` SHALL pass `INFERENCE_PRECISION_HINT` `f32` to the compile call and read it back, and IF the compiled model reports another precision, THEN the load SHALL be refused naming it. |
| SEN-5 | `anet-sensors` SHALL accept a window only when it holds exactly 513 finite samples, and IF it holds another count or a sample that is not finite, THEN it SHALL refuse naming the count or the position of the first such sample. |
| SEN-6 | A noise floor SHALL be computed from a reference series of at least three finite samples and a scale above zero, and IF the series is shorter, holds a sample that is not finite, or its first differences have zero variance, THEN it SHALL be refused naming the cause. |
| SEN-7 | WHEN the task builds the input, it SHALL hand the window to the model as `window` with the reference `<sensor>@<time of the next sample, RFC 3339>`; WHEN it interprets the outputs, it SHALL compute the combined ratio, answer `is_real` as the combined ratio above one, the urgency from the site's bands, no assignee, and the confidence as the absolute value of (ratio − 1) divided by (ratio + 1); IF an output is missing, not f32, not of shape [1], not finite or negative, THEN it SHALL refuse naming the output. |
| SEN-8 | Urgency bands SHALL be two rising ratios above one, and the urgency SHALL be `none` when the answer is not abnormal, `low` below the medium band, `medium` from the medium band, and `high` from the high band. |
| SEN-9 | WHEN the same window is decided twice on the same loaded model, the outputs SHALL be identical, and one inference of the exported model SHALL take under one second with one inference thread on a supported CPU. |
| SEN-10 | The model reservation of the exported bundle (specs/0005 DEC-8) SHALL be at least the resident memory the process gains from loading it and completing a first inference. |
| SEN-11 | Replaces specs/0010 GEN-5: no crate other than an application crate (`anet-alarms`, `anet-sensors`) SHALL contain the words `alarm` or `sensor` in code, other than in comments and in the role validator's own tests that name the applications as examples. |
| SEN-12 | `anet-sensors` SHALL expose no call that reads from or acts on a sensor, a controller or any source system: the application hands it windows and reference series, and it returns verdicts. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| SEN-1 | The tool is run on the checkpoint and prints the ports; a test in `anet-sensors` loads the signed bundle through the runtime and reads the ports back from the compiled model. | |
| SEN-2 | The tool's own comparison, with the worst difference printed and written to the provenance file; a pytest in the tool runs the comparison against a PyTorch model with one weight perturbed and expects the failure, and against the untouched model and expects success. | |
| SEN-3 | The provenance file is read and its hashes compared with `shasum -a 256` of the checkpoint files; `uv run` with `--locked` refuses to run when the lock file does not match the project. | |
| SEN-4 | The worker reads the precision back and refuses a mismatch, so every loaded model shows it; the `anet-sensors` test decides a window with an offset of 30 and a scale of 12, which overflowed at f16 (Context), and checks that every error is finite and below the window's variance. | |
| SEN-5 | Unit tests build windows of 512 and 514 samples and one with a NaN at position 7 and check each refusal. | |
| SEN-6 | Unit tests build floors from two samples, from a constant series, from a series with an infinity, with a scale of zero, and from a good series, and check each refusal and the value against a hand computation. | |
| SEN-7 | Unit tests call `interpret` with hand-made outputs: ratios below, at and above one, each mode missing, an i32 output, a [1, 1] output, a NaN and a negative error, and check the answer, the urgency, the confidence and each refusal; the integration test reads the record's reference back. | |
| SEN-8 | Unit tests build bands of (1.5, 1.5), (3, 2) and (0.5, 2) and expect refusals, and (2, 5) and check the urgency at 0.5, 1.5, 2, 4.9, 5 and 50. | |
| SEN-9 | The integration test decides one window twice and compares the outputs, and times one `infer` on the loaded model. | |
| SEN-10 | On Linux in Docker, a child test process reads `/proc/self/statm` before loading the sensor bundle and after a first inference and checks the growth against the model's reservation. | |
| SEN-11 | `grep -riw "alarm\|alarms\|sensor"` over `engine/crates`, excluding `anet-alarms` and `anet-sensors`, shows only comments and the role validator's tests. | |
| SEN-12 | Reading the public API of `anet-sensors`. | |
| All | `cargo fmt --all`; clippy with `-D warnings` on all targets for macOS, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; tests on macOS and on Linux in Docker with the OpenVINO archive and the exported bundle. | |

## Design

- **Export tool (`tools/anet-sensor-export`).** A `uv` project: `pyproject.toml` pinning `granite-tsfm` 0.3.12, `torch` 2.11.0, `transformers` 5.22.1, `openvino` 2026.4.1 and `numpy`, with `uv.lock` committed; `export_sensor_model.py <checkpoint directory> <output directory>`; `test_export.py` for pytest. The script loads `TSPulseForReconstruction` with `num_input_channels=1` and `mask_type="user"` in evaluation mode and wraps it in a module that takes `window` [1, 513, 1], repeats the context nine times, masks the eight patches of the scored context one per row through `past_observed_mask`, runs the model once, and returns the three errors as [1] tensors: the squared difference between `window[512]` and row 0's first forecast step, and the mean squared differences between the last 64 context points and the patches gathered from rows 1 to 8 of `reconstruction_outputs` and of `reconstructed_ts_from_fft`. While tracing, `torch.fft.rfft` and `torch.fft.irfft` are replaced by products with real DFT matrices (cos and −sin, 512 × 257, with the inverse using weights 1, 2, …, 2, 1 over the bins and the division by 512), `torch.complex` by a pair of real tensors that answers `torch.cat` and `torch.abs` through `__torch_function__`, and `TSPulsePatchify.forward` by a reshape; the originals are restored after conversion. Output ports are named; `ov.save_model` writes `model.xml` and `model.bin` without f16 compression. The comparison compiles the IR on `CPU` with `INFERENCE_PRECISION_HINT` `f32`, draws sixteen windows from a normal distribution with scales 1 to 16 and offsets 0 to 150, computes the reference errors from the untouched model with the vendor's `patchwise_stitched_reconstruction` and a plain forward pass, and applies SEN-2's tolerance. `provenance.json` holds SEN-3's fields.
- **Precision (`anet-decide`).** `set_up` passes `("INFERENCE_PRECISION_HINT", "f32")` with the two existing properties, reads it back as the others are read, and refuses with `WorkerSetupError::PrecisionNotF32 { found }`. The design of specs/0005 is unchanged otherwise; its status log points here.
- **Crate `anet-sensors`.** Depends on `anet-decide` (tensors), `anet-pipeline` (the task trait), `anet-records` (`Answer`), `chrono`, `serde` and `thiserror`. `SensorWindow::new(sensor, next_sample_time, samples)` checks SEN-5 and keeps the samples; `CONTEXT_LENGTH` 512, `SCORED_LENGTH` 64, `PATCH_LENGTH` 8, `WINDOW_LENGTH` 513 are public constants. `NoiseFloor::from_reference(samples, scale)` computes SEN-6 with `f64` arithmetic. `UrgencyBands::new(medium, high)` checks SEN-8; `Urgency` is an enum `None`, `Low`, `Medium`, `High` written in kebab-case into `Answer::urgency`. `ScoringModes { forecast, time, frequency }` with at least one enabled, default all three. `PatternTask::new(PatternTaskConfig { floor, bands, modes })` implements `Task<Case = SensorWindow>` with `name` `sensor-pattern`, `build_input` giving one `NamedTensor` `window` f32 [1, 513, 1] and the reference of SEN-7, `interpret` computing SEN-7 from the three outputs, and `summarise` giving the sensor's name, the time of the next sample, the next sample's value, the mean and standard deviation of the context, and the range of the scored context points, in plain words for the explainer. The confidence is |ratio − 1| / (ratio + 1), which is tanh(|ln ratio| / 2): zero at the floor, rising towards one as the error moves away from the floor in either direction.
- **Bundle.** The vendor signs the tool's output directory with `anet-sign bundle <directory> --role sensor-pattern --kind base --version <n> --entry model.xml`; the bundle lists `model.xml`, `model.bin` and `provenance.json`, and the SBOM of specs/0006 lists it like any model bundle.
- **Tests.** Unit tests in `anet-sensors/src` need no model. Integration tests in `anet-sensors/tests/pattern.rs` need `ANET_TEST_OPENVINO_DIR` (as the decision runtime's tests) and `ANET_TEST_SENSOR_MODEL_DIR`, the tool's output directory; they sign a copy with a test key, import it, load it, build a records stream and a pipeline with the stand-in explainer pattern of the pipeline tests, compute a floor from a synthetic reference (a sine with noise), decide a normal window and a window with a step in its last samples, and check SEN-4, SEN-7, SEN-9 and, on Linux, SEN-10.

Alternatives considered:

- **Exporting the raw model and scoring in Rust.** Rejected: `interpret` does not see the case, so the comparison would need a trait change, and the nine-row stitching would be reassembled in Rust; the graph holds the vendor's exact procedure and is checked against it once at export.
- **Exporting through ONNX.** Not tried: the PyTorch frontend failed only on complex FFT and `unfold`, both replaced by exact real-arithmetic forms checked against the untouched model, and the ONNX route would add a second format to audit.
- **The vendor's series-wide standardisation and min-max scaling.** Rejected: both are batch operations over a whole recording; the per-window form of the same rule is the ratio against the noise floor, and the model normalises each window itself.
- **The forecast mode alone (the vendor pipeline's default).** Rejected: the notebook recommends the reconstruction modes for zero-shot use, all three come from one graph, and the site chooses which to enable.
- **Letting the task carry the next sample separately from the context.** Rejected: one window of 513 samples is one input tensor, so the record's input digest binds everything the decision used.
- **Pinning the precision in the export only.** Rejected: the precision is a property of the runtime's compile call, so the same runtime change protects every decision model, including the alarm model to come.

## Risks and open questions

- The model is used zero-shot. The floor scale and the bands are the site's choices and were not tuned on real plant data; the training spec may replace both with calibrated values.
- The vendor's pipeline smooths scores over consecutive windows (`smoothing_length` 8); the task scores one window. A site that wants smoothing decides it on consecutive decisions.
- The confidence is a documented function, not a calibrated probability, until the training spec delivers calibration.
- The vendor's helper uses `nanstd` with the default degrees of freedom (population variance); the task uses the same; a reference with few samples gives a rough floor.
- The explanation summary is written for the explainer's prompt of specs/0012, which was tuned on alarm wording only.
- Inference time is measured on this Mac, not on the CPU floor of specs/0001; the nine-row graph is small, so the one-second bound is expected to hold with margin, and TODO.md records the Windows measurement.
- Windows: nothing has run there.

## Status log

- 2026-11-04: Draft written from the checkpoint, the `granite-tsfm` 0.3.12 source, the OpenVINO 2026.4.1 conversion attempts and measurements recorded in Context, and our code; reviewed and approved by delegation from Ibrahim Rayamah. Strictest verifiable choices: the scoring procedure fixed in the exported graph and compared with the untouched vendor model at export time, with the IR removed on a mismatch; the inference precision pinned and read back in the runtime for every decision model; one window of 513 samples as one input tensor so the record's digest binds the whole input; refusals for every malformed window, floor, band and output. In consequence specs/0010 GEN-5 is withdrawn and replaced by SEN-11.
