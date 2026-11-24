# AnetVision per-case test suite

Two kinds of test can be chosen directly in Codex:

> For AnetVision `<device IP>`, platform username `<username>`, password `<password>`, run the full test case by case against the repository's `test/customer-journey/AnetVision-Customer-Journey-Test-Cases.xlsx`, and output an XLSX/HTML report with pass, fail and blocked results plus reasons and evidence.

> For AnetVision `<device IP>`, platform username `<username>`, password `<password>`, run the core feature quick test case by case against the repository's `test/customer-journey/AnetVision-Core-Feature-Customer-Journey-Test-Cases.xlsx`, and output an XLSX/HTML report with pass, fail and blocked results plus reasons and evidence.

The quick test uses [`AnetVision-Core-Feature-Customer-Journey-Test-Cases.xlsx`](AnetVision-Core-Feature-Customer-Journey-Test-Cases.xlsx), currently v0.8 with 29 core cases and 102 steps, and a design budget of 159-263 minutes (when resources are ready). It covers RTSP, ONVIF, GB28181, local video, USB, models and scene tasks, library matching, image analysis, VLM/DINO, big screen preview overlays, events, large-model review of event reports, HTTP/MQTT, system settings and cleanup. `quick-suite.json` is a Git review copy generated from the quick test XLSX and is never edited by hand. A pass in the quick test sample does not mean that all 332 full-suite cases and their sub-matrices pass.

In both modes Codex operates the UI itself and saves evidence for every step; the tools only manage the queue, statuses and reports. After the device IP, account and password are given, a preflight against the private resource kit runs first, and a missing resource blocks only the cases that depend on it. The quick test checks the VLM and DINO models separately; when no runnable model is available, it keeps an explicit block reason. The resource kit stays in an ignored private directory or under the configured common root; device accounts, photos, models and test reports are never committed.

USB access is mandatory (Q25 / CAM-010): every round checks enumeration, preview, algorithm output and start/stop recovery, and never reuses an old resource-shortage verdict. Downloading device logs is covered by Q22, SYS-006 and REG-008, including a real download, unpacking, and checking the content against running tasks. Review of event reports by the report component is covered by Q29 and EVENT-012 to EVENT-014: the local and OpenAI interfaces are each verified for the switch, positive and negative person-attribute examples, the target ROI, the prompt taking effect and fault recovery. They use the same video and the human-visible facts of FACE-VIDEO, never treat an interface error as a negative model answer, and never replace report component review with a standalone VLM node. The interface base URL, the actual served-model-name, the API key and the concurrency limit are kept only in the private OPENAI-VLM resource configuration.

The skill does the actual calls to the browser, APIs and accuracy tools; `tools/customer_journey.py` is a persistent queue and report tool, not an unattended browser runner. User takeover for credential changes, confirmation of physical peripherals and high-impact operations not yet authorized are still handled according to actual conditions and are never bypassed because of a single full-test request.

[`AnetVision-Customer-Journey-Test-Cases.xlsx`](AnetVision-Customer-Journey-Test-Cases.xlsx) is where the full suite is maintained; the current version is 1.7.0. It carries forward the customer journeys and coverage sheets of the original v0.1 workbook and now holds 332 parent cases and 1477 acceptance checks. Edit "Test Cases" and the device/parameter/component/API matrices, and the next run reads the XLSX directly. Additional acceptance points go in "Extra Checks". Historical test reports still correspond to the casebook version frozen for each run and are not overwritten by new cases.

OBB oriented-box image detection is covered by ALG-38874, which checks cleanup of old fields in the template and configuration versions, oriented-box output, keeping and filtering on both sides of the direct confidence threshold, and isolation of temporary parameters from persistent defaults. IMAGE-007 checks that image scenes have no video area or arming schedule and no invalid confidence offset, and Q14 spot-checks this in the quick test. OBB samples must match the current model's classes; when the model or threshold-boundary samples are missing, record the specific gap. Defining these cases and validating them locally does not mean they have passed on a device.

`suite.json` is compiled from the XLSX and committed only so text diffs can be viewed on GitHub; it is never maintained by hand. `coverage.json` is only an early source inventory reference and takes no part in execution; new features must update the cases and coverage sheets in the workbook. Each run freezes `casebook.snapshot.xlsx` and `suite.snapshot.json` and records their SHA-256. Historical results always correspond to the version of their time.

`resources.example.json` is the generic resource format without credentials. Real accounts, passwords and paths go only in the private configuration under the ignored `output/agent-runs/`. For each run the user only gives the target device's login details; fixed cameras, NVRs, servers and material configuration can be reused. The default configuration path is in the skill. Being allowed to store plaintext does not mean being allowed to commit the configuration to an open-source repository.

A portable private resource kit is supported: `resources.private.json` in the kit uses relative paths, and `manifest.json` stores the size and SHA-256 of each item. On a new computer, copy the whole kit and run `python <resource kit root>/kit.py configure` once in the repository root to save the local root; material paths then need no per-item edits. `ANET_VISION_JOURNEY_RESOURCE_ROOT` can override the root temporarily. A new computer needs Python 3 and this repository; the kit carries matching tools but still reads the maintained XLSX in the repository and never keeps a separate casebook.

Before starting, run `python <resource kit root>/kit.py check --full --network`; use the full hash check on the first migration, and day to day `--full` can be omitted so only file existence and size are checked. `--network` only probes the TCP ports in the configuration; it does not log in, does not change the device, and does not prove protocol authentication or algorithm acceptance. The check lists gaps and the cases they affect, and keeps not-applicable items the user has confirmed; a gap never blocks the whole run. `init` runs the local resource preflight automatically. The resource check report is written to `checks/latest.json` in the kit by default; a broken configuration returns an error, while resource gaps are report data that Codex handles case by case.

A new portable run saves a snapshot of the resource configuration and a relative configuration reference. Copy the run's whole directory and reconfigure the same resource kit root to continue testing; later changes to the shared configuration do not overwrite the historical snapshot. Old-format runs still work, but their old absolute paths are not rewritten automatically. Photos, models, upgrade packages, accounts, root configuration and measured records are never committed to GitHub. Scripts and samples on the accuracy server and external receiver services are still remote dependencies; the resource kit is not an offline test environment.

Finally run `report --run <run>`, which generates these reports together:

- `AnetVision-Per-Case-Test-Results.xlsx`: in the frozen workbook, the status, actual result, failure reason, failed steps, evidence, version, time and cleanup are written back by case ID; the overview counts automatically, "Step and Check Results" lists the result of every item, and "Retest History" is added when there are retests.
- `report.html`: filtering by ID, module and status plus "Not passed only", with links to the result XLSX and evidence.
- Failure reasons: the XLSX "Causes and Follow-up" sheet and the HTML list the reason, remaining checks, next step, owner and certainty; the report lists unanalysed items and items with unknown causes separately. `explain` can add explanations while keeping the original measured status; a potential resource gap must never be inferred as the cause of a historical stop.
- `results.json` / `summary.json`: persisted results, retry history and summary. Every `record` updates the HTML/JSON immediately; the XLSX is refreshed by `report`, so the whole file is not rewritten on every step.

Results never overwrite the casebook. Keep the whole run directory to open the relative evidence paths; an XLSX sent on its own still shows the conclusions but carries no evidence files. Accuracy samples are case evidence and are not counted as functional cases. Historical imports are clearly marked "not retested against this XLSX version" and cannot be used to accept a new version.

Reading, validation and recording use only the Python 3 standard library. XLSX export uses the Node and `@oai/artifact-tool` bundled with Codex and installs no repository dependencies. If the runtime is elsewhere, first get its path with `load_workspace_dependencies`, then set `ANET_VISION_JOURNEY_NODE` and `ANET_VISION_JOURNEY_NODE_MODULES`. A missing export runtime fails explicitly, and the saved HTML/JSON are not lost.

The quick test uses the repository's latest `tools/customer_journey.py` and passes `--suite test/customer-journey/AnetVision-Core-Feature-Customer-Journey-Test-Cases.xlsx` at initialization. The full test passes no `--suite`. See [Execution](skill/references/execution.md) for run entry points and resuming after interruption. The `runtime/` in an old resource kit is a historical snapshot and cannot replace the latest repository tools the quick test needs.

For running and maintenance, see the [skill entry point](skill/SKILL.md), [Execution](skill/references/execution.md) and [Maintenance](skill/references/maintenance.md).

Checks after changing the casebook:

```text
python tools/customer_journey.py compile
python tools/customer_journey.py compile --check
python tools/customer_journey.py validate
python tools/customer_journey.py compile --workbook test/customer-journey/AnetVision-Core-Feature-Customer-Journey-Test-Cases.xlsx --output test/customer-journey/quick-suite.json --check
python tools/customer_journey.py validate --suite test/customer-journey/AnetVision-Core-Feature-Customer-Journey-Test-Cases.xlsx
python -m unittest discover -s test/customer-journey -p "test_*.py"
npm run docs:verify
```

Windows terminals use UTF-8 (for example, set `$env:PYTHONUTF8='1'` in PowerShell). The commit scope is this directory, `tools/customer_journey*.py`, `tools/customer_journey_xlsx.mjs` and the entry documentation; never commit the accounts, personal material and measured reports in `output/agent-runs/`.
