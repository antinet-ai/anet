# Execution and recording

## Portable resource kit first

First check the environment variable `ANET_VISION_JOURNEY_RESOURCE_ROOT`, then read the ignored `output/agent-runs/anetvision-test-kit/resource-root.local.json`. When a root is configured, use `resources.private.json` in that directory and do not fall back to the old absolute-path configuration. A new machine only needs `python <resource kit root>/kit.py configure` run once in the repository root; the tools in the kit also work with repository versions that do not yet have the resource root feature.

Before starting, or before resuming on another machine, run `python <resource kit root>/kit.py check --network`; on the first migration add `--full` for SHA-256 verification. Read `checks/latest.json` and bind each gap to its dependent cases by resource ID; a reachable port does not mean login or business acceptance. The `init/preflight/next/record/report` arguments of `kit.py` match the tools below. The `runtime/` folder in the kit is a snapshot of the tools, not a second casebook; the maintained cases are still read from the current repository XLSX.

For a new run, copy the private configuration and overwrite only DUT; keep `portableVersion`, `kitId` and the relative material paths, and configure the resource root before initializing. Do not rewrite the remote `workspace/script/sampleRoot` as local material paths. New-format runs keep a snapshot of the run's private configuration, so after moving a complete run, reconfiguring the root of the same kitId is enough to read it; old-format runs need their absolute configuration and evidence references checked separately, and must not be claimed as migrated automatically.

## Common commands

Run these commands in the repository root. `<run>` must be inside `output/agent-runs/`, for example a new directory named by time; never reuse a historical run for another device. The private configuration follows the structure of `test/customer-journey/resources.example.json`; configure it once and the skill reuses it. The current user's existing devices, accounts, raw GB28181 fields and material paths are already in the default private configuration.

```text
python tools/customer_journey.py validate
python tools/customer_journey.py init --run <run> --profile <private configuration>
python tools/customer_journey.py preflight --run <run>
python tools/customer_journey.py next --run <run> --limit 1
python tools/customer_journey.py template --run <run> --case CAM-003 --output <run>/case-input.json
python tools/customer_journey.py record --run <run> --case CAM-003 --result <run>/case-input.json
python tools/customer_journey.py report --run <run>
```

The core feature quick test uses the same `next/template/record/report`, selects the other frozen casebook at initialization, and names its report file `AnetVision-Core-Feature-Per-Case-Test-Results.xlsx`:

```text
python tools/customer_journey.py validate --suite test/customer-journey/AnetVision-Core-Feature-Customer-Journey-Test-Cases.xlsx
python tools/customer_journey.py check-resources --suite test/customer-journey/AnetVision-Core-Feature-Customer-Journey-Test-Cases.xlsx
python tools/customer_journey.py init --run <new quick test run> --suite test/customer-journey/AnetVision-Core-Feature-Customer-Journey-Test-Cases.xlsx --profile <this run's private configuration>
python tools/customer_journey.py preflight --run <new quick test run>
python tools/customer_journey.py next --run <new quick test run> --limit 1
python tools/customer_journey.py report --run <new quick test run>
```

The quick test executes the Q IDs and their step checks one by one: 28 cases, 95 steps. `VLM-MODEL` and `DINO-MODEL` are checked separately; a raw model file or template being present does not mean the device can run it. When no compatible model is available, record the resource block for Q26/Q27 and continue with the other cases. Quick test results are never written back to full-suite cases and never claim to cover the full device, parameter and API matrices. The `runtime/` shipped in an old resource kit is a snapshot of earlier tools; the quick test must use the repository's `tools/customer_journey.py` after pulling the latest code, and the resource kit only provides the private configuration and material.

After the user supplies resources, edit the private configuration, run `refresh-profile --run <run>` to record the configuration hash change, then run `preflight`. Existing fail/blocked items do not turn green automatically; generate a template by their ID and execute again. Every `record` keeps the previous attempt, and the report shows historical failures.

By default `init` reads the maintained XLSX directly, validates column names, IDs, resources and matrix references, and saves `casebook.snapshot.xlsx`, `suite.snapshot.json` and their hashes. Resuming a run does not re-import the current casebook; a casebook update needs a new run. Using a copy of a result workbook as the casebook is rejected.

After ENV-001 has identified the version and saved evidence, run `set-version --run <run> --version <measured version> --evidence evidence/<version evidence file>`. Register again after an upgrade; every new record keeps the version current at that time, and later upgrades never overwrite the version of existing records. When the version cannot be confirmed, keep UNVERIFIED.

Every `record` updates the HTML/JSON. For the final XLSX, or an interim one, run `report`, which outputs `AnetVision-Per-Case-Test-Results.xlsx`; it writes back by ID, so sorting does not change which result belongs to which case. The export uses the `@oai/artifact-tool` bundled with Codex; when the runtime is missing, locate the existing dependency, and never describe an HTML-only result as a generated XLSX.

`init` / `next` / `preflight` never prove that execution is complete. preflight only checks configuration and local files; it cannot prove that remote protocols, audio, video ground truth or connections work.

## Evidence

Save redacted DOM excerpts, screenshots (when the tool supports them), API results, video statistics, script results, created objects and cleanup checks in `<run>/evidence/`. Having evidence does not mean every step was verified; note the actual observation for each step.

Result input fields:

- `status`: PASS / FAIL / BLOCKED / PARTIAL / NOT_EXECUTED / NOT_APPLICABLE.
- `reasonCode`: PRODUCT_DEFECT / RESOURCE_MISSING / RESOURCE_INVALID / CONFIGURATION / AUTHORIZATION / HARDWARE_REQUIRED / GROUND_TRUTH / ACCEPTANCE_UNDEFINED / TOOL_FAILURE / INCOMPLETE / NOT_APPLICABLE / NONE.
- `reason`: the specific reason for the conclusion; for a fail, the difference between expected and actual; for a block, which item is missing and who supplies it.
- `actual`: what was actually done in this case and the result, with no speculation.
- `evidence`: relative paths of files that already exist inside the run. Never reference external evidence or evidence not yet produced.
- `steps` / `assertions`: `id,status,actual,evidence` for each item. IDs follow the frozen cases.
- `cleanup`: `status: VERIFIED | NOT_REQUIRED | PENDING`, plus `note,evidence`. NOT_REQUIRED is allowed only when nothing was written; after writes, the restore must be checked.

A pass needs every step and every applicable assertion completed, with evidence and cleanup. A `NOT_APPLICABLE` sub-assertion must state the actual capability basis and keep evidence. Write operations in the bulk API matrix must prepare isolated objects according to the API contract; the same empty request cannot "scan to a pass".

## Failure reasons and retests

Never write only "Not executed", "Partial" or a repeat of the status. New results may carry `analysis`; for existing records use `explain --run <run> --case <ID> --input <analysis JSON>` to add it, which keeps the original measured record and the previous analysis. The fields are `category` (cause category), `cause` (specific cause and known facts), `certainty` (CONFIRMED / PARTLY_CONFIRMED / UNKNOWN), `remaining` (which steps/parameters/samples are still missing), `nextAction` (the concrete action), `owner` (who handles it) and `evidence` (evidence paths inside the run); `conditions` and `caseDesign` may be added.

When there is no record of why a historical run stopped, write "Execution not completed; stop cause not recorded", with Codex retesting as the owner; never infer that the user lacked resources. A missing configuration item is a lead to check, not automatically the historical block cause. When a failure has appeared but the code/model root cause is not yet located, use PARTLY_CONFIRMED and describe the reproduction steps.

The report's "Causes and Follow-up" sheet covers every not-passed item; the HTML shows the actions and owners too. Finally check `unexplainedCases`; when UNKNOWN items remain, list them explicitly and never claim every cause is known. Added cause analysis does not change the execution status and never replaces continuing to execute testable cases.

## Accuracy resources

Read `PRECISION-SERVER` from the private configuration. First read the script and check its default target, cleanup behaviour and report output path; point it explicitly at this run's DUT. Sample counts, capture durations, concurrency and similar values given by the user are starting configuration, not capacity or quality acceptance thresholds. Choose scenes that match the device's actual algorithm semantics; never guess from historical IDs.

Accuracy results bind to `ACC-*` and the matching `ALG-*`; the first round and retests are kept separately, and corrupt input is listed as a resource problem, not counted as an algorithm miss. Without ground truth for identity recognition, areas, people counts, uniforms, large models and so on, only the flow can be verified; never report an accuracy pass.

## Historical migration

`import-legacy --run <run> --source <old execution directory>` is only for correcting historical reports in a brand-new empty run. Then run `report` to write the historical results back into the XLSX. Old statuses are kept, the record source states it was a historical migration, per-step results and execution times missing from the original records stay empty or are marked not recorded, and new cases stay not executed. Never use it to enter new tests from this run, and it never produces any new product pass conclusion.
