# Adding cases over time

The only maintenance entry point is `test/customer-journey/AnetVision-Customer-Journey-Test-Cases.xlsx`. The original v0.1 is a historical review draft; the maintained casebook keeps its case IDs and coverage sheets and adds the fields execution needs. `suite.json` is generated and used only for viewing text diffs on GitHub. `coverage.json` is an early source inventory reference and never replaces updating the workbook.

The core feature quick test is maintained in `test/customer-journey/AnetVision-Core-Feature-Customer-Journey-Test-Cases.xlsx`; `quick-suite.json` is its generated mirror. New quick test cases take an unused Q ID, fill in the resources, full-suite source mapping, estimated duration and cleanup in "Core Cases", and the step actions, expectations and evidence in "Steps and Checks". Keep historical IDs and update the version in "Overview" A3. Execution results are written only to each run, never back to the casebook. After a change, run `compile --workbook ... --output test/customer-journey/quick-suite.json` on that workbook, then the same arguments with `--check`, and run the quick test integration tests.

Keep the sheet names and the column names in row 4; data starts in row 5. Definition fields use plain text, and the compiler never evaluates formulas. The summary formulas in the overview may stay. "Document type" must be "Casebook"; a result workbook cannot be used as casebook input.

- **Test Cases**: add a row at the end of the Excel table, using an unused ID in the module, for example FACE-015. Fill in the title, journey, module, P0/P1/P2, preconditions, steps, expected result, cleanup, applicability, source, execution method and regression tier; column T "Revision" takes a positive integer, column U "Resource IDs" is separated by semicolons, and column V "Executor" follows similar cases. Steps hold one action per line and generate S01, S02 and so on; the expected result generates A01.
- **Resources and Gaps**: register the shared resource ID, name, type, preparation and required fields. Actual addresses, accounts, passwords and material paths go in the ignored private configuration, bound by ID.
- **Device Matrix**: each row's instance ID and "Linked cases" generate an independent check; separate multiple cases with semicolons.
- **Parameter Coverage**: each row's PAR ID and "Linked cases" generate a parameter check that includes the default, constraint, dependencies and meaning.
- **Component Coverage**: the directory and component ID together form the check ID; "Linked cases" decides ownership.
- **API Coverage**: each row's APIREF ID generates an authentication check for API-001 and a contract check for API-002. "Business cases" is for navigation; the concrete business steps stay in Test Cases.
- **Extra Checks**: fill in the case ID, a custom check ID (letters/digits/hyphens/underscores) and verifiable content to generate an EXTRA check. Duplicate IDs and references to cases that do not exist are rejected.
- **Customer Journeys / Feature Coverage / Algorithm Coverage**: review navigation and coverage reference; new features must update these sheets and the matching executable cases.

After adding or changing cases, increase "Casebook version" in the overview (semantic version, such as 1.2.0); when changing an existing case, increase its revision. Old IDs are never reused. New Excel rows need the table and the overview ranges extended; the result export rebuilds the counts from the actual rows. Never fill in a run's results in the casebook; its result columns stay Not executed and empty.

Each run saves its own workbook and JSON snapshots. Changing the casebook does not change historical runs; never edit a historical snapshot to claim that old results cover new checks.

Validation:

```text
python tools/customer_journey.py compile
python tools/customer_journey.py compile --check
python tools/customer_journey.py validate
python -m unittest discover -s test/customer-journey -p "test_*.py"
npm run docs:verify
```

Commit the workbook, the generated `suite.json` and the related skill and tool changes. Never commit private configuration, personal material, device screenshots or run reports. After syncing the repository's `skill/` to the local `.agents/skills/anetvision-full-test/`, check that the installed copy matches the source files.

A successful casebook validation proves the structure is usable, not that new cases have passed on a device. New cases must start the next run as Not executed.
