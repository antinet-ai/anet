# Continuous Integration

This document outlines the Continuous Integration (CI) system for Antinet micro runtime, including how to trigger tests, the merge queue process, and how to run tests locally.

## CI Workflow

The CI system behaves differently depending on your role. This "Tiered" approach ensures security for external contributions while maintaining velocity for maintainers.

### 1. Maintainers & Trusted Contributors
*   **Automatic Execution**: All tests (Basic and Privileged) run automatically on every push.
*   **No Approval Needed**: The system recognizes your permissions and bypasses the environment gate.

### 2. External Contributors
*   **Basic Tests**: Low-risk checks (Linting, File checks) run automatically on every push.
*   **Privileged Tests**: Hardware-in-the-loop tests (Cortex-M, Xtensa, Hexagon) and Windows builds require manual approval.
    *   **Status**: Your PR will show a "Pending" status for the `approval-gate` job.
    *   **Action**: A maintainer must review the code and click **"Review Deployment"** -> **"Approve"** on the PR page.
    *   **New Pushes**: Pushing new code resets the approval, requiring a maintainer to re-approve the specific commit.

## Labels

| Label | Description |
| :--- | :--- |
| `ci:ready` | **Trigger CI**: Applied by a maintainer when an external PR is ready for testing. This label wakes up the CI workflow and generates an approval request for the privileged test suite. |
| `ci:full` | **Extended Scope**: Applied by a maintainer to expand the test scope. By default, CI runs a `basic` set of tests. Adding this label includes all extended hardware targets (e.g., Xtensa, Corstone-300). |

## GitHub Merge Queue

We use [GitHub Merge Queue](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/managing-a-merge-queue) to manage landings.

*   **Process**: Once a PR is approved and all required checks pass, maintainers click **"Merge when ready"** to add it to the queue.
*   **Validation**: The [merge_group.yml](../.github/workflows/merge_group.yml) workflow runs the full test suite on a temporary merge branch. This ensures that the combination of multiple PRs doesn't break `main` before they are merged.

## Manually Running Tests (Docker)

You can reproduce CI environments locally using the ANET_MICRO_RUNTIME CI Docker container.

1.  **Build the image**:
    ```bash
    docker build -t anet_micro_runtime-ci -f ci/Dockerfile.micro .
    ```
    *Alternatively, pull the pre-built image from [GitHub Packages](removed-link).*

2.  **Run interactively**:
    Mount your local Antinet micro runtime directory to the container to run tests against your changes:
    ```bash
    docker run -v /path/to/local/anet_runtime-micro:/path/to/docker/anet_runtime-micro -it anet_micro_runtime-ci /bin/bash
    ```

3.  **Cleanup**:
    View and remove stopped containers:
    ```bash
    docker ps --all
    docker rm <docker image ID>
    ```
