#!/usr/bin/env python3
"""Checks that nothing of an anet image reaches the registry unless the
repository variable ANET_PUBLISH_IMAGE is `yes` (specs/0204 IMG-18):

    check-gate.py workflow <release.yml>         every step that logs in to the registry, pushes,
                                                 tags, signs an image or attaches to one has that
                                                 condition, on the step or on its job
    check-gate.py nothing-published <folder>     in a run without the variable: this machine is not
                                                 logged in to the registry and <folder>, which a
                                                 push writes, does not exist
"""
import json
import re
import sys
from pathlib import Path

PUBLISHING = "publish_image: ${{ vars.ANET_PUBLISH_IMAGE == 'yes' && 'yes' || 'no' }}"
GATE = "if: needs.prepare.outputs.publish_image == 'yes'"
REGISTRY = "ghcr.io"
IMAGE_JOBS = ("image", "image-tags")
# What a step that reaches the registry is recognised by. Each of these must
# be found at least once, so that renaming a command cannot empty this check.
REACHES_REGISTRY = {
    "a login": re.compile(r"docker login"),
    "a push": re.compile(r"build\.sh[^\n]*(\\\n[^\n]*)*--push "),
    "the tags": re.compile(r"tags\.sh "),
    "a signature": re.compile(r"cosign sign "),
    "a statement": re.compile(r"cosign attest "),
    "the pushed image's facts": re.compile(r"/pushed\n"),
}
# Other ways to the registry, which the workflow does not use today.
ALSO_REACHES_REGISTRY = {
    "the registry's name": re.compile(r"ghcr\.io|\bREPOSITORY\b"),
    "a push by Docker": re.compile(r"docker (buildx build[^\n]*--push|push)\b|imagetools"),
    "cosign at the registry": re.compile(r"cosign (copy|attach|login)\b"),
    "an action of Docker's": re.compile(r"uses: docker/"),
}


def steps_of_jobs(workflow: str) -> list[tuple[str, str, str]]:
    """Each step as (job, the job's lines before its steps, the step's text)."""
    body = workflow.split("\njobs:\n", 1)
    if len(body) != 2:
        raise ValueError("the workflow has no jobs")
    steps = []
    for job in re.split(r"\n(?=  [A-Za-z0-9_-]+:\n)", "\n" + body[1]):
        name = re.match(r"\s*([A-Za-z0-9_-]+):\n", job)
        if name is None:
            continue
        head, found, rest = job.partition("\n    steps:\n")
        if not found:
            raise ValueError(f"the job {name.group(1)} has no steps")
        for step in re.split(r"\n(?=      - )", "\n" + rest):
            if step.strip():
                steps.append((name.group(1), head + "\n", step + "\n"))
    return steps


def check_workflow(path: Path) -> None:
    workflow = path.read_text()
    steps = steps_of_jobs(workflow)
    prepare = {head for job, head, _ in steps if job == "prepare"}
    if len(prepare) != 1:
        raise ValueError(f"{path} has no job `prepare`")
    (prepare_head,) = prepare
    if f"\n      {PUBLISHING}\n" not in prepare_head or "\n    environment:" in prepare_head:
        raise ValueError(
            f"{path}: the job `prepare` must have the output `{PUBLISHING}` and no environment, "
            "so that only a variable of the repository switches publishing on"
        )
    found = {what: 0 for what in REACHES_REGISTRY}
    open_steps = []
    for job, head, step in steps:
        first_line = step.strip().splitlines()[0]
        if job in IMAGE_JOBS and re.search(r"uses: \./", step):
            open_steps.append(f"job {job}, step `{first_line}` (an action of this repository, which this check cannot read)")
            continue
        reached = [what for what, pattern in REACHES_REGISTRY.items() if pattern.search(step)]
        for what in reached:
            found[what] += 1
        reached += [what for what, pattern in ALSO_REACHES_REGISTRY.items() if pattern.search(step)]
        if not reached:
            continue
        job_has_gate = f"\n    {GATE}\n" in head and "prepare" in re.findall(r"\n    needs: \[([^\]]*)\]", head)[0]
        if not job_has_gate and f"\n        {GATE}\n" not in step:
            open_steps.append(f"job {job}, step `{first_line}` ({', '.join(reached)})")
    missing = [what for what, count in found.items() if count == 0]
    if missing:
        raise ValueError(f"{path} has no step recognised as {', '.join(missing)}; this check no longer knows the workflow")
    if open_steps:
        raise ValueError(f"{path}: these steps reach the registry without `{GATE}`:\n  " + "\n  ".join(open_steps))


def check_nothing_published(pushed: Path) -> None:
    if pushed.exists():
        raise ValueError(f"{pushed} exists: an image was pushed although ANET_PUBLISH_IMAGE is not `yes`")
    settings = Path.home() / ".docker" / "config.json"
    if settings.exists() and REGISTRY in json.loads(settings.read_text()).get("auths", {}):
        raise ValueError(f"this machine is logged in to {REGISTRY} although ANET_PUBLISH_IMAGE is not `yes`")


def main() -> None:
    match sys.argv[1:]:
        case ["workflow", path]:
            check_workflow(Path(path))
        case ["nothing-published", folder]:
            check_nothing_published(Path(folder))
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(f"check-gate.py: {error}")
