"""Run a real failover, from Kaggle to Modal, and check that no step was lost or repeated.

    python scripts/live_test.py --username your-kaggle-name

Costs less than a cent on Modal. The checkpoints of the previous live test are
deleted first; the Kaggle kernel and the Modal app are reused, so nothing piles up.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from k2m.config.loader import load_config
from k2m.controller.state import Phase, StateStore
from k2m.storage.factory import make_storage

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "kaggle"
STEPS = 160


def steps_in(log: str) -> list[int]:
    """The training steps a log mentions, in order."""
    found = []
    for line in log.splitlines():
        try:
            entry = json.loads(line.strip())
        except ValueError:
            continue
        if isinstance(entry, dict) and "loss" in entry:
            found.append(int(entry["step"]))
    return found


def check(name: str, good: bool, detail: object) -> bool:
    """Print one result."""
    print(f"{'ok    ' if good else 'FAILED'} {name}: {detail}", flush=True)
    return good


def main() -> int:
    """Run the test; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True, help="Kaggle username")
    username = parser.parse_args().username

    project = Path(tempfile.mkdtemp(prefix="k2m-live-"))
    settings = yaml.safe_load((EXAMPLE / "k2m-failover.yaml").read_text(encoding="utf-8"))
    settings["run_name"] = "live-test"
    settings["kaggle"]["username"] = username
    config = project / "k2m.yaml"
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    script = (EXAMPLE / "train.py").read_text(encoding="utf-8")
    (project / "train.py").write_text(script, encoding="utf-8")

    cfg = load_config(config)
    storage = make_storage(cfg.storage)
    for key in storage.list(cfg.run_name):  # a finished run would not train again
        storage.delete(key)
    storage.commit()

    def k2m(*args: str) -> subprocess.CompletedProcess[str]:
        """Run a k2m command in the project."""
        command = [sys.executable, "-m", "k2m", *args]
        return subprocess.run(command, cwd=project, stdout=subprocess.PIPE, text=True, check=False)

    done = k2m("run")
    print(done.stdout, flush=True)
    state = StateStore(project, cfg.run_name).load()
    assert state is not None
    attempts = state.attempts
    platforms = [attempt.platform for attempt in attempts]
    steps: list[int] = []
    for number in range(1, len(attempts) + 1):
        steps += steps_in(k2m("logs", "--attempt", str(number)).stdout)

    results = [
        check("exit code", done.returncode == 0, done.returncode),
        check("state", state.phase is Phase.COMPLETE, state.reason),
        check("platforms", platforms == ["kaggle", "modal"], " -> ".join(platforms)),
        check(
            "every step once, in order", steps == list(range(1, STEPS + 1)), f"{len(steps)} steps"
        ),
        check("download", k2m("download").returncode == 0, cfg.run_name),
    ]
    if platforms == ["modal"] or attempts[0].resume_step is None:
        print("Kaggle did not start in time, so this says little about k2m. Try again later.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
