"""Every arm's flags must be accepted by BOTH commands that receive them.

hpc_scripts/sbatch_all.sh's `arms` stage passes one arm's flag list to
``rl.dqn`` (which trains) and then to ``rl.ladder`` (which scores), unchanged.
The two have separate parsers, and a flag that only one of them knows fails at
argparse -- on the compute node, after the training has already run.

That is not hypothetical: the 2027-01-02 grid trained all 288 arms and scored
only 144, because ``rl.ladder`` had no ``--soft`` or ``--link``. Both soft arms
died at argument parsing with the checkpoint already on disk. The same shape of
bug cost the earlier sweep every `drug` and `agonist` run.

The arm table is read out of the shell script rather than duplicated here, so
adding an arm to ARMS is enough to put it under test.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "hpc_scripts" / "sbatch_all.sh"


def arm_flags() -> list[tuple[str, list[str]]]:
    """-> [(arm name, its flags)] parsed from the ARMS table in the script."""
    text = SCRIPT.read_text()
    block = re.search(r"^ARMS=\((.*?)^\)", text, re.S | re.M)
    assert block, "no ARMS=( ... ) table in hpc_scripts/sbatch_all.sh"
    out = []
    for line in block.group(1).splitlines():
        line = line.strip().strip('"')
        if not line or line.startswith("#"):
            continue
        name, _, flags = line.partition(":")
        # ${LINK_W:-0.1} and friends: take the default, which is what an
        # unset environment gives the worker.
        flags = re.sub(r"\$\{[A-Z_]+:-([^}]*)\}", r"\1", flags)
        out.append((name, flags.split()))
    assert out, "ARMS table parsed but empty"
    return out


ARMS = arm_flags()
# The commands the arms worker runs, with the arguments it always passes. The
# cascade file is deliberately absent: argparse runs before anything opens it,
# so an accepted flag list fails later and differently than a rejected one,
# and nothing trains.
BASE = ["--cascades", "/nonexistent/cascades.pkl", "--cascade", "R-HSA-114604",
        "--target", "auto", "--task", "newgene", "--all-sinks", "--seed", "0"]
COMMANDS = {
    "rl.dqn": BASE + ["--steps", "1"],
    "rl.ladder": BASE + ["--epochs", "0", "--mask-ablation"],
}


def run(module: str, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


@pytest.mark.parametrize("arm,flags", ARMS, ids=[a for a, _ in ARMS])
@pytest.mark.parametrize("module", sorted(COMMANDS))
def test_arm_flags_are_accepted(module: str, arm: str, flags: list[str]) -> None:
    """Neither parser may reject an arm's flags."""
    r = run(module, COMMANDS[module] + flags)
    combined = r.stdout + r.stderr
    assert "unrecognized arguments" not in combined, (
        f"{module} rejects arm {arm!r} ({' '.join(flags) or 'no flags'}):\n"
        f"{combined[-600:]}\n"
        f"The arms stage passes one flag list to BOTH rl.dqn and rl.ladder, so a flag "
        f"the scorer does not know kills the run AFTER training has finished."
    )
    assert "invalid int value" not in combined and "invalid float value" not in combined, (
        f"{module} parsed arm {arm!r} but got a bad value:\n{combined[-600:]}"
    )


def test_the_check_would_catch_a_missing_flag() -> None:
    """The assertion above has to fail when a parser really is missing a flag.

    Without this, a test that silently stopped detecting anything would still
    pass, which is how the bug it guards against reached the cluster.
    """
    r = run("rl.ladder", COMMANDS["rl.ladder"] + ["--no-such-flag-anywhere"])
    assert "unrecognized arguments" in (r.stdout + r.stderr), (
        "argparse no longer reports unrecognized arguments the way this test detects; "
        "the other tests in this file are not checking anything."
    )
