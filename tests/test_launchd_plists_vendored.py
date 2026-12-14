"""The launchd jobs are the pipeline's entry points; until 2026-09-06 only 3 of
them existed in the repo and the installed copies had been found stripped to
bare arrays before (CLAUDE.md, "All launchd plists look stripped").

Since 2026-12 the files under config/launchd/ are TEMPLATES: every one of them
used to hardcode ``/Users/<user>/Projects/seriea-pipeline`` and a pyenv
interpreter, so on a new machine all of them pointed at paths that did not
exist. ``scripts/utils/install_launchd.py`` renders them for the machine it
runs on, and the health monitor compares each installed copy against that
render — not against the template file.

These tests hold: the exact SET of jobs (names, not a count — a count passes
when one job is swapped for another), that no template names a machine, the
RunAtLoad rule, and the drift check.
"""

import plistlib
import re
from pathlib import Path

import pytest

from scripts.pipeline.health_check import check_launchd_plists
from scripts.utils import install_launchd as il

ROOT = Path(__file__).resolve().parent.parent
REPO_PLISTS = ROOT / "config" / "launchd"
PREFIX = "com.seriea-pipeline."

#: Every scheduled job, by name. Adding or retiring a job is an edit HERE too.
EXPECTED_JOBS = {
    "code-sync",
    "daily-digest",
    "evening",
    "fanta-tracker",
    "health-monitor",
    "live-loop",
    "matchweek-retrain",
    "morning",
    "odds-line-movement",
    "pre-kickoff-monitor",
    "remote-control",
    "settlement",
    "state-backup",
    "telegram-bot",
    "transfer-refresh",
    "web-dashboard",
    "weekly-data-refresh",
}
SERVICES = {"live-loop", "telegram-bot", "web-dashboard"}
#: Short-interval pollers that decide from state what is due (installer docstring, rule 2).
CHEAP_POLLERS = {"health-monitor", "pre-kickoff-monitor", "remote-control", "settlement"}


def _templates() -> dict[str, dict]:
    return {f.stem[len(PREFIX) :]: plistlib.loads(f.read_bytes()) for f in sorted(REPO_PLISTS.glob(f"{PREFIX}*.plist"))}


def test_the_vendored_jobs_are_exactly_the_scheduled_set():
    assert set(_templates()) == EXPECTED_JOBS


def test_the_retired_jobs_have_no_template_and_no_stray_copy():
    """FBref (EPL) scrape, the EPL Sofascore table watcher, the Sofascore
    friendlies ingest and the Understat player refresh: their sources are gone
    for scheduling purposes. The odds edge scanner was a second pricing engine
    (deleted 2026-12-05). The weekly monitor was one alert, on a rule that
    fires three weeks in ten when nothing has changed (deleted 2026-12-06).
    A stray copy elsewhere in the tree (scripts/pipeline/ held four until
    2026-12) is how a retired job gets hand-installed again."""
    assert set(il.RETIRED_JOBS) == {
        "friendlies-refresh",
        "odds-edge-scanner",
        "refresh-understat",
        "scrape-epl-current",
        "sofascore-watcher",
        "weekly-monitor",
    }
    assert not set(il.RETIRED_JOBS) & set(_templates())
    # Tracked code directories only: .venv, .claude (worktrees) and data are
    # hidden or generated, and walking them costs seconds for nothing.
    code_dirs = [
        d for d in ROOT.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name not in {"data", "logs"}
    ]
    strays = [
        # a launchd job's file is named for its label; an app bundle's Info.plist (mac/) is not a job
        p.relative_to(ROOT).as_posix() for d in code_dirs for p in d.rglob("com.seriea-pipeline.*.plist")
        if REPO_PLISTS not in p.parents
    ]
    assert strays == []


def test_every_template_is_valid_xml_with_label_and_program():
    for f in sorted(REPO_PLISTS.glob(f"{PREFIX}*.plist")):
        assert f.read_bytes().lstrip().startswith(b"<"), f"{f.name} is stripped, not XML"
        d = plistlib.loads(f.read_bytes())
        assert d["Label"] == f.stem, f.name
        assert d["ProgramArguments"][0] == il.PLACEHOLDER_PYTHON, f.name
        env = d.get("EnvironmentVariables", {})
        for k, v in env.items():
            assert not any(t in k.upper() for t in ("KEY", "TOKEN", "SECRET", "PASSWORD")), (f.name, k)
            assert not any(t in str(v).upper() for t in ("SK-", "GSK_", "BOT")), (f.name, k)


def test_no_template_names_a_machine():
    """No absolute home path, no pyenv: the two things that made all 21 jobs
    unusable the day the repo moved."""
    for f in sorted(REPO_PLISTS.glob(f"{PREFIX}*.plist")):
        text = f.read_text()
        for needle in ("/Users/", "/home/", ".pyenv", "pyenv"):
            assert needle not in text, f"{f.name} contains {needle!r}"
        d = plistlib.loads(f.read_bytes())
        for key in il.RENDERER_OWNED_KEYS:
            assert key not in d, f"{f.name} sets {key}; the renderer owns it"


def test_run_at_load_only_for_services_and_cheap_pollers():
    """The rule in the installer's docstring, applied to every job. morning and
    evening had RunAtLoad and ran a duplicate full pipeline on every reload."""
    jobs = _templates()
    at_load = {name for name, job in jobs.items() if job.get("RunAtLoad")}
    assert at_load == SERVICES | CHEAP_POLLERS
    assert {name for name, job in jobs.items() if job.get("KeepAlive")} == SERVICES
    for name, job in jobs.items():
        if "StartCalendarInterval" in job:
            assert not job.get("RunAtLoad"), f"{name}: a calendar job must not run at load"
        if name in CHEAP_POLLERS:
            assert job["StartInterval"] <= 1800 and "StartCalendarInterval" not in job, name
    for name in ("morning", "evening"):
        assert "RunAtLoad" not in jobs[name]


def test_every_job_has_a_schedule_or_is_a_service():
    for name, job in _templates().items():
        assert job.get("KeepAlive") or "StartInterval" in job or "StartCalendarInterval" in job, name


def test_every_module_a_job_runs_exists_in_the_repo():
    """A template whose module was deleted loads fine and fails at every run.
    ``-m pkg.mod`` and ``__REPO__/path.py`` are the two ways a job names its code."""
    for name, job in _templates().items():
        args = [str(a) for a in job["ProgramArguments"]]
        if "-m" in args:
            module = args[args.index("-m") + 1]
            assert (ROOT / (module.replace(".", "/") + ".py")).exists(), f"{name}: no module {module}"
        scripts = [a for a in args if a.startswith(il.PLACEHOLDER_REPO) and a.endswith(".py")]
        for script in scripts:
            assert (ROOT / script[len(il.PLACEHOLDER_REPO) + 1 :]).exists(), f"{name}: no file {script}"
        assert "-m" in args or scripts, f"{name}: runs neither a module nor a script of the repo"


def _scheduler_modes_asked() -> dict[str, str]:
    """Job name -> the mode it passes to scripts/pipeline/scheduler.py."""
    asked = {}
    for name, job in _templates().items():
        args = [str(a) for a in job["ProgramArguments"]]
        for i, arg in enumerate(args):
            # both ways a job names its code: the script's path, or `-m` and the module
            if arg.endswith("scripts/pipeline/scheduler.py") or (
                arg == "scripts.pipeline.scheduler" and i > 0 and args[i - 1] == "-m"
            ):
                asked[name] = args[i + 1] if i + 1 < len(args) else ""
    return asked


def test_a_job_that_runs_the_scheduler_asks_for_a_mode_it_has():
    """The module exists, so `test_every_module_a_job_runs_exists_in_the_repo`
    passes, and the job still exits 2 at every run when the mode it names was
    taken out of the parser (the weekly monitor's `monitor`, 2026-12-06: the
    template and the mode go in one commit, and this is what says so)."""
    from scripts.pipeline import scheduler

    asked = _scheduler_modes_asked()
    assert {"morning", "evening", "settlement", "pre-kickoff-monitor", "odds-line-movement"} <= set(asked)
    for name, mode in asked.items():
        assert mode in scheduler.MODES, f"{name} runs `scheduler.py {mode}`, which the scheduler does not have"


def test_launchd_is_the_one_schedule():
    """The scheduler module carried a second one until 2026-12-06: a `daemon`
    mode on APScheduler (never installed) and a `cron-setup` printer, both on
    a typed table of "typical" kickoff times with a commit an hour before
    each. Started by hand it would have run every job beside launchd's."""
    from scripts.pipeline import scheduler

    assert not {"daemon", "cron-setup", "monitor"} & set(scheduler.MODES)
    assert not hasattr(scheduler, "SCHEDULE_CONFIG")
    importer = re.compile(r"^\s*(?:from|import)\s+(?:apscheduler|schedule|crontab)\b", re.M)
    offenders = []
    modules = [ROOT / "cli.py"]
    for folder in ("config", "features", "ml", "scraper", "scripts", "storage", "web"):
        modules.extend((ROOT / folder).rglob("*.py"))
    for path in modules:
        if importer.search(path.read_text(encoding="utf-8", errors="replace")):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"a clock-driven scheduler is imported by {offenders}: launchd is the one schedule"


# ---------------------------------------------------------------------------
# Drift check: installed copy vs the template RENDERED for this machine
# ---------------------------------------------------------------------------


def _template(dirpath: Path, name: str, script: str = "x.py") -> Path:
    dirpath.mkdir(parents=True, exist_ok=True)
    path = dirpath / f"{PREFIX}{name}.plist"
    path.write_bytes(
        plistlib.dumps({"Label": f"{PREFIX}{name}", "ProgramArguments": [il.PLACEHOLDER_PYTHON, f"__REPO__/{script}"]})
    )
    return path


@pytest.fixture
def machine(tmp_path):
    return il.Machine(
        repo=tmp_path / "checkout", python=tmp_path / "checkout" / ".venv" / "bin" / "python", home=tmp_path
    )


def _install(inst: Path, template: Path, machine: il.Machine) -> None:
    inst.mkdir(parents=True, exist_ok=True)
    (inst / template.name).write_bytes(il.render(template, machine))


def test_drift_check_names_missing_stripped_and_changed(tmp_path, machine):
    repo, inst = tmp_path / "repo", tmp_path / "installed"
    a, b, c = (_template(repo, n) for n in "abc")
    _template(repo, "d")
    _install(inst, a, machine)  # identical to the render
    (inst / b.name).write_bytes(b'["python3", "x.py"]')  # stripped
    (inst / c.name).write_bytes(il.render(c, machine).replace(b"x.py", b"y.py"))  # changed
    # d missing
    launchctl = f"1\t0\t{PREFIX}a\n-\t1\t{PREFIX}c\n-\t-9\t{PREFIX}b\n"
    out = check_launchd_plists(repo_dir=repo, installed_dir=inst, launchctl_output=launchctl, machine=machine)
    assert out["status"] == "WARNING"
    assert out["problems"] == [
        "b: stripped (not XML)",
        "c: differs from the rendered template",
        "d: not installed",
        "c: last exit 1",
    ]
    assert "install_launchd" in out["fix"]


def test_a_template_copied_verbatim_is_drift_not_a_match(tmp_path, machine):
    """The old check was byte-equality with the repo file. A hand-copied
    template (placeholders and all) would have passed it and never run."""
    repo, inst = tmp_path / "repo", tmp_path / "installed"
    a = _template(repo, "a")
    inst.mkdir()
    (inst / a.name).write_bytes(a.read_bytes())
    out = check_launchd_plists(
        repo_dir=repo, installed_dir=inst, launchctl_output=f"1\t0\t{PREFIX}a\n", machine=machine
    )
    assert out["problems"] == ["a: differs from the rendered template"]


def test_a_copy_rendered_for_another_checkout_is_drift(tmp_path, machine):
    """The exact failure of the move: installed copies still point at the old
    repo location. Same template, different machine → not a match."""
    repo, inst = tmp_path / "repo", tmp_path / "installed"
    a = _template(repo, "a")
    old = il.Machine(repo=Path("/somewhere/old/seriea-pipeline"), python=Path("/old/.pyenv/bin/python3"), home=tmp_path)
    _install(inst, a, old)
    out = check_launchd_plists(
        repo_dir=repo, installed_dir=inst, launchctl_output=f"1\t0\t{PREFIX}a\n", machine=machine
    )
    assert out["problems"] == ["a: differs from the rendered template"]


def test_left_to_itself_the_check_judges_against_the_recorded_interpreter(tmp_path, monkeypatch):
    """The health monitor passes no machine. An install made with --python must
    not read as 18 drifted jobs on every cycle, and a default-interpreter copy
    sitting next to that record IS drift (two interpreters, one install)."""
    import json

    checkout, repo, inst = tmp_path / "checkout", tmp_path / "repo", tmp_path / "installed"
    other = tmp_path / "other" / "python3"
    other.parent.mkdir()
    other.write_text("#!/bin/sh\n")
    other.chmod(0o755)
    record = checkout / il.INSTALL_RECORD
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"repo": str(checkout), "python": str(other)}))
    monkeypatch.setattr(il, "REPO_ROOT", checkout)
    a, b = _template(repo, "a"), _template(repo, "b")
    _install(inst, a, il.Machine(repo=checkout, python=other, home=Path.home()))
    _install(inst, b, il.Machine.here())  # the default .venv interpreter
    out = check_launchd_plists(
        repo_dir=repo, installed_dir=inst, launchctl_output=f"1\t0\t{PREFIX}a\n1\t0\t{PREFIX}b\n"
    )
    assert out["problems"] == ["b: differs from the rendered template"]


def test_drift_check_is_ok_when_everything_matches(tmp_path, machine):
    repo, inst = tmp_path / "repo", tmp_path / "installed"
    _install(inst, _template(repo, "a"), machine)
    out = check_launchd_plists(
        repo_dir=repo, installed_dir=inst, launchctl_output=f"123\t0\t{PREFIX}a\n", machine=machine
    )
    assert out["status"] == "OK", out


def test_an_installed_job_that_is_not_loaded_is_named(tmp_path, machine):
    repo, inst = tmp_path / "repo", tmp_path / "installed"
    _install(inst, _template(repo, "a"), machine)
    out = check_launchd_plists(
        repo_dir=repo, installed_dir=inst, launchctl_output="1\t0\tcom.apple.x\n", machine=machine
    )
    assert out["problems"] == ["a: installed but not loaded"]


def test_a_retired_job_still_installed_is_named(tmp_path, machine):
    repo, inst = tmp_path / "repo", tmp_path / "installed"
    _install(inst, _template(repo, "a"), machine)
    (inst / f"{PREFIX}sofascore-watcher.plist").write_bytes(b"<plist/>")
    listing = f"1\t0\t{PREFIX}a\n-\t0\t{PREFIX}scrape-epl-current\n"
    out = check_launchd_plists(repo_dir=repo, installed_dir=inst, launchctl_output=listing, machine=machine)
    assert out["problems"] == [
        "scrape-epl-current: retired job still installed or loaded",
        "sofascore-watcher: retired job still installed or loaded",
    ]


def test_drift_check_fails_closed_when_launchctl_is_unavailable(tmp_path, machine):
    repo, inst = tmp_path / "repo", tmp_path / "installed"
    _install(inst, _template(repo, "a"), machine)
    out = check_launchd_plists(repo_dir=repo, installed_dir=inst, launchctl_output=None, machine=machine)
    assert out["status"] == "WARNING" and "launchctl" in out["detail"]


def test_every_mode_the_scheduler_accepts_has_a_branch():
    """The plists are held to `MODES`; nothing held `MODES` to `main()`. A mode
    added to the tuple and not to the chain was accepted, did nothing and
    exited 0: a scheduled job that never runs and never fails."""
    import ast

    from scripts.pipeline import scheduler

    tree = ast.parse(Path(scheduler.__file__).read_text())
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    branched = set()
    for node in ast.walk(main):
        if (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Attribute)
            and node.left.attr == "mode"
            and len(node.comparators) == 1
            and isinstance(node.comparators[0], ast.Constant)
        ):
            branched.add(node.comparators[0].value)
    assert branched == set(scheduler.MODES)
    # and the chain ends on an error, not on silence
    assert "parser.error(" in ast.get_source_segment(Path(scheduler.__file__).read_text(), main)
