#!/usr/bin/env python3
"""Install the pipeline's launchd jobs on THIS machine.

``config/launchd/com.seriea-pipeline.<job>.plist`` are TEMPLATES, not installable
files: they name the interpreter as ``__PYTHON__`` and the repository as
``__REPO__`` and carry only what is specific to the job (label, command,
schedule, the odd extra environment variable). Until 2026-12 every one of them
hardcoded ``/Users/<user>/Projects/seriea-pipeline`` and a pyenv interpreter, so
moving the repo — or the Mac — left 21 jobs pointing at paths that did not
exist, and the only install procedure was a ``launchctl load`` loop in a doc.

Rendering (``render``) fills the placeholders and adds the part that is the
SAME for every job, so it cannot drift between files:

* ``EnvironmentVariables``: ``HOME``, ``PYTHONPATH=<repo>`` and a ``PATH`` that
  starts with the interpreter's own ``bin`` (a child ``python3`` resolves to the
  same venv), then ``/opt/homebrew/bin`` and the system directories;
* ``WorkingDirectory=<repo>``;
* ``StandardOutPath`` / ``StandardErrorPath`` = ``<repo>/logs/launchd-<job>.log``
  and ``launchd-<job>-err.log``.

A template that sets one of those itself is refused: one definition, here.

The repo root is derived from this file's location; the interpreter is
``<repo>/.venv/bin/python`` unless ``--python`` says otherwise.

RunAtLoad rule
--------------
A job runs at load ONLY when that run costs nothing the next scheduled tick
would not have cost anyway:

1. **KeepAlive services** (web-dashboard, telegram-bot, live-loop) — launchd has
   to start them at bootstrap anyway; that is what a service is.
2. **Short-interval pollers that decide from state what is due**
   (health-monitor every 30 min, pre-kickoff-monitor every 15, settlement every
   5, remote-control every 5): each run asks "is a kickoff stage undispatched /
   a bet pending / a check due / the Remote Control session gone?" and does only
   that, so a run at load does the work of the tick a few minutes later and
   removes the blind interval after a boot.

Everything on a calendar (``StartCalendarInterval``: morning, evening, the
digest, the retrain, every refresh) NEVER runs at load, and neither does the
hourly odds-line-movement snapshot, which pays for an Odds API fetch on every
run inside a match window whatever ran before it. A calendar job that runs at
load is an extra, unscheduled execution on every login / reinstall — the
duplicate full pipeline run CLAUDE.md records ("Daily Odds API spend spikes
after Mac wake/launchctl reload"), a second Telegram digest, a retrain at
log-in. launchd runs a calendar slot missed while the Mac was ASLEEP once on
wake. A slot missed while it was powered off or logged out is NOT replayed:
that run is skipped and the next slot runs — the price of the rule, paid at
most once per reboot. ``tests/test_launchd_plists_vendored.py`` holds the rule.

Usage
-----
    .venv/bin/python scripts/utils/install_launchd.py --dry-run   # render + lint, touch nothing
    .venv/bin/python scripts/utils/install_launchd.py             # install every job
    .venv/bin/python scripts/utils/install_launchd.py --status
    .venv/bin/python scripts/utils/install_launchd.py --only web-dashboard telegram-bot
    .venv/bin/python scripts/utils/install_launchd.py --skip matchweek-retrain
    .venv/bin/python scripts/utils/install_launchd.py --uninstall

Installing, per job: ``launchctl bootout``, wait until launchd has really let
go, write the rendered plist atomically into ``~/Library/LaunchAgents``,
``bootstrap gui/$UID``, then check the label is loaded. The file is written only
AFTER the old definition is confirmed unloaded, so "the installed file equals
the render and the job is loaded" can only mean "launchd runs this render".
It is idempotent and it does not interrupt work:

* a job whose installed file already equals the render and which is loaded is
  left alone (``unchanged``) — no reload, so a second run costs nothing;
* a job that is RUNNING right now and is not a KeepAlive service is not
  reloaded (``DEFERRED``, exit 1): ``bootout`` kills the whole process group,
  and that would be the morning pipeline at minute 10 of 23 or a T-30 bet
  commit halfway through the journal write. Rerun when it has finished. The
  same goes for a job launchd could not report on: unknown is not idle.

``--force`` reloads everything regardless. Jobs in ``RETIRED_JOBS`` are booted
out and their installed files removed, except under ``--only`` (which touches
the named jobs and nothing else).

Loaded / running / last exit are read with ``launchctl print gui/$UID/<label>``,
one label at a time and at the moment they are needed — never from
``launchctl list``, which answers for the CALLER's session: over SSH that is
not the login session the jobs live in, and every job would read "not loaded".

One interpreter per checkout. The one an install asked for is recorded in
``data/monitoring/launchd_install.json`` and STICKS: later runs without
``--python`` (a rerun, ``--only``, ``--status``, the health check) use it, so
an install made with ``--python`` is neither undone by the next plain run nor
read as drift, while a plist hand-edited to some other interpreter is. Changing
it is a full install: a partial one that would leave the other installed jobs
on the old interpreter is refused.

Refused: a missing interpreter; a checkout that is a linked git worktree (its
directory disappears when the worktree is removed, and every job with it)
unless ``--allow-worktree`` says it is meant; no ``gui/$UID`` domain (nobody is
logged in at the console — LaunchAgents have nowhere to load).

NEVER ``plutil -convert json`` a launchd plist (that is what once stripped all
of them to bare arrays). ``plutil -lint`` is the only plutil call made here.
"""

from __future__ import annotations

import argparse
import json
import os
import plistlib
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = REPO_ROOT / "config" / "launchd"
#: Relative to the repo: which interpreter the last install rendered for.
INSTALL_RECORD = Path("data") / "monitoring" / "launchd_install.json"

LABEL_PREFIX = "com.seriea-pipeline."
PLACEHOLDER_REPO = "__REPO__"
PLACEHOLDER_PYTHON = "__PYTHON__"

#: Jobs that used to be installed and must not survive an install on any
#: machine: their source is gone for scheduling purposes (FBref behind a
#: Cloudflare challenge, the Sofascore API behind its own) and two of the three
#: exist only for the Premier League, which is not an active league.
#:
#: What each retirement costs, so that nobody has to rediscover it:
#:   friendlies-refresh  the pre-season friendly signal of the old line-up
#:                       predictor. Its scraper is deleted with that predictor
#:                       (2026-12-05): the new one reads the match record only.
#:   sofascore-watcher   the Premier League live table and the heartbeat
#:                       /api/data-freshness used to demand (it no longer does
#:                       while the job has no template: ``has_template``).
#:   scrape-epl-current  the Premier League FBref match reports.
#:   refresh-understat   Understat's per-player season xG (understat_players.parquet:
#:                       the fantacalcio board and two display endpoints read it
#:                       when it exists). The site answers 200 with a page that
#:                       holds no data (measured 2026-12-05, data endpoint
#:                       included), so the job exited 1 every Tuesday. Player xG
#:                       in the features comes from the ESPN record's own shot
#:                       model and never depended on it.
#:   weekly-monitor      one alert, Monday 06:00: "the mean closing-line value of
#:                       the last two weeks is 1.5 points under the two weeks
#:                       before". A bet's CLV has a spread of 10.9 points and a
#:                       fortnight holds one to four bets: with the journal's own
#:                       values shuffled over its dates (nothing changing) the
#:                       rule fires on 31% of pairs (measured 2026-12-06), and
#:                       169 of the 173 closing prices it read name no source.
#:                       The record that decides anything on CLV is the gate's
#:                       (`market_promotion`: same-book movement, z >= 2.5).
#: To bring one back: restore its template under config/launchd/ from git
#: history (without the hardcoded paths), delete its name here, reinstall.
RETIRED_JOBS: tuple[str, ...] = (
    "friendlies-refresh",
    "odds-edge-scanner",
    "refresh-understat",
    "scrape-epl-current",
    "sofascore-watcher",
    "weekly-monitor",
)

#: Keys the renderer owns. A template that sets one is refused.
RENDERER_OWNED_KEYS: tuple[str, ...] = ("WorkingDirectory", "StandardOutPath", "StandardErrorPath")
RENDERER_OWNED_ENV: tuple[str, ...] = ("HOME", "PATH", "PYTHONPATH")
SYSTEM_PATH: tuple[str, ...] = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin")

LAUNCHCTL = "/bin/launchctl"
PLUTIL = "/usr/bin/plutil"

#: ``launchctl bootout`` returns before the job is gone; ``bootstrap`` straight
#: after it fails with "Bootstrap failed: 5: Input/output error". Poll, then retry.
#: 60 polls = 30s: launchd SIGKILLs a job that ignores SIGTERM after 20s.
BOOTOUT_POLLS = 60
BOOTSTRAP_ATTEMPTS = 3
POLL_SECONDS = 0.5

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]
#: A launchd job dictionary, as plistlib reads and writes it.
Job = dict[str, Any]


class TemplateError(ValueError):
    """A template under config/launchd/ breaks the rendering contract."""


class InstallRefused(RuntimeError):
    """A precondition for installing is not met; nothing was touched."""


@dataclass(frozen=True)
class Machine:
    """Everything a template needs to become an installable plist."""

    repo: Path
    python: Path
    home: Path

    @classmethod
    def here(cls, python: Path | str | None = None) -> Machine:
        # abspath, never resolve(): a venv's python is a symlink to the base
        # interpreter, and following it would run the jobs outside the venv.
        py = Path(os.path.abspath(Path(python).expanduser())) if python else default_python(REPO_ROOT)
        return cls(repo=REPO_ROOT, python=py, home=Path.home())

    @classmethod
    def installed(cls, python: Path | str | None = None) -> Machine:
        """The machine every mode works with: an explicit ``--python``, else the
        interpreter the last install on this checkout recorded, else the
        default. Install and dry-run render for it, ``--status`` and the health
        check compare against it."""
        default = cls.here(python)
        if python:
            return default
        recorded = recorded_python(default.repo)
        return replace(default, python=recorded) if recorded else default


def default_python(repo: Path) -> Path:
    return repo / ".venv" / "bin" / "python"


def _usable(python: Path) -> bool:
    return python.is_file() and os.access(python, os.X_OK)


def recorded_python(repo: Path) -> Path | None:
    """The interpreter the last install from ``repo`` asked for, if it still
    exists. None when nothing was recorded, the record belongs to another
    checkout (a ``data/`` restored from a different machine) or is unreadable."""
    try:
        record = json.loads((repo / INSTALL_RECORD).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("repo") != str(repo) or not record.get("python"):
        return None
    python = Path(str(record["python"]))
    return python if _usable(python) else None


def record_install(machine: Machine) -> None:
    path = machine.repo / INSTALL_RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"repo": str(machine.repo), "python": str(machine.python), "installed_at": datetime.now(UTC).isoformat()}
    _atomic_write(path, (json.dumps(record, indent=1) + "\n").encode())


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def short_name(label: str) -> str:
    return label[len(LABEL_PREFIX) :] if label.startswith(LABEL_PREFIX) else label


def full_label(name: str) -> str:
    return name if name.startswith(LABEL_PREFIX) else LABEL_PREFIX + name


def template_paths(template_dir: Path = TEMPLATE_DIR) -> list[Path]:
    return sorted(Path(template_dir).glob(f"{LABEL_PREFIX}*.plist"))


def has_template(name: str, template_dir: Path = TEMPLATE_DIR) -> bool:
    """Is ``name`` a job this repo schedules at all?

    A check that requires the OUTPUT of a job asks this first: a file whose only
    writer has no template is missing by design, and a warning nothing scheduled
    can clear teaches the reader to ignore the ones that matter.
    """
    return (Path(template_dir) / f"{full_label(name)}.plist").is_file()


def _substitute(value: object, mapping: dict[str, str]) -> object:
    if isinstance(value, str):
        for placeholder, real in mapping.items():
            value = value.replace(placeholder, real)
        return value
    if isinstance(value, list):
        return [_substitute(v, mapping) for v in value]
    if isinstance(value, dict):
        return {k: _substitute(v, mapping) for k, v in value.items()}
    return value


def load_template(template: Path) -> Job:
    """Parse one template and enforce the contract ``render`` relies on."""
    template = Path(template)
    try:
        job = plistlib.loads(template.read_bytes())
    except Exception as exc:  # noqa: BLE001 - any parse failure is the same finding
        raise TemplateError(f"{template.name}: not a readable XML plist ({type(exc).__name__}: {exc})") from exc
    if not isinstance(job, dict):
        raise TemplateError(f"{template.name}: top level is {type(job).__name__}, not a dict (stripped?)")
    label = job.get("Label")
    if label != template.stem or not str(label).startswith(LABEL_PREFIX):
        raise TemplateError(f"{template.name}: Label {label!r} does not match the filename")
    args = job.get("ProgramArguments")
    if not isinstance(args, list) or not args or args[0] != PLACEHOLDER_PYTHON:
        raise TemplateError(f"{template.name}: ProgramArguments must start with {PLACEHOLDER_PYTHON}")
    owned = [k for k in RENDERER_OWNED_KEYS if k in job]
    owned += [f"EnvironmentVariables.{k}" for k in RENDERER_OWNED_ENV if k in (job.get("EnvironmentVariables") or {})]
    if owned:
        raise TemplateError(f"{template.name}: sets {', '.join(owned)} — the renderer owns those")
    return job


def common_environment(machine: Machine) -> dict[str, str]:
    """The env block every job gets. The interpreter's own bin comes first so a
    child process started as ``python3`` runs in the same environment."""
    path = [str(machine.python.parent)] + [p for p in SYSTEM_PATH if p != str(machine.python.parent)]
    return {"HOME": str(machine.home), "PATH": ":".join(path), "PYTHONPATH": str(machine.repo)}


def render_job(template: Path, machine: Machine) -> Job:
    """The job dictionary launchd will get on ``machine``."""
    job = _substitute(
        load_template(template),
        {PLACEHOLDER_REPO: str(machine.repo), PLACEHOLDER_PYTHON: str(machine.python)},
    )
    assert isinstance(job, dict)  # noqa: S101 - _substitute preserves the container type
    name = short_name(job["Label"])
    env = dict(job.get("EnvironmentVariables") or {})
    env.update(common_environment(machine))
    job["EnvironmentVariables"] = env
    job["WorkingDirectory"] = str(machine.repo)
    job["StandardOutPath"] = str(machine.repo / "logs" / f"launchd-{name}.log")
    job["StandardErrorPath"] = str(machine.repo / "logs" / f"launchd-{name}-err.log")
    return job


def _dump(job: Job) -> bytes:
    return plistlib.dumps(job, fmt=plistlib.FMT_XML, sort_keys=True)


def render(template: Path, machine: Machine) -> bytes:
    """The exact bytes installed for ``template`` on ``machine`` (XML, sorted keys)."""
    return _dump(render_job(template, machine))


def select_templates(
    template_dir: Path = TEMPLATE_DIR,
    only: Iterable[str] | None = None,
    skip: Iterable[str] | None = None,
) -> list[Path]:
    """Templates narrowed by ``--only`` / ``--skip`` (short names or full labels)."""
    templates = template_paths(template_dir)
    known = {t.stem for t in templates}
    wanted = {full_label(n) for n in (only or [])}
    unwanted = {full_label(n) for n in (skip or [])}
    unknown = sorted((wanted | unwanted) - known)
    if unknown:
        raise InstallRefused(
            f"unknown job(s): {', '.join(short_name(u) for u in unknown)}. "
            f"Known: {', '.join(short_name(k) for k in sorted(known))}"
        )
    return [t for t in templates if (not wanted or t.stem in wanted) and t.stem not in unwanted]


# ---------------------------------------------------------------------------
# Describing a job (dry-run table)
# ---------------------------------------------------------------------------

_WEEKDAYS = ("Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _describe_calendar(entry: Job) -> str:
    when = f"{int(entry.get('Hour', 0)):02d}:{int(entry.get('Minute', 0)):02d}"
    if "Weekday" in entry:
        return f"{_WEEKDAYS[int(entry['Weekday']) % 8]} {when}"
    return when


def describe_schedule(job: Job) -> str:
    parts: list[str] = []
    if job.get("KeepAlive"):
        parts.append("always on (KeepAlive)")
    if "StartInterval" in job:
        seconds = int(job["StartInterval"])
        parts.append(f"every {seconds // 60} min" if seconds % 60 == 0 else f"every {seconds}s")
    cal = job.get("StartCalendarInterval")
    if cal:
        entries = cal if isinstance(cal, list) else [cal]
        slots = [_describe_calendar(e) for e in entries]
        weekly = any("Weekday" in e for e in entries)
        parts.append(("weekly " if weekly else "daily ") + ", ".join(slots))
    if job.get("RunAtLoad"):
        parts.append("+ at load")
    return " ".join(parts) or "never (no schedule)"


def describe_command(job: Job, machine: Machine) -> str:
    """The command with the repo root factored out, for a readable table."""
    repo = str(machine.repo)
    shown = []
    for arg in job.get("ProgramArguments", []):
        arg = str(arg)
        if arg.startswith(repo + "/"):
            arg = arg[len(repo) + 1 :]
        shown.append(arg)
    extra = {k: v for k, v in (job.get("EnvironmentVariables") or {}).items() if k not in RENDERER_OWNED_ENV}
    prefix = "".join(f"{k}={v} " for k, v in sorted(extra.items()))
    return prefix + " ".join(shown)


# ---------------------------------------------------------------------------
# launchctl
# ---------------------------------------------------------------------------


def real_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run launchctl / plutil for real. Refuses under pytest: a test that
    reaches this would load or unload a job on the developer's machine."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        raise RuntimeError(f"real {Path(argv[0]).name} call under pytest: {list(argv)} — inject a fake runner")
    try:
        return subprocess.run(list(argv), capture_output=True, text=True, timeout=60, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError) as exc:
        # Missing binary or a hang: report it as a failed command so the caller's
        # own handling (retry, "could not verify", FAILED line) decides, mid-install
        # included, instead of a traceback with half the jobs reloaded.
        return subprocess.CompletedProcess(list(argv), 127, "", f"{type(exc).__name__}: {exc}")


@dataclass(frozen=True)
class Service:
    """What launchd holds for one label in ``gui/<uid>``."""

    known: bool  # False: launchd could not be asked — neither "loaded" nor "not loaded"
    loaded: bool = False
    pid: str = "-"  # "-" idle, a number, or "?" (not idle, and no pid could be read)
    last_exit: str = "-"

    @property
    def running(self) -> bool:
        return self.pid != "-"


def _no_such_service(done: subprocess.CompletedProcess[str]) -> bool:
    """``launchctl print`` saying launchd does not hold the label (exit 113,
    'Could not find service'). A missing DOMAIN is exit 112 and is not this."""
    return done.returncode == 113 or "Could not find service" in f"{done.stderr}{done.stdout}"


def service_state(label: str, uid: int, runner: Runner) -> Service:
    """One label, in the domain the installer changes, now.

    Loaded-or-not comes from the exit code alone. The pid is parsed from the
    report, whose layout Apple does not promise, so the reading fails CLOSED: a
    loaded job is idle only when launchd says so in words (``state = not
    running``); anything else without a readable pid is "?" and counts as
    running — a layout change must not turn into "nothing is running, reload
    it all".
    """
    done = runner([LAUNCHCTL, "print", f"gui/{uid}/{label}"])
    if done.returncode != 0:
        return Service(known=_no_such_service(done))
    fields: dict[str, str] = {}
    for line in done.stdout.splitlines():
        if line.startswith("\t") and not line.startswith("\t\t"):  # top level of the report only
            key, sep, value = line.strip().partition(" = ")
            if sep:
                fields.setdefault(key, value)
    pid = fields.get("pid", "")
    if not pid.isdigit():
        pid = "-" if fields.get("state") in ("not running", "waiting") else "?"
    last_exit = fields.get("last exit code", "")
    if not last_exit.lstrip("-").isdigit():
        signal = fields.get("last terminating signal", "").rpartition(": ")[2]  # "Terminated: 15"
        last_exit = f"-{signal}" if signal.isdigit() else "-"
    return Service(known=True, loaded=True, pid=pid, last_exit=last_exit)


def parse_listing(text: str | None) -> dict[str, tuple[str, str]] | None:
    """A listing handed over as text — one ``pid<TAB>last exit<TAB>label`` row
    per loaded job — → {label: (pid, last_exit)} for OUR jobs. This is the form
    the health check accepts from a caller that already asked launchd. None in,
    None out (the caller must be able to tell "not loaded" from "could not ask")."""
    if text is None:
        return None
    listing: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2].startswith(LABEL_PREFIX):
            listing[parts[2].strip()] = (parts[0].strip(), parts[1].strip())
    return listing


def launchctl_listing(runner: Runner, uid: int, labels: Iterable[str]) -> dict[str, tuple[str, str]] | None:
    """{label: (pid, last_exit)} for the ``labels`` loaded in ``gui/<uid>``; None
    when launchd could not report on one of them (unknown is not "not loaded")."""
    listing: dict[str, tuple[str, str]] = {}
    for label in labels:
        state = service_state(label, uid, runner)
        if not state.known:
            return None
        if state.loaded:
            listing[label] = (state.pid, state.last_exit)
    return listing


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JobStatus:
    label: str
    installed: bool
    stripped: bool = False  # installed, but not XML (a bare array — see CLAUDE.md)
    matches: bool | None = None  # None: not installed, nothing to compare
    loaded: bool | None = None  # None: launchctl could not be asked
    pid: str | None = None
    last_exit: str | None = None

    @property
    def name(self) -> str:
        return short_name(self.label)

    @property
    def ok(self) -> bool:
        return self.installed and not self.stripped and bool(self.matches) and bool(self.loaded)


def job_status(
    template: Path,
    machine: Machine,
    installed_dir: Path,
    listing: dict[str, tuple[str, str]] | None,
) -> JobStatus:
    """One job against the render for ``machine``.

    Pass ``Machine.installed()`` to judge what is on disk: it names the
    interpreter the last install recorded, so a ``--python`` install does not
    read as drifted forever, while an installed copy naming any OTHER
    interpreter (a hand edit, the old machine's pyenv path, a second install
    with a different flag) does — a stricter rule than "any interpreter that
    exists", which would wave through ``/usr/bin/python3`` and its missing deps.
    """
    label = Path(template).stem
    installed = Path(installed_dir) / f"{label}.plist"
    loaded: bool | None = None
    pid = last_exit = None
    if listing is not None:
        loaded = label in listing
        if loaded:
            pid, last_exit = listing[label]
    if not installed.exists():
        return JobStatus(label, installed=False, loaded=loaded, pid=pid, last_exit=last_exit)
    body = installed.read_bytes()
    if not body.lstrip().startswith(b"<"):
        return JobStatus(
            label, installed=True, stripped=True, matches=False, loaded=loaded, pid=pid, last_exit=last_exit
        )
    matches = body == render(template, machine)
    return JobStatus(label, installed=True, matches=matches, loaded=loaded, pid=pid, last_exit=last_exit)


def retired_still_installed(installed_dir: Path, listing: dict[str, tuple[str, str]] | None) -> list[str]:
    """Retired jobs that still have a file in LaunchAgents or are still loaded."""
    found = []
    for name in RETIRED_JOBS:
        label = full_label(name)
        if (Path(installed_dir) / f"{label}.plist").exists() or (listing is not None and label in listing):
            found.append(label)
    return found


def collect_status(
    machine: Machine,
    installed_dir: Path,
    runner: Runner,
    templates: Sequence[Path],
    uid: int,
) -> tuple[list[JobStatus], list[str]]:
    labels = [t.stem for t in templates] + [full_label(name) for name in RETIRED_JOBS]
    listing = launchctl_listing(runner, uid, labels)
    statuses = [job_status(t, machine, installed_dir, listing) for t in templates]
    return statuses, retired_still_installed(installed_dir, listing)


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


def lint(rendered: dict[str, bytes], runner: Runner) -> list[str]:
    """``plutil -lint`` every rendered plist in a temp dir. Returns the failures."""
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="seriea-launchd-") as tmp:
        for label, body in rendered.items():
            path = Path(tmp) / f"{label}.plist"
            path.write_bytes(body)
            done = runner([PLUTIL, "-lint", str(path)])
            if done.returncode != 0:
                failures.append(f"{short_name(label)}: {(done.stdout or done.stderr or '').strip()}")
    return failures


def _atomic_write(path: Path, body: bytes) -> None:
    """Write-then-rename in the same directory, so launchd never reads half a file."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(body)
    os.chmod(tmp, 0o644)  # launchd refuses a group- or world-writable plist, whatever the umask
    os.replace(tmp, path)


def _bootout(label: str, uid: int, runner: Runner, sleep: Callable[[float], None]) -> str | None:
    """Unload ``label`` and wait until launchd has really let go of it. Returns
    None once it is CONFIRMED gone, else why it could not be confirmed — the
    caller must not go on to write a new definition next to a loaded old one."""
    target = f"gui/{uid}/{label}"
    runner([LAUNCHCTL, "bootout", target])  # non-zero just means "was not loaded"
    for _ in range(BOOTOUT_POLLS):
        done = runner([LAUNCHCTL, "print", target])
        if _no_such_service(done):
            return None
        if done.returncode != 0:
            return f"launchd could not confirm the unload (launchctl print exit {done.returncode})"
        sleep(POLL_SECONDS)
    return f"still loaded {BOOTOUT_POLLS * POLL_SECONDS:.0f}s after bootout"


def _bootstrap(path: Path, uid: int, runner: Runner, sleep: Callable[[float], None]) -> str | None:
    """Load ``path``. Returns None on success, else launchctl's complaint.

    ``enable`` first: a job once unloaded with ``launchctl unload -w`` / ``disable``
    carries a per-user override that makes bootstrap fail with "service is
    disabled" no matter what the plist says. Enabling an enabled job is a no-op.
    """
    runner([LAUNCHCTL, "enable", f"gui/{uid}/{path.stem}"])
    complaint = ""
    for attempt in range(BOOTSTRAP_ATTEMPTS):
        done = runner([LAUNCHCTL, "bootstrap", f"gui/{uid}", str(path)])
        if done.returncode == 0:
            return None
        complaint = (done.stderr or done.stdout or f"exit {done.returncode}").strip()
        if attempt + 1 < BOOTSTRAP_ATTEMPTS:
            sleep(POLL_SECONDS * 2)
    return complaint


def preflight(
    machine: Machine,
    *,
    allow_worktree: bool = False,
    selected: Sequence[Path] = (),
    installed_dir: Path | None = None,
    runner: Runner | None = None,
    uid: int | None = None,
) -> list[str]:
    """Everything that refuses an install, before anything is touched; warn
    (returned) without a .env. The interpreter and the worktree are always
    checked; the interpreter change needs ``selected`` + ``installed_dir``; the
    login session needs ``runner`` + ``uid`` (a dry run does not ask launchd)."""
    if not _usable(machine.python):
        raise InstallRefused(
            f"interpreter not found or not executable: {machine.python}\n"
            f"Create the venv first (uv venv / python3 -m venv .venv in {machine.repo}) or pass --python."
        )
    if (machine.repo / ".git").is_file() and not allow_worktree:
        # In a linked worktree .git is a FILE pointing at the main checkout.
        raise InstallRefused(
            f"{machine.repo} is a linked git worktree: every job would run from a directory that "
            "disappears when the worktree is removed.\n"
            "Run the installer from the main checkout, or pass --allow-worktree if this is meant."
        )
    if selected and installed_dir is not None:
        stranded = stranded_by_interpreter_change(machine, selected, installed_dir)
        if stranded:
            raise InstallRefused(
                f"this run would record {machine.python} as the interpreter, while {len(stranded)} installed "
                f"job(s) outside it stay rendered for the one in use now ({', '.join(stranded)}) and would "
                "read as drift from then on.\nChanging the interpreter is a full install: rerun without "
                "--only / --skip."
            )
    if runner is not None and uid is not None and runner([LAUNCHCTL, "print", f"gui/{uid}"]).returncode != 0:
        raise InstallRefused(
            f"launchd has no gui/{uid} domain: LaunchAgents load into the login session of user {uid}, "
            "which exists only while that user is logged in at the console.\n"
            "Log in (on a headless Mac: turn on automatic login), then rerun."
        )
    warnings = []
    if not (machine.repo / ".env").exists():
        warnings.append(
            f"{machine.repo / '.env'} is missing — jobs will start, but anything needing an API key "
            "(Odds API, Telegram, Groq) will fail or stay silent."
        )
    return warnings


def stranded_by_interpreter_change(machine: Machine, selected: Sequence[Path], installed_dir: Path) -> list[str]:
    """Jobs OUTSIDE ``selected`` whose installed plist matches the interpreter in
    use now and would stop matching once this run recorded ``machine.python``.

    The record holds one interpreter for the checkout. `--only a --python X`
    would move it to X with every other job still rendered for the old one:
    `--status` and the health check would call all of them drifted, on every
    cycle, although each runs under the interpreter it was installed with.
    """
    in_use = replace(machine, python=recorded_python(machine.repo) or default_python(machine.repo))
    if in_use.python == machine.python:
        return []
    chosen = {Path(t).stem for t in selected}
    stranded = []
    for other in template_paths(Path(selected[0]).parent):
        if other.stem in chosen:
            continue
        try:
            body = (Path(installed_dir) / f"{other.stem}.plist").read_bytes()
        except OSError:
            continue
        if body == render(other, in_use):
            stranded.append(short_name(other.stem))
    return stranded


def remove_retired(
    installed_dir: Path, uid: int, runner: Runner, sleep: Callable[[float], None]
) -> list[tuple[str, str | None]]:
    """Unload and delete every retired job still around. [(label, complaint)]:
    complaint None when it is gone, else why launchd still holds it (the file
    is removed either way, so it is gone at the next login at the latest)."""
    removed: list[tuple[str, str | None]] = []
    for name in RETIRED_JOBS:
        label = full_label(name)
        dest = Path(installed_dir) / f"{label}.plist"
        if not dest.exists() and not service_state(label, uid, runner).loaded:
            continue
        complaint = _bootout(label, uid, runner, sleep)
        dest.unlink(missing_ok=True)
        removed.append((label, complaint))
    return removed


def install(
    machine: Machine,
    templates: Sequence[Path],
    installed_dir: Path,
    runner: Runner,
    uid: int,
    *,
    retire: bool = True,
    force: bool = False,
    allow_worktree: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    out: Callable[[str], None] = print,
) -> int:
    """Render, lint, write and (re)load ``templates``. 0 only if every job is
    installed and loaded. See the module docstring for what is left alone
    (unchanged) and what is put off (running, or unknown) unless ``force``."""
    for warning in preflight(
        machine,
        allow_worktree=allow_worktree,
        selected=templates,
        installed_dir=Path(installed_dir),
        runner=runner,
        uid=uid,
    ):
        out(f"WARNING: {warning}")
    jobs = {t.stem: render_job(t, machine) for t in templates}
    rendered = {label: _dump(job) for label, job in jobs.items()}
    failures = lint(rendered, runner)
    if failures:
        raise InstallRefused("plutil -lint rejected: " + "; ".join(failures))

    try:
        Path(installed_dir).mkdir(parents=True, exist_ok=True)
        (machine.repo / "logs").mkdir(exist_ok=True)
    except OSError as exc:
        raise InstallRefused(f"cannot create a directory the jobs need: {exc}") from exc

    out(f"interpreter: {machine.python}")
    # Recorded BEFORE any job is touched: it is the interpreter this checkout's
    # jobs are meant to run under from here on. A run that then defers or fails
    # some of them leaves those reading as drift until the rerun, which is what
    # they are, and the rerun (no --python needed) picks this interpreter up.
    try:
        record_install(machine)
    except OSError as exc:
        out(f"WARNING: could not record the interpreter in {machine.repo / INSTALL_RECORD}: {exc}")

    retired_left = False
    if retire:
        for label, complaint in remove_retired(installed_dir, uid, runner, sleep):
            if complaint:
                retired_left = True
                out(f"FAILED    {short_name(label)} — retired; installed file removed, but {complaint}")
            else:
                out(f"retired   {short_name(label)} (unloaded, installed file removed)")

    problems: dict[str, str] = {}
    deferred: dict[str, str] = {}
    unchanged: set[str] = set()
    for label, body in rendered.items():
        dest = Path(installed_dir) / f"{label}.plist"
        # Asked for THIS label right before acting on it, not once before the
        # loop: with 18 jobs and up to 30s of bootout polling each, a snapshot
        # is a minute old by the last job, and a run that started meanwhile
        # would be killed.
        state = service_state(label, uid, runner)
        if not force:
            try:
                same = dest.is_file() and dest.read_bytes() == body
            except OSError:
                same = False
            if same and state.loaded:
                unchanged.add(label)
                continue
            if not jobs[label].get("KeepAlive"):
                if not state.known:
                    deferred[label] = (
                        "launchd could not say whether it is running; a reload would kill a run in progress. "
                        "Rerun, or pass --force"
                    )
                    continue
                if state.running:
                    deferred[label] = (
                        f"running now (pid {state.pid}); a reload would kill that run. "
                        "Rerun when it has finished, or pass --force"
                    )
                    continue
        # bootout BEFORE the write: a new file next to a still-loaded old
        # definition is exactly what the "unchanged" test above cannot tell
        # from a finished install.
        complaint = _bootout(label, uid, runner, sleep)
        if complaint:
            problems[label] = f"{complaint} — nothing was written, launchd still holds the old definition"
            continue
        try:
            _atomic_write(dest, body)
        except OSError as exc:
            problems[label] = f"could not write {dest}: {exc} (the job is NOT loaded now)"
            continue
        complaint = _bootstrap(dest, uid, runner, sleep)
        if complaint:
            problems[label] = f"bootstrap failed: {complaint} (the job is NOT loaded now)"

    for label in rendered:
        if label in problems or label in deferred or label in unchanged:
            continue
        after = service_state(label, uid, runner)
        if not after.known:
            problems[label] = "launchd could not be asked — could not verify"
        elif not after.loaded:
            problems[label] = "not loaded after bootstrap"
    for label in rendered:
        name = short_name(label)
        if label in problems:
            out(f"FAILED    {name} — {problems[label]}")
        elif label in deferred:
            out(f"DEFERRED  {name} — {deferred[label]}")
        else:
            out(f"{'unchanged' if label in unchanged else 'installed'} {name}")
    good = len(rendered) - len(problems) - len(deferred)
    out(f"{good}/{len(rendered)} job(s) installed and loaded from {machine.repo}")
    return 1 if problems or deferred or retired_left else 0


def uninstall(
    templates: Sequence[Path],
    installed_dir: Path,
    runner: Runner,
    uid: int,
    *,
    retire: bool = True,
    sleep: Callable[[float], None] = time.sleep,
    out: Callable[[str], None] = print,
) -> int:
    labels = [t.stem for t in templates]
    if retire:
        labels += [full_label(n) for n in RETIRED_JOBS]
    failed = False
    for label in labels:
        dest = Path(installed_dir) / f"{label}.plist"
        complaint = _bootout(label, uid, runner, sleep)
        existed = dest.exists()
        try:
            dest.unlink(missing_ok=True)
        except OSError as exc:
            failed = True
            out(f"FAILED    {short_name(label)} — could not remove {dest}: {exc}")
            continue
        if complaint:
            failed = True
            out(f"FAILED    {short_name(label)} — file removed, but {complaint} (gone at the next login at the latest)")
            continue
        out(f"{'removed  ' if existed else 'absent   '} {short_name(label)}")
    return 1 if failed else 0


def dry_run(
    machine: Machine,
    templates: Sequence[Path],
    runner: Runner,
    out: Callable[[str], None] = print,
    *,
    allow_worktree: bool = False,
    installed_dir: Path | None = None,
) -> int:
    """Render to a temp dir, lint, print label / schedule / command. Touches
    nothing and never calls launchctl. 0 only when the real install would go
    ahead as far as that can be told without asking launchd: 2 when it would be
    refused, 1 when a rendered plist fails the lint."""
    out(f"repo:        {machine.repo}")
    out(f"interpreter: {machine.python}")
    refused = False
    try:
        for warning in preflight(
            machine, allow_worktree=allow_worktree, selected=templates, installed_dir=installed_dir
        ):
            out(f"WARNING: {warning}")
    except InstallRefused as why:
        refused = True
        out(f"WOULD REFUSE TO INSTALL: {why}")
    rendered = {t.stem: render(t, machine) for t in templates}
    failures = lint(rendered, runner)
    rows = []
    for t in templates:
        job = render_job(t, machine)
        rows.append((t.stem, describe_schedule(job), describe_command(job, machine)))
    w0 = max((len(r[0]) for r in rows), default=5)
    w1 = max((len(r[1]) for r in rows), default=8)
    out("")
    out(f"{'label'.ljust(w0)}  {'schedule'.ljust(w1)}  command")
    for name, schedule, command in rows:
        out(f"{name.ljust(w0)}  {schedule.ljust(w1)}  {command}")
    out("")
    if failures:
        for failure in failures:
            out(f"LINT FAILED  {failure}")
        return 1
    out(f"{len(rows)} job(s) rendered, plutil -lint OK for each. Nothing was installed.")
    return 2 if refused else 0


def print_status(
    statuses: Sequence[JobStatus],
    retired: Sequence[str],
    out: Callable[[str], None] = print,
) -> int:
    def yn(value: bool | None) -> str:
        return "?" if value is None else ("yes" if value else "NO")

    w0 = max((len(s.name) for s in statuses), default=3)
    out(f"{'job'.ljust(w0)}  installed  matches   loaded  pid    last exit")
    for s in statuses:
        matches = "STRIPPED" if s.stripped else ("-" if s.matches is None else yn(s.matches))
        out(
            f"{s.name.ljust(w0)}  {yn(s.installed).ljust(9)}  {matches.ljust(8)}  {yn(s.loaded).ljust(6)}  "
            f"{(s.pid or '-').ljust(5)}  {s.last_exit if s.last_exit is not None else '-'}"
        )
    for label in retired:
        out(f"RETIRED job still installed or loaded: {short_name(label)} (an install removes it)")
    bad = [s for s in statuses if not s.ok]
    out(f"{len(statuses) - len(bad)}/{len(statuses)} job(s) installed, matching the rendered template and loaded")
    return 1 if bad or retired else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None, runner: Runner = real_runner) -> int:
    ap = argparse.ArgumentParser(description="Install the pipeline's launchd jobs on this machine.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="render to a temp dir, lint, print the table; touch nothing"
    )
    mode.add_argument(
        "--status", action="store_true", help="per job: installed / matches template / loaded / last exit"
    )
    mode.add_argument("--uninstall", action="store_true", help="unload the jobs and remove their installed plists")
    ap.add_argument("--only", nargs="+", metavar="JOB", help="act on these jobs only (short name or full label)")
    ap.add_argument("--skip", nargs="+", metavar="JOB", help="act on every job except these")
    ap.add_argument(
        "--python",
        help="interpreter the jobs run under. Recorded, and used by every later run until another "
        "--python (default: the recorded one, else <repo>/.venv/bin/python)",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="reload every selected job, including unchanged ones and ones running right now",
    )
    ap.add_argument(
        "--allow-worktree",
        action="store_true",
        help="install from a linked git worktree (refused by default: the jobs die with the worktree)",
    )
    ap.add_argument(
        "--launch-agents-dir",
        default=str(Path.home() / "Library" / "LaunchAgents"),
        help="where installed plists live (default: ~/Library/LaunchAgents)",
    )
    args = ap.parse_args(argv)

    machine = Machine.installed(args.python)  # --python, else what the last install asked for, else the default
    installed_dir = Path(args.launch_agents_dir).expanduser()
    # Retired jobs are cleaned up unless the run is surgical: `--only web-dashboard`
    # must touch web-dashboard and nothing else. `--skip x` is still "everything but x".
    retire = not args.only
    try:
        templates = select_templates(TEMPLATE_DIR, args.only, args.skip)
        if not templates:
            raise InstallRefused("no job selected")
        if args.dry_run:
            return dry_run(machine, templates, runner, allow_worktree=args.allow_worktree, installed_dir=installed_dir)
        if args.status:
            print(f"compared against a render for: {machine.python}")
            return print_status(*collect_status(machine, installed_dir, runner, templates, os.getuid()))
        if args.uninstall:
            return uninstall(templates, installed_dir, runner, os.getuid(), retire=retire)
        return install(
            machine,
            templates,
            installed_dir,
            runner,
            os.getuid(),
            retire=retire,
            force=args.force,
            allow_worktree=args.allow_worktree,
        )
    except (InstallRefused, TemplateError) as refused:
        print(f"REFUSED: {refused}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
