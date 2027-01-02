# -*- coding: utf-8 -*-
"""Tests for the unified pyod CLI."""
import contextlib
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_pyod_cli_help():
    """Running `pyod --help` lists the three subcommands."""
    result = subprocess.run(
        [sys.executable, "-m", "pyod.cli", "--help"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert "install" in result.stdout
    assert "info" in result.stdout
    assert "mcp" in result.stdout


def test_pyod_info_runs():
    """`pyod info` prints version and detector counts, exit 0 in core install."""
    result = subprocess.run(
        [sys.executable, "-m", "pyod.cli", "info"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert "PyOD version" in result.stdout
    assert "detectors" in result.stdout.lower() or "Detectors" in result.stdout


def test_pyod_info_excludes_planned_detectors():
    """`pyod info` counts only buildable detectors (status != planned).

    A planned entry (e.g., LLMAD) has no backing module and must not inflate
    the reported total. Expected counts are computed from the live KB so the
    test does not hardcode a number that legitimate detector additions change;
    it only locks the invariant that planned entries are excluded.
    """
    from pyod.utils.ad_engine import ADEngine

    kb = ADEngine().kb.algorithms
    buildable = {n: a for n, a in kb.items() if a.get("status") != "planned"}
    expected_total = len(buildable)
    expected_tabular = sum(
        1 for a in buildable.values() if "tabular" in a.get("data_types", []))
    assert expected_total < len(kb), (
        "test precondition: KB should have at least one planned entry to "
        "exercise the exclusion; if none remain, drop this assertion")

    result = subprocess.run(
        [sys.executable, "-m", "pyod.cli", "info"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert f"{expected_total} total" in result.stdout, (
        f"expected '{expected_total} total' (buildable count) in: "
        f"{result.stdout}")
    assert f"{expected_tabular} tabular" in result.stdout, (
        f"expected '{expected_tabular} tabular' in: {result.stdout}")


def test_pyod_info_does_not_exit_without_mcp():
    """`pyod info` must not crash in a core install without the mcp extra.

    Regression test for the Task 1 mcp_server refactor: if
    pyod.mcp_server ever regresses to exiting at import time, `pyod info`
    would inherit the exit and this test would fail.
    """
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.modules['mcp'] = None; "
         "from pyod.cli import main; sys.exit(main(['info']))"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, (
        f"pyod info exited non-zero with mcp blocked: "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )


_REPO_ROOT = str(Path(__file__).resolve().parents[2])


def _isolated_info_command(claude_executable=None):
    # Parent-process mocks do not affect executable discovery in a child.
    code = (
        "from unittest.mock import patch\n"
        "from pyod.cli import main\n"
        "with patch('pyod.cli.shutil.which', "
        f"return_value={claude_executable!r}):\n"
        "    raise SystemExit(main(['info']))\n"
    )
    return [sys.executable, "-c", code]


def _isolated_home_env(home: Path) -> dict:
    """Return an env dict with HOME/USERPROFILE pointing at a clean directory.

    Used by tests that need to exercise the ``pyod info`` skill-install-state
    branches without leaking state from the test runner's real home dir
    (which may have ``~/.claude`` or ``~/.codex`` installed for unrelated
    reasons).

    Also injects the repo root into ``PYTHONPATH`` so subprocesses that
    run ``python -m pyod.cli`` from a temp cwd can still import ``pyod``.
    On developer workstations with an editable install this is redundant;
    on CI the workflow does not install pyod, so this is load-bearing.
    """
    env = os.environ.copy()
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)  # Windows equivalent of HOME
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        _REPO_ROOT + os.pathsep + existing_pp if existing_pp else _REPO_ROOT
    )
    return env


def _fake_skill(skills_dir: Path) -> Path:
    """Put a minimal od-expert SKILL.md under `skills_dir` and return it."""
    path = skills_dir / "od-expert" / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\nname: od-expert\n---\n")
    return path


def _run_info(home: Path, cwd: Path) -> str:
    """Run `pyod info` with a fake HOME and no `claude` executable."""
    result = subprocess.run(
        _isolated_info_command(),
        capture_output=True, text=True,
        cwd=str(cwd),
        env=_isolated_home_env(home),
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    return result.stdout


def test_pyod_info_project_local_only(tmp_path):
    """`pyod info` distinguishes project-local-only from user-global install.

    Regression test for the expanded skill-install-state rendering in
    `_cmd_info`. Sets up:
      - a fake project-local install under `tmp_path/.agents/skills/`
      - a clean HOME (no ~/.claude/ or ~/.codex/ under it)
    then runs `pyod info` with `cwd=tmp_path` and asserts the output
    reports the project-local install without claiming a user-global
    install or detecting any agent stack.
    """
    _fake_skill(tmp_path / ".agents" / "skills")

    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()

    result = subprocess.run(
        _isolated_info_command(),
        capture_output=True, text=True,
        cwd=str(tmp_path),
        env=_isolated_home_env(fake_home),
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert "INSTALLED (project)" in result.stdout
    assert "INSTALLED (user-global)" not in result.stdout
    # No agent dirs in fake_home: no "Detected agents" line, and "Read by"
    # follows the folder that holds the skill
    assert "Read by: Codex\n" in result.stdout
    assert "Detected agents:" not in result.stdout


def test_pyod_info_codex_detected_no_skill(tmp_path):
    """`pyod info` detects Codex via ~/.codex/ and advises --project install.

    Sets up a fake HOME containing only ``~/.codex/`` (no Claude Code, no
    project-local skill). `pyod info` must report Codex as detected and
    recommend ``pyod install skill --project`` rather than the Claude-Code-
    specific user-global command.
    """
    fake_home = tmp_path / "fake_home"
    (fake_home / ".codex").mkdir(parents=True)

    # cwd is a pristine directory with no project install
    work = tmp_path / "work"
    work.mkdir()

    result = subprocess.run(
        _isolated_info_command(),
        capture_output=True, text=True,
        cwd=str(work),
        env=_isolated_home_env(fake_home),
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert "NOT INSTALLED" in result.stdout
    assert "Codex" in result.stdout
    assert "pyod install skill --project" in result.stdout
    # Must NOT fall into the Claude-Code-specific branch
    assert "Claude Code (user-global)" not in result.stdout
    assert "no agent stacks detected" not in result.stdout


def test_pyod_info_codex_and_claude_both_detected(tmp_path):
    """Both ~/.claude.json and ~/.codex/ present, neither skill installed.

    Output must list both agents and show both install commands so the
    user knows which option fits their workflow.
    """
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir(parents=True, exist_ok=True)
    (fake_home / ".claude.json").touch()
    (fake_home / ".codex").mkdir(parents=True)

    work = tmp_path / "work"
    work.mkdir()

    result = subprocess.run(
        _isolated_info_command(),
        capture_output=True, text=True,
        cwd=str(work),
        env=_isolated_home_env(fake_home),
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert "NOT INSTALLED" in result.stdout
    # Pin the exact recommendation lines so a regression that drops one
    # branch cannot pass on a substring match (``pyod install skill`` is
    # a substring of ``pyod install skill --project``).
    assert "Claude Code (user-global): run `pyod install skill`" in result.stdout
    assert "Codex (project-local):" in result.stdout
    assert "`pyod install skill --project`" in result.stdout


def test_pyod_info_detects_claude_executable(tmp_path):
    """A Claude executable is sufficient without a user configuration file."""
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    result = subprocess.run(
        _isolated_info_command(claude_executable="mock-claude"),
        capture_output=True, text=True,
        cwd=str(tmp_path),
        env=_isolated_home_env(fake_home),
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert "Claude Code (user-global): run `pyod install skill`" in result.stdout
    assert "Codex (project-local):" not in result.stdout


def test_pyod_info_claude_dir_alone_is_not_detection(tmp_path):
    """A skill-created Claude directory is not evidence of an installation."""
    fake_home = tmp_path / "fake_home"
    (fake_home / ".claude" / "skills").mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    result = subprocess.run(
        _isolated_info_command(),
        capture_output=True, text=True,
        cwd=str(work),
        env=_isolated_home_env(fake_home),
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert "NOT INSTALLED (no agent stacks detected)" in result.stdout
    assert "Claude Code" not in result.stdout


def test_pyod_info_user_global_claude_plus_codex_detected(tmp_path):
    """User-global Claude install + Codex detected + no project install.

    The subtle branch flagged in Round 2 review. Claude's user-global
    skill does not help Codex, so the output must recommend an install
    for Codex even though Claude Code is already satisfied.
    """
    fake_home = tmp_path / "fake_home"
    # Pre-install od-expert user-globally for Claude Code
    user_skill = fake_home / ".claude" / "skills" / "od-expert"
    user_skill.mkdir(parents=True)
    (user_skill / "SKILL.md").write_text("---\nname: od-expert\n---\n")
    # Codex also present
    (fake_home / ".codex").mkdir(parents=True)

    # Pristine cwd (no project-local install)
    work = tmp_path / "work"
    work.mkdir()

    result = subprocess.run(
        _isolated_info_command(),
        capture_output=True, text=True,
        cwd=str(work),
        env=_isolated_home_env(fake_home),
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert "INSTALLED (user-global)" in result.stdout
    # Must explicitly flag the Codex gap and both remedies.
    assert "Codex detected but does not read the path(s) above" in result.stdout
    assert "`pyod install skill --project`" in result.stdout
    assert "`pyod install skill --target ~/.agents/skills`" in result.stdout


def test_install_skill_project_message_is_agent_neutral(tmp_path):
    """`pyod install skill --project` must not claim Claude-only activation.

    Regression test for the Round 2 finding that `_run_install` hardcoded
    a Claude-specific success message. For a project-local install, the
    output should use agent-neutral wording that covers both Claude Code
    and Codex.

    Uses explicit ``cwd`` + ``_isolated_home_env`` so the subprocess
    imports ``pyod`` via PYTHONPATH even on CI (no editable install).
    """
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    work = tmp_path / "work"
    work.mkdir()

    result = subprocess.run(
        [sys.executable, "-m", "pyod.cli", "install", "skill", "--project"],
        capture_output=True, text=True,
        cwd=str(work),
        env=_isolated_home_env(fake_home),
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert (work / ".agents" / "skills" / "od-expert" / "SKILL.md").is_file()
    # The Claude-only restart hint must NOT appear for project-local installs.
    assert "Restart your Claude Code session" not in result.stdout
    assert "Claude Code will auto-activate" not in result.stdout
    # The agent-neutral wording must appear.
    assert "project-local skill" in result.stdout
    assert "Codex" in result.stdout


def test_pyod_install_skill_to_target(tmp_path):
    """`pyod install skill --target <path>` writes od-expert/SKILL.md."""
    result = subprocess.run(
        [sys.executable, "-m", "pyod.cli", "install", "skill",
         "--target", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert (tmp_path / "od-expert" / "SKILL.md").is_file()
    # Output should use the canonical hyphenated name.
    assert "od-expert" in result.stdout


def test_pyod_install_skill_canonical_name_on_underscore_input(tmp_path):
    """Passing `--skill od_expert` still prints the canonical `od-expert`."""
    result = subprocess.run(
        [sys.executable, "-m", "pyod.cli", "install", "skill",
         "--skill", "od_expert", "--target", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert "Installed od-expert skill" in result.stdout
    assert "Installed od_expert skill" not in result.stdout


def test_pyod_install_skill_list():
    """`pyod install skill --list` prints available skills with canonical names."""
    result = subprocess.run(
        [sys.executable, "-m", "pyod.cli", "install", "skill", "--list"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert "od-expert" in result.stdout


def test_legacy_and_unified_install_match_in_process(tmp_path):
    """`pyod-install-skill ...` and `pyod install skill ...` match in-process.

    Compares return code, stdout (with the path line scrubbed), and
    stderr. An entry-point regression that changes exit behavior would
    fail here.
    """
    from pyod.skills import install_cli
    from pyod.cli import main as cli_main

    tmp_legacy = tmp_path / "legacy"
    tmp_unified = tmp_path / "unified"

    buf_legacy_out = io.StringIO()
    buf_legacy_err = io.StringIO()
    with contextlib.redirect_stdout(buf_legacy_out), \
         contextlib.redirect_stderr(buf_legacy_err):
        rc_legacy = install_cli(["--target", str(tmp_legacy)])

    buf_unified_out = io.StringIO()
    buf_unified_err = io.StringIO()
    with contextlib.redirect_stdout(buf_unified_out), \
         contextlib.redirect_stderr(buf_unified_err):
        rc_unified = cli_main(["install", "skill", "--target", str(tmp_unified)])

    assert rc_legacy == 0
    assert rc_unified == 0
    assert rc_legacy == rc_unified

    def _scrub(text):
        return "\n".join(
            line for line in text.splitlines()
            if "Installed od-expert skill to:" not in line
        )

    assert _scrub(buf_legacy_out.getvalue()) == _scrub(buf_unified_out.getvalue())
    assert buf_legacy_err.getvalue() == buf_unified_err.getvalue()


def test_legacy_and_unified_install_match_subprocess(tmp_path):
    """Subprocess parity test: real console scripts produce matching output.

    Runs the real `pyod` and `pyod-install-skill` commands through the
    entry-point shims rather than importing the functions directly.
    This catches wiring regressions the in-process test would miss
    (e.g., a console_scripts entry pointing at the wrong function).
    Skipped if either executable is not on PATH.
    """
    import shutil

    pyod_exe = shutil.which("pyod")
    legacy_exe = shutil.which("pyod-install-skill")
    if not pyod_exe or not legacy_exe:
        import pytest
        pytest.skip("pyod and/or pyod-install-skill not on PATH (editable install not wired up)")

    tmp_legacy = tmp_path / "legacy"
    tmp_unified = tmp_path / "unified"

    r_legacy = subprocess.run(
        [legacy_exe, "--target", str(tmp_legacy)],
        capture_output=True, text=True,
    )
    r_unified = subprocess.run(
        [pyod_exe, "install", "skill", "--target", str(tmp_unified)],
        capture_output=True, text=True,
    )

    assert r_legacy.returncode == 0, r_legacy.stderr
    assert r_unified.returncode == 0, r_unified.stderr
    assert r_legacy.returncode == r_unified.returncode

    def _scrub(text):
        return "\n".join(
            line for line in text.splitlines()
            if "Installed od-expert skill to:" not in line
        )

    assert _scrub(r_legacy.stdout) == _scrub(r_unified.stdout)
    assert r_legacy.stderr == r_unified.stderr
    assert (tmp_legacy / "od-expert" / "SKILL.md").is_file()
    assert (tmp_unified / "od-expert" / "SKILL.md").is_file()


def test_pyod_install_skill_copies_references_tree(tmp_path):
    """`pyod install skill --target <path>` must copy references/ subdir too.

    Regression test for the v3.2.0 tree-aware installer. The skill ships
    with a references/ subdirectory containing depth files; the installer
    must copy them alongside SKILL.md.

    Skipped automatically until the references/ subdir exists in the
    package source tree (Phase 2 of the v3.2.0 plan, Tasks 6-12). Once
    workflow.md lands, the skip evaporates and this becomes a hard
    regression check.
    """
    source_refs = (
        Path(__file__).resolve().parents[1]
        / "skills" / "od_expert" / "references"
    )
    if not (source_refs / "workflow.md").is_file():
        import pytest
        pytest.skip(
            "pyod/skills/od_expert/references/workflow.md not yet shipped "
            "(v3.2.0 Phase 2 deliverable). Test auto-promotes once it exists."
        )
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir(exist_ok=True)
    result = subprocess.run(
        [sys.executable, "-m", "pyod.cli", "install", "skill",
         "--target", str(tmp_path)],
        capture_output=True, text=True,
        env=_isolated_home_env(fake_home),
    )
    assert result.returncode == 0, f"stderr={result.stderr}"
    skill_dir = tmp_path / "od-expert"
    assert (skill_dir / "SKILL.md").is_file()
    references_dir = skill_dir / "references"
    assert references_dir.is_dir(), (
        f"references/ subdir not copied to {references_dir}"
    )
    # Spot-check at least one expected reference file exists
    assert (references_dir / "workflow.md").is_file(), (
        "workflow.md not copied — installer is not tree-aware"
    )


@pytest.mark.parametrize("entry", [
    ["-m", "pyod.cli", "install", "skill"],
    ["-c", "from pyod.skills import install_cli; "
           "raise SystemExit(install_cli())"],
], ids=["unified", "legacy"])
def test_install_skill_project_writes_both_agent_folders(tmp_path, entry):
    """`--project` installs where Claude Code and Codex each look."""
    home = tmp_path / "fake_home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()

    result = subprocess.run(
        [sys.executable, *entry, "--project"],
        capture_output=True, text=True,
        cwd=str(work),
        env=_isolated_home_env(home),
    )
    assert result.returncode == 0, f"stderr={result.stderr}"

    dests = [work / folder / "skills" / "od-expert"
             for folder in (".claude", ".agents")]
    for dest in dests:
        assert (dest / "SKILL.md").is_file()
        assert (dest / "references" / "workflow.md").is_file()
    printed = [line for line in result.stdout.splitlines()
               if line.startswith("Installed od-expert skill to: ")]
    assert printed == [
        f"Installed od-expert skill to: {dest / 'SKILL.md'}" for dest in dests]
    assert not (work / "skills").exists()
    assert not (home / ".claude").exists()
    assert not (home / ".agents").exists()


@pytest.mark.parametrize("scope", ["user-global", "project"])
@pytest.mark.parametrize("served", [
    ["Claude Code"], ["Codex"], ["Claude Code", "Codex"],
], ids=["claude-only", "codex-only", "both"])
def test_pyod_info_skill_state_per_agent(tmp_path, scope, served):
    """Each agent is served by its own folder only, and the advice follows.

    Both agents are detected in every case.
    """
    home = tmp_path / "fake_home"
    (home / ".codex").mkdir(parents=True)
    (home / ".claude.json").touch()
    work = tmp_path / "work"
    work.mkdir()
    root = home if scope == "user-global" else work
    folders = {"Claude Code": ".claude", "Codex": ".agents"}
    paths = [_fake_skill(root / folders[agent] / "skills") for agent in served]

    out = _run_info(home, work)

    for path in paths:
        assert f"INSTALLED {'(' + scope + ')':<13} at {path}\n" in out
    assert out.count("SKILL.md\n") == len(served)
    assert f"Read by: {', '.join(served)}\n" in out

    advice = {
        "Claude Code": [
            "Claude Code (user-global): run `pyod install skill`\n",
        ],
        "Codex": [
            "Codex (project-local):     run `pyod install skill --project` in the project directory\n",
            "Codex (user-global):       "
            "run `pyod install skill --target ~/.agents/skills`\n",
        ],
    }
    install_all = {
        "Claude Code": "pyod install skill",
        "Codex": "pyod install skill --target ~/.agents/skills",
    }
    for agent in folders:
        missing = agent not in served
        for line in advice[agent]:
            assert (line in out) is missing
        gap = f"{agent} detected but does not read the path(s) above."
        assert (gap in out) is missing
        hint = f"For a user-global {agent} install, run `{install_all[agent]}`."
        assert (hint in out) is (not missing and scope == "project")


def test_pyod_info_ignores_old_project_skills_folder(tmp_path):
    """Neither agent reads <project>/skills, so a copy there does not count."""
    home = tmp_path / "fake_home"
    (home / ".codex").mkdir(parents=True)
    (home / ".claude.json").touch()
    work = tmp_path / "work"
    _fake_skill(work / "skills")

    out = _run_info(home, work)

    assert "od-expert skill:       NOT INSTALLED in" in out
    assert "INSTALLED (project)" not in out


def test_pyod_info_run_from_home_lists_each_file_once(tmp_path):
    """From the home folder, a user-global install is not also a project one."""
    home = tmp_path / "fake_home"
    _fake_skill(home / ".agents" / "skills")

    # The second spelling stands for a home folder behind a symbolic link
    for spelling in (home, home / ".." / "fake_home"):
        out = _run_info(spelling, home)
        assert out.count("SKILL.md\n") == 1
        assert "INSTALLED (user-global)" in out


def test_pyod_info_mcp_line_follows_check_mcp(tmp_path):
    """The MCP line reports what the server's own probe finds.

    A separate find_spec probe said OK with mcp 2.x while the server could
    not start.
    """
    for server_class, spec, expected in (
            ("object", "object", "OK (run: pyod mcp serve)"),
            ("None", "None", "NOT INSTALLED"),
            ("None", "object", "INSTALLED, but it cannot be used")):
        code = (
            "from unittest.mock import patch\n"
            "from pyod.cli import main\n"
            "with patch('pyod.mcp_server._check_mcp', "
            f"return_value={server_class}), "
            "patch('pyod.cli.importlib.util.find_spec', "
            f"return_value={spec}):\n"
            "    raise SystemExit(main(['info']))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True,
            cwd=str(tmp_path),
            env=_isolated_home_env(tmp_path),
        )
        assert result.returncode == 0, f"stderr={result.stderr}"
        assert f"MCP extra:             {expected}" in result.stdout
