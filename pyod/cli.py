# -*- coding: utf-8 -*-
"""Unified command-line interface for PyOD.

Single entry point for the three agentic activation paths:

- ``pyod install skill``: copy the od-expert Claude Code skill into
  ``~/.claude/skills/od-expert/``, or with ``--project`` into
  ``./.claude/skills/od-expert/`` and ``./.agents/skills/od-expert/``.
- ``pyod info``: print version, detector counts, and install state for
  each activation path. Self-diagnostic.
- ``pyod mcp serve``: launch the MCP server (alias for
  ``python -m pyod.mcp_server``).
- ``pyod --help``: show all subcommands.

The legacy ``pyod-install-skill`` console script is kept as a
backward-compat alias. It shares the same ``_run_install`` helper as
``pyod install skill`` so their output is identical.
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from collections import Counter
from pathlib import Path


def _cmd_install_skill(args: argparse.Namespace) -> int:
    """Dispatch for `pyod install skill`. Delegates to the shared helper."""
    from pyod.skills import _run_install
    return _run_install(
        target=args.target,
        project=args.project,
        skill=args.skill,
        list_skills=args.list_skills,
    )


def _cmd_info(args: argparse.Namespace) -> int:
    """Dispatch for `pyod info`. Self-diagnostic; returns 0 in core installs."""
    import pyod

    # Real detector counts: iterate the KB instead of hardcoding buckets.
    # The KB stores a `data_types` list per algorithm (note the plural);
    # an algorithm may appear in multiple modalities.
    try:
        from pyod.utils.ad_engine import ADEngine
        engine = ADEngine()
        counts: Counter = Counter()
        # Count only buildable detectors: a `planned` entry (e.g., LLMAD) has
        # no backing module, so it must not inflate the reported total.
        buildable = {
            name: algo for name, algo in engine.kb.algorithms.items()
            if algo.get("status") != "planned"
        }
        for algo in buildable.values():
            for dt in algo.get("data_types", []):
                counts[dt] += 1
        total = len(buildable)
        ad_ok = True
    except Exception:
        counts = Counter()
        total = 0
        ad_ok = False

    # Classic API reachable?
    try:
        from pyod.models.iforest import IForest  # noqa: F401
        classic_ok = True
    except Exception:
        classic_ok = False

    # MCP extra availability. _check_mcp() returns the server class, or None
    # when mcp is missing or cannot be used.
    from pyod.mcp_server import _check_mcp
    mcp_available = _check_mcp() is not None

    # od-expert skill install state. One row per agent: the folder it reads
    # skills from (under both the home and the project directory), the command
    # that installs for all projects, and the advice when it has no install.
    agent_skills = {
        "Claude Code": (".claude", "pyod install skill", [
            "Claude Code (user-global): run `pyod install skill`",
        ]),
        "Codex": (".agents", "pyod install skill --target ~/.agents/skills", [
            "Codex (project-local):     run `pyod install skill --project` in the project directory",
            "Codex (user-global):       run `pyod install skill --target ~/.agents/skills`",
        ]),
    }
    roots = [("user-global", Path.home())]
    if Path.cwd().resolve() != Path.home().resolve():
        roots.append(("project", Path.cwd()))
    installed = {}  # SKILL.md path -> (agent, scope)
    for scope, root in roots:
        for agent, (folder, _, _) in agent_skills.items():
            path = root / folder / "skills" / "od-expert" / "SKILL.md"
            if path.is_file():
                installed[path] = (agent, scope)
    agents_detected: list[str] = []
    if shutil.which("claude") is not None or (Path.home() / ".claude.json").exists():
        agents_detected.append("Claude Code")
    if (Path.home() / ".codex").is_dir():
        agents_detected.append("Codex")

    # --- Output ---
    print(f"PyOD version:          {pyod.__version__}")

    if ad_ok:
        # Render in a stable order; unknown modalities fall through at the end.
        preferred = ["tabular", "time_series", "graph", "text", "image",
                     "multimodal"]
        parts = []
        for key in preferred:
            if counts.get(key):
                label = key.replace("_", "-")
                parts.append(f"{counts[key]} {label}")
        for key, val in counts.items():
            if key not in preferred and val:
                parts.append(f"{val} {key}")
        breakdown = ", ".join(parts) if parts else "none"
        print(f"Detectors (ADEngine):  {total} total ({breakdown})")
    else:
        print("Detectors (ADEngine):  ERROR (ADEngine did not load)")

    print(f"Classic API:           {'OK' if classic_ok else 'ERROR'}")
    print(f"ADEngine (Layer 2):    {'OK' if ad_ok else 'ERROR'}")
    if mcp_available:
        print("MCP extra:             OK (run: pyod mcp serve)")
    elif importlib.util.find_spec("mcp") is not None:
        print("MCP extra:             INSTALLED, but it cannot be used "
              "(run `pyod mcp serve` to see why)")
    else:
        print("MCP extra:             NOT INSTALLED "
              "(install: pip install pyod[mcp])")

    lines = [
        f"INSTALLED {'(' + scope + ')':<13} at {path}"
        for path, (_, scope) in installed.items()
    ]
    if installed:
        served = {agent for agent, _ in installed.values()}
        readers = [agent for agent in agent_skills if agent in served]
        lines.append(f"Read by: {', '.join(readers)}")
    elif agents_detected:
        lines.append("NOT INSTALLED in the home folder or the current directory")
        lines.append(f"Detected agents: {', '.join(agents_detected)}")
    else:
        lines.append("NOT INSTALLED (no agent stacks detected)")
    for agent in agents_detected:
        _, install_all, advice = agent_skills[agent]
        scopes = {scope for name, scope in installed.values() if name == agent}
        if not scopes:
            if installed:
                lines.append(f"{agent} detected but does not read the path(s) above.")
            lines.extend(advice)
        elif scopes == {"project"}:
            lines.append(f"For a user-global {agent} install, run `{install_all}`.")
    print("od-expert skill:       " + ("\n" + " " * 23).join(lines))

    return 0


def _cmd_mcp_serve(args: argparse.Namespace) -> int:
    """Dispatch for `pyod mcp serve`. Delegates to `pyod.mcp_server.main`."""
    from pyod import mcp_server
    return mcp_server.main()


def main(argv: list[str] | None = None) -> int:
    """Unified `pyod` CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="pyod",
        description=(
            "PyOD 3 command-line interface. Use `pyod <subcommand> --help` "
            "for details on each subcommand."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # pyod install ...
    install_p = sub.add_parser(
        "install", help="Install an activation-path component.",
    )
    # Use a non-overloaded dest name: `skill_p` below also has a
    # `--target` option, and argparse would otherwise write both to
    # `args.target`. The inner `--target` wins in practice, but the
    # collision is a readability trap.
    install_sub = install_p.add_subparsers(dest="install_component", required=True)

    # pyod install skill
    skill_p = install_sub.add_parser(
        "skill",
        help="Copy the od-expert skill into an agent's skill directory.",
    )
    skill_p.add_argument(
        "--target", type=Path, default=None,
        help="Custom target directory. Overrides --project.",
    )
    skill_p.add_argument(
        "--project", action="store_true",
        help=(
            "Install into ./.claude/skills/ (Claude Code) and "
            "./.agents/skills/ (Codex) in the current working directory."
        ),
    )
    skill_p.add_argument(
        "--skill", default="od-expert",
        help=(
            "Name of the packaged skill to install (default: od-expert). "
            "Both 'od-expert' and 'od_expert' are accepted."
        ),
    )
    skill_p.add_argument(
        "--list", action="store_true", dest="list_skills",
        help="List available packaged skills and exit.",
    )
    skill_p.set_defaults(func=_cmd_install_skill)

    # pyod info
    info_p = sub.add_parser(
        "info",
        help="Print version, detector counts, and install state.",
    )
    info_p.set_defaults(func=_cmd_info)

    # pyod mcp ...
    mcp_p = sub.add_parser("mcp", help="MCP server commands.")
    mcp_sub = mcp_p.add_subparsers(dest="mcp_command", required=True)
    serve_p = mcp_sub.add_parser("serve", help="Run the PyOD MCP server.")
    serve_p.set_defaults(func=_cmd_mcp_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
