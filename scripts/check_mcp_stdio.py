#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check the PyOD MCP server over stdio with the ``mcp`` client library.

Starts ``pyod mcp serve`` with the current interpreter,
initializes a session, lists the tools, and runs profile_data,
plan_detection and run_detection on a small CSV that has a header, a
text column and a numeric last column. Works with mcp 1.x and 2.x.
Exits with a non-zero code on any failure.

Usage:
    python scripts/check_mcp_stdio.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

TOOLS = [
    "profile_data",
    "plan_detection",
    "build_detector",
    "list_detectors",
    "explain_detector",
    "compare_detectors",
    "get_benchmarks",
    "run_detection",
    "analyze_results",
    "explain_findings",
]


async def _call(session, name, arguments):
    """Call a tool and parse the JSON text that it returns."""
    result = await session.call_tool(name, arguments)
    text = result.content[0].text
    try:
        return json.loads(text)
    except ValueError:
        raise AssertionError("%s returned: %s" % (name, text))


async def _check(workdir):
    path = os.path.join(workdir, "data.csv")
    with open(path, "w") as f:
        f.write("amount,country,balance\n")
        for i in range(100):
            f.write("%d,US,%d\n" % (i % 7, i % 11))

    # The client passes only a few environment variables by default. The
    # working directory keeps a local pyod/ folder from being imported.
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "pyod.cli", "mcp", "serve"],
        env=dict(os.environ), cwd=workdir)
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            names = [tool.name for tool in (await session.list_tools()).tools]
            assert sorted(names) == sorted(TOOLS), names

            profile = await _call(session, "profile_data",
                                  {"data_path": path})
            assert profile["csv"]["columns_used"] == [
                "amount", "balance"], profile
            assert profile["csv"]["columns_skipped"] == ["country"], profile
            assert profile["n_features"] == 2, profile

            plan = await _call(session, "plan_detection",
                               {"data_profile": json.dumps(profile)})
            result = await _call(session, "run_detection",
                                 {"data_path": path,
                                  "plan": json.dumps(plan),
                                  "csv_header": True})
            assert "error" not in result, result
            assert result["csv"]["columns_used"] == [
                "amount", "balance"], result["csv"]
            assert len(result["scores_train"]) == 100

            print("OK: %d tools, %s on columns %s, %d anomalies"
                  % (len(names), plan["detector_name"],
                     result["csv"]["columns_used"], result["n_anomalies"]))


def main():
    with tempfile.TemporaryDirectory() as workdir:
        asyncio.run(_check(workdir))


if __name__ == "__main__":
    main()
