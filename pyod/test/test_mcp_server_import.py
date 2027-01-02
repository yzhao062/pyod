# -*- coding: utf-8 -*-
"""Import-safety tests for pyod.mcp_server.

pyod.mcp_server must be importable in a core install that does not
have the optional ``mcp`` extra. The v3.0.0 implementation called
``sys.exit(1)`` at module import time if ``mcp.server.fastmcp`` was
missing, which made ``import pyod.mcp_server`` kill any parent
process that tried to probe MCP availability.
"""
import gzip
import os
import subprocess
import sys
from unittest import mock

import pytest


def test_mcp_server_imports_without_mcp_extra():
    """`import pyod.mcp_server` does not exit the process.

    Runs in a subprocess so we do not need to unload `mcp` from this
    test runner's sys.modules. The subprocess blocks `mcp` from being
    imported by shadowing it with None, then attempts to import
    pyod.mcp_server. Exit code 0 means the module was import-safe.
    """
    script = (
        "import sys\n"
        "sys.modules['mcp'] = None  # block any real mcp import\n"
        "try:\n"
        "    import pyod.mcp_server  # must not sys.exit\n"
        "    print('IMPORTED_OK')\n"
        "except SystemExit as e:\n"
        "    print(f'IMPORT_EXITED_{e.code}')\n"
        "    sys.exit(2)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, (
        f"import pyod.mcp_server raised SystemExit in a core install: "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "IMPORTED_OK" in result.stdout


def test_mcp_server_exposes_main():
    """pyod.mcp_server.main is callable so the unified CLI can delegate."""
    import pyod.mcp_server as m
    assert callable(getattr(m, "main", None)), (
        "pyod.mcp_server.main must be a callable so `pyod mcp serve` "
        "can delegate to it."
    )


def test_mcp_server_main_returns_nonzero_without_mcp_extra():
    """main() must return a non-zero exit code when mcp is missing, not sys.exit at import."""
    script = (
        "import sys\n"
        "sys.modules['mcp'] = None\n"
        "import pyod.mcp_server as m\n"
        "rc = m.main()\n"
        "print(f'RC={rc}')\n"
        "sys.exit(0 if rc != 0 else 3)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert "RC=" in result.stdout


def test_check_mcp_handles_missing_parent_package():
    """_check_mcp() must return None (not raise) when `mcp` is not installed.

    Regression test for the Round 2 finding that
    ``importlib.util.find_spec("mcp.server.fastmcp")`` raises
    ModuleNotFoundError instead of returning None when the parent
    `mcp` package is not installed. The probe must guard against this.
    """
    script = (
        "import sys\n"
        "sys.modules['mcp'] = None\n"
        "import pyod.mcp_server as m\n"
        "result = m._check_mcp()\n"
        "assert result is None, f'expected None, got {result!r}'\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, (
        f"_check_mcp raised or returned non-None when mcp is missing: "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "OK" in result.stdout


def test_main_registers_all_ten_tools_in_order(monkeypatch):
    """Positive-path test: main() registers the 10 canonical tools in order.

    Uses a fake FastMCP class that records every callable passed through
    `mcp.tool()(fn)` and asserts the full registration sequence. Also
    verifies mcp.run() is invoked exactly once.

    The order matters: Tier-A knowledge/planning tools come first
    (profile_data, plan_detection, build_detector, list_detectors,
    explain_detector, compare_detectors, get_benchmarks), then the
    stateless Tier-B detection tools (run_detection, analyze_results,
    explain_findings).
    """
    import pyod.mcp_server as m

    registered: list[str] = []
    run_calls = {"n": 0}

    class _FakeMCP:
        def __init__(self, name):
            self.name = name

        def tool(self):
            def _decorator(fn):
                registered.append(fn.__name__)
                return fn
            return _decorator

        def run(self):
            run_calls["n"] += 1

    monkeypatch.setattr(m, "_check_mcp", lambda: _FakeMCP)

    rc = m.main()
    assert rc == 0
    assert run_calls["n"] == 1
    assert registered == [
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


# ----------------------------------------------------------------------
# JSON contract tests for the stateless Tier-B tools
#
# These tests call the Python tool functions directly (the same
# callables that ``main()`` would register with FastMCP), so they do
# not require the optional ``mcp`` extra. The contract under test is
# the JSON response shape that an MCP client would receive.
# ----------------------------------------------------------------------


def _write_npy(tmp_path, name, arr):
    import numpy as np
    p = tmp_path / name
    np.save(str(p), arr)
    return str(p)


def _make_data(tmp_path, n_samples=120, n_features=5, seed=0):
    import numpy as np
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, n_features)
    return _write_npy(tmp_path, 'X.npy', X)


def _plan_via_mcp(data_path):
    """Drive profile_data + plan_detection through the MCP layer."""
    import pyod.mcp_server as m
    profile = m.profile_data(data_path, data_type='tabular')
    return m.plan_detection(profile, priority='balanced')


def test_run_detection_returns_serializable_result(tmp_path):
    """run_detection JSON omits detector and lists numpy arrays."""
    import json
    import pyod.mcp_server as m
    data_path = _make_data(tmp_path)
    plan = _plan_via_mcp(data_path)
    result = m.run_detection(data_path, plan)
    out = json.loads(result)
    assert 'detector' not in out
    assert 'scores_train' in out
    assert isinstance(out['scores_train'], list)
    assert 'labels_train' in out
    assert isinstance(out['labels_train'], list)
    assert isinstance(out['threshold'], (int, float))
    assert isinstance(out['n_anomalies'], int)
    assert 'plan' in out


def test_run_detection_invalid_plan_returns_error(tmp_path):
    import json
    import pyod.mcp_server as m
    data_path = _make_data(tmp_path)
    out = json.loads(m.run_detection(data_path, "not-json"))
    assert 'error' in out


def test_analyze_results_round_trips_run_detection(tmp_path):
    """analyze_results accepts run_detection JSON and returns analysis."""
    import json
    import pyod.mcp_server as m
    data_path = _make_data(tmp_path)
    plan = _plan_via_mcp(data_path)
    result = m.run_detection(data_path, plan)
    analysis = json.loads(m.analyze_results(result, top_k=3))
    assert 'n_anomalies' in analysis
    assert 'anomaly_ratio' in analysis
    assert 'score_distribution' in analysis
    assert 'top_anomalies' in analysis
    assert len(analysis['top_anomalies']) == 3
    assert 'summary' in analysis


def test_analyze_results_invalid_result_returns_error():
    import json
    import pyod.mcp_server as m
    out = json.loads(m.analyze_results("not-json"))
    assert 'error' in out


def test_explain_findings_round_trips_run_detection(tmp_path):
    """explain_findings accepts run_detection JSON and returns rows."""
    import json
    import pyod.mcp_server as m
    data_path = _make_data(tmp_path)
    plan = _plan_via_mcp(data_path)
    result = m.run_detection(data_path, plan)
    explanations = json.loads(m.explain_findings(result, top_k=3))
    assert isinstance(explanations, list)
    assert len(explanations) == 3
    for entry in explanations:
        assert 'index' in entry
        assert 'score' in entry
        assert 'percentile' in entry
        assert 'label' in entry
        assert 'narrative' in entry


def test_explain_findings_with_explicit_indices(tmp_path):
    import json
    import pyod.mcp_server as m
    data_path = _make_data(tmp_path)
    plan = _plan_via_mcp(data_path)
    result = m.run_detection(data_path, plan)
    explanations = json.loads(
        m.explain_findings(result, indices='0,5,12'))
    indices = [e['index'] for e in explanations]
    assert indices == [0, 5, 12]


def test_explain_findings_invalid_result_returns_error():
    import json
    import pyod.mcp_server as m
    out = json.loads(m.explain_findings("not-json"))
    assert 'error' in out


def test_explain_findings_invalid_indices_returns_error(tmp_path):
    import json
    import pyod.mcp_server as m
    data_path = _make_data(tmp_path)
    plan = _plan_via_mcp(data_path)
    result = m.run_detection(data_path, plan)
    out = json.loads(m.explain_findings(result, indices='a,b,c'))
    assert 'error' in out


def test_analyze_results_malformed_arrays_returns_error():
    """Valid JSON object with non-numeric array contents must not raise."""
    import json
    import pyod.mcp_server as m
    bad = json.dumps({
        'scores_train': ['not-a-number'],
        'labels_train': [0],
        'threshold': 0.5,
        'plan': {'detector_name': 'IForest'},
    })
    out = json.loads(m.analyze_results(bad))
    assert 'error' in out


def test_explain_findings_malformed_arrays_returns_error():
    """Valid JSON object with non-numeric array contents must not raise."""
    import json
    import pyod.mcp_server as m
    bad = json.dumps({
        'scores_train': ['not-a-number'],
        'labels_train': [0],
        'threshold': 0.5,
        'plan': {'detector_name': 'IForest'},
    })
    out = json.loads(m.explain_findings(bad))
    assert 'error' in out


@pytest.mark.parametrize('ext', ['csv', 'npy', 'npz', 'json', 'mat'])
def test_load_data_does_not_open_urls(ext, tmp_path, monkeypatch):
    import pyod.mcp_server as m
    monkeypatch.chdir(tmp_path)
    with mock.patch('urllib.request.urlopen') as urlopen:
        with pytest.raises(OSError):
            m._load_data('http://localhost/data.' + ext)
    urlopen.assert_not_called()


def test_load_data_reads_csv(tmp_path):
    import numpy as np
    import pyod.mcp_server as m
    path = tmp_path / 'data.csv'
    path.write_text('a,b,label\n1,2.5,0\n3,,1\n')
    np.testing.assert_array_equal(
        m._load_data(str(path)), [[1, 2.5, 0], [3, np.nan, 1]])


def test_load_data_finds_compressed_csv(tmp_path):
    import numpy as np
    import pyod.mcp_server as m
    with gzip.open(tmp_path / 'data.csv.gz', 'wt') as f:
        f.write('a,b,label\n1,2,0\n3,4,1\n')
    np.testing.assert_array_equal(
        m._load_data(str(tmp_path / 'data.csv')), [[1, 2, 0], [3, 4, 1]])


@pytest.mark.skipif(os.name == 'nt', reason='needs a symbolic link')
def test_load_data_follows_link_before_parent(tmp_path, monkeypatch):
    import numpy as np
    import pyod.mcp_server as m
    (tmp_path / 'real' / 'child').mkdir(parents=True)
    (tmp_path / 'link').symlink_to(tmp_path / 'real' / 'child')
    (tmp_path / 'real' / 'data.csv').write_text('a,label\n1,0\n2,0\n')
    (tmp_path / 'data.csv').write_text('a,label\n8,0\n9,0\n')
    monkeypatch.chdir(tmp_path)
    np.testing.assert_array_equal(
        m._load_data('link/../data.csv'), [[1, 0], [2, 0]])


# ----------------------------------------------------------------------
# The server class of mcp 1.x and 2.x
# ----------------------------------------------------------------------


def _run_with_fake_mcp(tmp_path, files, code):
    """Run code in a subprocess that sees a fake `mcp` package first."""
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    script = ("import sys\n"
              "sys.path.insert(0, %r)\n"
              "import pyod.mcp_server as m\n" % str(tmp_path)) + code
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True)


def test_check_mcp_returns_the_class_of_each_major_version(tmp_path):
    """FastMCP on mcp 1.x, MCPServer on 2.x.

    In the 2.x layout `mcp.server.fastmcp` can be located but raises on
    import, as mcp 2.4.1 does.
    """
    layouts = {
        'FastMCP': {
            'mcp/__init__.py': '',
            'mcp/server/__init__.py': '',
            'mcp/server/fastmcp.py': 'class FastMCP:\n    pass\n',
        },
        'MCPServer': {
            'mcp/__init__.py': '',
            'mcp/server/__init__.py': 'class MCPServer:\n    pass\n',
            'mcp/server/fastmcp.py':
                'raise ModuleNotFoundError("renamed to MCPServer")\n',
        },
    }
    for expected, files in layouts.items():
        result = _run_with_fake_mcp(
            tmp_path / expected, files, "print(m._check_mcp().__name__)\n")
        assert result.stdout.strip() == expected, result.stderr


def test_main_reports_the_import_error_of_an_installed_mcp(tmp_path):
    """An installed but broken `mcp` is not reported as missing."""
    files = {'mcp/__init__.py': 'raise ImportError("broken dependency")\n'}
    result = _run_with_fake_mcp(tmp_path, files, "sys.exit(m.main())\n")
    assert result.returncode == 1
    assert "cannot use the installed 'mcp' package" in result.stderr
    assert 'ImportError: broken dependency' in result.stderr
    assert "requires the 'mcp' package" not in result.stderr


# ----------------------------------------------------------------------
# CSV input
# ----------------------------------------------------------------------


_HBOS_PLAN = '{"detector_name": "HBOS", "params": {}}'


def _write_csv(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return str(path)


def _write_accounts(tmp_path, name='accounts.csv', header=True):
    """An id, two features around a text column, and a label last.

    Row 7 has a balance far from the others.
    """
    import numpy as np
    rng = np.random.RandomState(0)
    lines = ['id,amount,country,balance,label'] if header else []
    for i in range(60):
        balance = 40.0 if i == 7 else rng.randn()
        lines.append('%d,%.4f,US,%.4f,%d'
                     % (i, rng.randn(), balance, i == 7))
    return _write_csv(tmp_path, name, '\n'.join(lines) + '\n')


@pytest.mark.parametrize('text,expected', [
    ('a,b,c\n1,2,3\n4,5,6\n', [[1, 2, 3], [4, 5, 6]]),
    ('1,2,3\n4,5,6\n', [[1, 2, 3], [4, 5, 6]]),
    ('timestamp,value\n2026-01-01,1.5\n2026-01-02,1.7\n', [[1.5], [1.7]]),
    ('amount,country,n\n1,US,3\n2,FR,4\n', [[1, 3], [2, 4]]),
    ('a,name,b\n1,"Smith, J",2\n3, "Lee, K",4\n', [[1, 2], [3, 4]]),
    ('v\n1\n2\n3\n', [[1], [2], [3]]),
    ('a,b\n25,NA\nNA,2\n', [[25, float('nan')], [float('nan'), 2]]),
    ('1,,3\n4,5,6\n', [[1, float('nan'), 3], [4, 5, 6]]),
    ('\ufeffa,b\r\n\r\n1,2\r\n \r\n3,4\r\n', [[1, 2], [3, 4]]),
    ('\nv\n1\n""\n3\n\n4\n\n',
     [[1], [float('nan')], [3], [float('nan')], [4]]),
    ('2024_01,2024_02\n1,2\n3,4\n', [[1, 2], [3, 4]]),
], ids=['header', 'no header', 'timestamp', 'text in the middle',
        'quoted commas', 'one column', 'header above missing values',
        'missing value in the first line', 'bom and blank lines',
        'missing values in one column', 'names with underscores'])
def test_load_data_keeps_every_numeric_cell(tmp_path, text, expected):
    import numpy as np
    import pyod.mcp_server as m
    path = _write_csv(tmp_path, 'data.csv', text)
    np.testing.assert_array_equal(m._load_data(path), expected)


@pytest.mark.parametrize('text,message', [
    ('a,b\n1,2\n3,4,5\n', 'Line 3 of .* has 3 fields, expected 2'),
    ('a,b\nx,y\n', 'No numeric column'),
    ('a,b\n', 'No data rows'),
    ('id,note\n1,ok\n2,"bad\n3,ok\n', 'unexpected end of data'),
], ids=['ragged row', 'text only', 'header only', 'unclosed quote'])
def test_load_data_rejects_unusable_csv(tmp_path, text, message):
    import pyod.mcp_server as m
    path = _write_csv(tmp_path, 'data.csv', text)
    with pytest.raises(ValueError, match=message):
        m._load_data(path)


@pytest.mark.parametrize('first', [
    'US,7,1',      # a data row with text, or a name next to years
    'NA,7,1',      # a missing value in the first data row
    '0,1,2',       # what pandas writes for unnamed columns
    ',0,1',        # the same after an index column
])
def test_an_unclear_first_line_needs_csv_header(tmp_path, first):
    """Neither reading is guessed: one loses a row, the other adds one."""
    import json
    import pyod.mcp_server as m
    path = _write_csv(tmp_path, 'data.csv', first + '\n' + ''.join(
        '%d,%d,%d\n' % (i, i % 7, i % 5) for i in range(20)))
    for out in (m.profile_data(path), m.run_detection(path, _HBOS_PLAN)):
        details = json.loads(out)['details']
        assert 'csv_header to true or false' in details
        assert first not in details
    for header, n_rows in ((True, 20), (False, 21)):
        profile = json.loads(m.profile_data(path, csv_header=header))
        assert profile['n_samples'] == n_rows
        assert profile['csv']['header_row'] is header


@pytest.mark.parametrize('text', ['', '0,1,2\n'])
def test_csv_without_data_rows_returns_error(tmp_path, text):
    import json
    import pyod.mcp_server as m
    path = _write_csv(tmp_path, 'data.csv', text)
    out = json.loads(m.profile_data(path, csv_header=True))
    assert 'No data rows' in out['details']


def test_profile_data_reports_the_csv_columns(tmp_path):
    """The "csv" key shows what was read and does not change the plan."""
    import json
    import pyod.mcp_server as m
    profile = json.loads(m.profile_data(_write_accounts(tmp_path)))
    assert profile['csv'] == {
        'header_row': True,
        'columns_used': ['id', 'amount', 'balance', 'label'],
        'columns_skipped': ['country'],
        'columns_excluded': [],
    }
    assert profile['n_features'] == 4
    plan = m.plan_detection(json.dumps(profile))
    del profile['csv']
    assert plan == m.plan_detection(json.dumps(profile))


@pytest.mark.parametrize('header,names', [
    ('x,,x,y', ['x (column 0)', '(column 1)', 'x (column 2)', 'y']),
    # An index column and the integer column names that pandas writes
    (',0,1,label', ['(column 0)', '0', '1', 'label']),
])
def test_blank_and_repeated_names_get_positions(tmp_path, header, names):
    import json
    import pyod.mcp_server as m
    path = _write_csv(tmp_path, 'data.csv', header + '\n1,2,3,4\n5,6,7,8\n')
    profile = json.loads(m.profile_data(path, csv_header=True))
    assert profile['csv']['columns_used'] == names


@pytest.mark.parametrize('exclude', ['id,label', '0, 4', 'id,4'])
def test_exclude_columns_by_name_or_position(tmp_path, exclude):
    import json
    import pyod.mcp_server as m
    path = _write_accounts(tmp_path)
    profile = json.loads(m.profile_data(path, exclude_columns=exclude))
    out = json.loads(m.run_detection(path, _HBOS_PLAN,
                                     exclude_columns=exclude))
    for columns in (profile['csv'], out['csv']):
        assert columns['columns_used'] == ['amount', 'balance']
        assert columns['columns_excluded'] == ['id', 'label']
    assert profile['n_features'] == 2


def test_exclude_columns_prefers_a_name_to_a_position(tmp_path):
    import json
    import pyod.mcp_server as m
    path = _write_csv(tmp_path, 'data.csv', '1,0,z\n1,2,3\n4,5,6\n')
    profile = json.loads(m.profile_data(path, exclude_columns='0',
                                        csv_header=True))
    assert profile['csv']['columns_used'] == ['1', 'z']
    assert profile['csv']['columns_excluded'] == ['0']


@pytest.mark.parametrize('entry', ['nope', '5'])
def test_unknown_excluded_column_lists_the_names(tmp_path, entry):
    import json
    import pyod.mcp_server as m
    path = _write_accounts(tmp_path)
    for out in (m.profile_data(path, exclude_columns=entry),
                m.run_detection(path, _HBOS_PLAN, exclude_columns=entry)):
        details = json.loads(out)['details']
        assert 'Unknown column %r' % entry in details
        assert 'id, amount, country, balance, label' in details


def test_exclude_columns_is_an_error_for_other_files(tmp_path):
    import json
    import pyod.mcp_server as m
    path = _make_data(tmp_path)
    for out in (m.profile_data(path, exclude_columns='0'),
                m.run_detection(path, _HBOS_PLAN, exclude_columns='0')):
        assert 'CSV files only' in json.loads(out)['details']


@pytest.mark.parametrize('header', [True, False])
def test_run_detection_takes_the_same_columns_from_test_data(tmp_path,
                                                             header):
    """The label of a test file is ignored, with or without a header."""
    import json
    import pyod.mcp_server as m
    train = _write_accounts(tmp_path, header=header)
    test = _write_accounts(tmp_path, 'test.csv', header=header)
    out = json.loads(m.run_detection(train, _HBOS_PLAN, test_data_path=test,
                                     exclude_columns='0,4',
                                     csv_header=header))
    assert out['csv']['header_row'] is header
    assert out['scores_test'] == pytest.approx(out['scores_train'])


def test_run_detection_matches_test_columns_by_name(tmp_path):
    import json
    import pyod.mcp_server as m
    rows = [(i % 7, i % 11) for i in range(60)]
    train = _write_csv(tmp_path, 'train.csv', 'a,b\n' + ''.join(
        '%d,%d\n' % (a, b) for a, b in rows))
    test = _write_csv(tmp_path, 'test.csv', 'label,b,a\n' + ''.join(
        '1,%d,%d\n' % (b, a) for a, b in rows))
    out = json.loads(m.run_detection(train, _HBOS_PLAN, test_data_path=test))
    assert out['scores_test'] == pytest.approx(out['scores_train'])

    short = _write_csv(tmp_path, 'short.csv', 'a,label\n1,0\n2,1\n')
    out = json.loads(m.run_detection(train, _HBOS_PLAN, test_data_path=short))
    assert out['error'] == 'Failed to load test data'
    assert 'lacks these numeric columns: b' in out['details']


@pytest.mark.parametrize('header,exclude,test_header', [
    ('0,1,label', 'label', '1,0'),
    (',0,1', '(column 0)', ',1,0'),      # pandas with its index column
])
def test_run_detection_matches_columns_named_by_numbers(
        tmp_path, header, exclude, test_header):
    """The first line of a test file is read as in the training file."""
    import json
    import pyod.mcp_server as m

    def write(name, line):
        keys = line.split(',')
        rows = [{'0': i % 7, '1': 200 + i % 11, 'label': 0, '': i}
                for i in range(60)]
        return _write_csv(tmp_path, name, line + '\n' + ''.join(
            ','.join(str(row[key]) for key in keys) + '\n' for row in rows))

    out = json.loads(m.run_detection(
        write('train.csv', header), _HBOS_PLAN,
        test_data_path=write('test.csv', test_header),
        exclude_columns=exclude, csv_header=True))
    assert out['csv']['columns_used'] == ['0', '1']
    assert out['scores_test'] == pytest.approx(out['scores_train'])


def test_an_index_column_does_not_replace_a_missing_feature(tmp_path):
    import json
    import pyod.mcp_server as m
    train = _write_csv(tmp_path, 'train.csv', ',0,1\n' + ''.join(
        '%d,%d,%d\n' % (i, i % 7, i % 11) for i in range(60)))
    test = _write_csv(tmp_path, 'test.csv', ',1\n' + ''.join(
        '%d,%d\n' % (i, i % 11) for i in range(60)))
    out = json.loads(m.run_detection(
        train, _HBOS_PLAN, test_data_path=test,
        exclude_columns='(column 0)', csv_header=True))
    assert 'lacks these numeric columns: 0' in out['details']


def test_reordered_repeated_names_are_rejected(tmp_path):
    import json
    import pyod.mcp_server as m
    train = _write_csv(tmp_path, 'train.csv',
                       'temp,temp,flow,flow\n0,100,200,300\n5,90,210,1\n')
    test = _write_csv(tmp_path, 'test.csv',
                      'flow,flow,temp,temp\n200,300,0,100\n')
    out = json.loads(m.run_detection(train, _HBOS_PLAN, test_data_path=test))
    assert out['error'] == 'Failed to load test data'
    assert 'temp (column 0)' in out['details']


def test_run_detection_rejects_a_narrower_file_without_header(tmp_path):
    """Without names, a missing column would shift the others."""
    import json
    import pyod.mcp_server as m
    rows = [(i, i % 7, 200 + i % 11, i % 2) for i in range(60)]
    train = _write_csv(tmp_path, 'train.csv', ''.join(
        '%d,%d,%d,%d\n' % row for row in rows))
    test = _write_csv(tmp_path, 'test.csv', ''.join(
        '%d,%d,%d\n' % row[1:] for row in rows))
    out = json.loads(m.run_detection(train, _HBOS_PLAN, test_data_path=test,
                                     exclude_columns='0,3'))
    assert out['error'] == 'Failed to load test data'
    assert 'has 3 columns and no header, expected 4' in out['details']


@pytest.mark.parametrize('columns', [
    [], {}, {'header_row': True},
    {'header_row': True, 'columns_used': [[]], 'columns_skipped': [],
     'columns_excluded': []},
])
def test_malformed_csv_entry_returns_error(tmp_path, columns):
    import json
    import pyod.mcp_server as m
    path = _write_accounts(tmp_path)
    result = json.loads(m.run_detection(path, _HBOS_PLAN))
    result['csv'] = columns
    for tool in (m.analyze_results, m.explain_findings):
        out = json.loads(tool(json.dumps(result), data_path=path))
        assert out['error'] == 'Invalid result JSON'


def test_analyze_results_uses_the_columns_of_the_run(tmp_path):
    import json
    import pyod.mcp_server as m
    path = _write_accounts(tmp_path)
    result = m.run_detection(path, _HBOS_PLAN, exclude_columns='id,label')
    analysis = json.loads(m.analyze_results(result, data_path=path))
    assert len(analysis['feature_importance']) == 2

    # Without the "csv" key, every numeric column is taken.
    stripped = json.loads(result)
    del stripped['csv']
    analysis = json.loads(m.analyze_results(json.dumps(stripped),
                                            data_path=path))
    assert len(analysis['feature_importance']) == 4


@pytest.mark.parametrize('header,exclude,names', [
    (True, 'id,label', ['amount', 'balance']),
    (False, '0,4', ['1', '3']),
])
def test_explain_findings_names_the_columns(tmp_path, header, exclude,
                                            names):
    """A skipped column shifts the positions, so the names are passed."""
    import json
    import pyod.mcp_server as m
    path = _write_accounts(tmp_path, header=header)
    result = m.run_detection(path, _HBOS_PLAN, exclude_columns=exclude,
                             csv_header=header)
    explanation, = json.loads(
        m.explain_findings(result, indices='7', data_path=path))
    features = explanation['contributing_features']
    assert sorted(f['name'] for f in features) == names
    assert features[0]['name'] == names[1]
    assert features[0]['value'] == 40.0
