# -*- coding: utf-8 -*-
"""PyOD MCP Server: Agent interface for anomaly detection.

Exposes PyOD's ADEngine as MCP tools that any LLM agent can call.
Tier A: knowledge queries + stateless planning.

Usage:
    python -m pyod.mcp_server

Note: On Windows with antivirus software (e.g., Bitdefender), the MCP
server subprocess may be blocked. If MCP is unavailable, use ADEngine
directly in Python: ``from pyod.utils.ad_engine import ADEngine``.
"""
# Author: Yue Zhao <yzhao062@gmail.com>
# License: BSD 2 clause

from __future__ import annotations

import csv
import importlib.util
import json
import keyword
import os
import sys
from collections import Counter
from typing import Optional

_mcp_import_errors = []


def _check_mcp():
    """Import the server class of the optional `mcp` package.

    Returns ``MCPServer`` (mcp 2.x) or ``FastMCP`` (mcp 1.x), else None.
    Does NOT call sys.exit: callers decide how to handle that case. The
    errors of a failed attempt are kept in ``_mcp_import_errors``.

    The classes are imported rather than located: with mcp 2.4.1,
    ``find_spec("mcp.server.fastmcp")`` returns a spec and the import
    then raises ``ModuleNotFoundError``.
    """
    del _mcp_import_errors[:]
    try:
        from mcp.server import MCPServer
        return MCPServer
    except ImportError as e:
        _mcp_import_errors.append(e)
    try:
        from mcp.server.fastmcp import FastMCP
        return FastMCP
    except ImportError as e:
        _mcp_import_errors.append(e)
    return None


_engine = None


def _get_engine():
    """Lazy ADEngine singleton for the tool functions."""
    global _engine
    if _engine is None:
        from pyod.utils.ad_engine import ADEngine
        _engine = ADEngine()
    return _engine


def _to_json(obj):
    """Serialize result to JSON string."""
    return json.dumps(obj, indent=2, default=str)


def profile_data(
    data_path: str,
    data_type: str = "auto",
    exclude_columns: str = "",
    csv_header: Optional[bool] = None
) -> str:
    """Profile a dataset for anomaly detection.

    Loads data from path, detects data type and characteristics.
    Returns a JSON profile for use with plan_detection(). For a CSV,
    its "csv" key lists the columns used, skipped and excluded.

    Args:
        data_path: Path to data file (CSV, NPY, JSON). Every CSV column
            that holds a number is used, the last one included. A label
            or ID column must be named in exclude_columns, or it is used
            as a feature.
        data_type: Override. One of 'tabular', 'text', 'image', 'audio',
            'time_series', or 'auto'.
        exclude_columns: Comma-separated CSV column names or 0-based
            positions to leave out. A name wins over a position. Pass
            the same value to run_detection(): the plan does not keep it.
        csv_header: Whether the first line of the CSV holds column names.
            Set it when a call asks for it, or when "header_row" in the
            result is wrong, as it is for years (2023,2024) as names.
            Pass it to run_detection() as well.
    """
    try:
        X, columns = _load_table(data_path, exclude_columns, csv_header)
    except (OSError, ValueError) as e:
        return _to_json({"error": "Failed to load data",
                         "details": str(e)})
    dt = None if data_type == "auto" else data_type
    profile = _get_engine().profile_data(X, data_type=dt)
    if columns is not None:
        profile['csv'] = columns
    return _to_json(profile)


def plan_detection(
    data_profile: str,
    priority: str = "balanced",
    constraints: str = ""
) -> str:
    """Plan an anomaly detection pipeline.

    Returns a DetectionPlan with detector, params, reason, and evidence.

    Args:
        data_profile: JSON string from profile_data().
        priority: 'speed', 'accuracy', or 'balanced'.
        constraints: Optional JSON, e.g. '{"exclude_detectors": ["ECOD"]}'.
    """
    try:
        profile = json.loads(data_profile)
    except (json.JSONDecodeError, TypeError) as e:
        return _to_json({"error": "Invalid JSON", "details": str(e)})
    if not isinstance(profile, dict):
        return _to_json({"error": "data_profile must be a JSON object"})
    try:
        cons = json.loads(constraints) if constraints else None
    except (json.JSONDecodeError, TypeError) as e:
        return _to_json({"error": "Invalid JSON", "details": str(e)})
    if cons is not None and not isinstance(cons, dict):
        return _to_json({"error": "constraints must be a JSON object"})
    return _to_json(_get_engine().plan_detection(profile, priority, cons))


def build_detector(plan: str) -> str:
    """Get constructor metadata for a detector from a plan.

    Returns import path, class name, params, and a Python code
    snippet for instantiation. Params are passed through from
    the plan without constructor signature validation.

    Args:
        plan: JSON string from plan_detection().
    """
    try:
        plan_dict = json.loads(plan)
    except (json.JSONDecodeError, TypeError) as e:
        return _to_json({"error": "Invalid JSON", "details": str(e)})
    if not isinstance(plan_dict, dict):
        return _to_json({"error": "plan must be a JSON object"})
    engine = _get_engine()
    name = plan_dict.get('detector_name', '')
    algo = engine.kb.get_algorithm(name)
    if algo is None:
        return _to_json({"error": "Unknown detector", "name": name})

    preset = plan_dict.get('preset')
    params = plan_dict.get('params', {})
    if not isinstance(params, dict):
        return _to_json({"error": "params must be a JSON object"})

    # Validate preset is only used with EmbeddingOD
    if preset and name != 'EmbeddingOD':
        return _to_json({"error": "Preset only valid for EmbeddingOD",
                         "detector": name, "preset": preset})

    # Validate preset against known allowlist
    _VALID_PRESETS = {'for_text', 'for_image'}
    if preset and preset not in _VALID_PRESETS:
        return _to_json({"error": "Unknown preset", "preset": preset})

    # Validate param keys are simple identifiers (no injection)
    for key in params:
        if not key.isidentifier() or keyword.iskeyword(key):
            return _to_json({"error": "Invalid parameter name", "key": key})

    if preset:
        code = "from pyod.models.embedding import EmbeddingOD\n"
        param_str = ', '.join('%s=%r' % (k, v) for k, v in params.items())
        code += "clf = EmbeddingOD.%s(%s)" % (preset, param_str)
    else:
        class_path = algo['class_path']
        module_path, class_name = class_path.rsplit('.', 1)
        code = "from %s import %s\n" % (module_path, class_name)
        if params:
            param_str = ', '.join('%s=%r' % (k, v) for k, v in params.items())
            code += "clf = %s(%s)" % (class_name, param_str)
        else:
            code += "clf = %s()" % class_name

    return _to_json({
        "detector_name": name,
        "class_path": algo['class_path'],
        "params": params,
        "preset": preset,
        "code_snippet": code,
    })


def list_detectors(data_type: str = "", status: str = "shipped") -> str:
    """List available PyOD detectors.

    Args:
        data_type: Filter by data type (tabular, text, image, etc.).
        status: Filter by status (shipped, planned, all).
    """
    return _to_json(_get_engine().list_detectors(
        data_type=data_type or None, status=status))


def explain_detector(name: str) -> str:
    """Explain a PyOD detector: how it works, strengths, weaknesses,
    benchmark performance, and recommended use cases."""
    try:
        return _to_json(_get_engine().explain_detector(name))
    except ValueError as e:
        return _to_json({"error": str(e)})


def compare_detectors(
    names: str = "",
    data_type: str = "tabular",
    top_k: int = 3
) -> str:
    """Compare detectors for a given data type.

    Args:
        names: Comma-separated detector names. If empty, top-k for type.
        data_type: Data type to compare for.
        top_k: Number of top detectors.
    """
    name_list = [n.strip() for n in names.split(',')] if names else None
    return _to_json(_get_engine().compare_detectors(name_list, data_type, top_k))


def get_benchmarks(benchmark: str = "all") -> str:
    """Get benchmark results (ADBench, NLP-ADBench, TSB-AD)."""
    return _to_json(_get_engine().get_benchmarks(benchmark))


_CSV_LISTS = ('columns_used', 'columns_skipped', 'columns_excluded')


def _deserialize_result(result_json: str):
    """Parse a `run_detection` JSON result back into a dict.

    Converts the list-form ``scores_train`` / ``labels_train`` /
    ``scores_test`` / ``labels_test`` fields back to numpy arrays so
    the engine's downstream methods can operate on them. Returns
    ``None`` when the input is not a JSON object or when any array
    field contains values that cannot be coerced to the expected
    numeric dtype (e.g., a hand-edited or stale payload from an
    agent).
    """
    import numpy as np
    try:
        result = json.loads(result_json)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(result, dict):
        return None
    columns = result.get('csv')
    if columns is not None and not (
            isinstance(columns, dict)
            and isinstance(columns.get('header_row'), bool)
            and all(isinstance(columns.get(key), list)
                    and all(isinstance(name, str) for name in columns[key])
                    for key in _CSV_LISTS)):
        return None
    try:
        if ('scores_train' in result
                and result['scores_train'] is not None):
            result['scores_train'] = np.asarray(
                result['scores_train'], dtype=float)
        if ('labels_train' in result
                and result['labels_train'] is not None):
            result['labels_train'] = np.asarray(
                result['labels_train'], dtype=int)
        if ('scores_test' in result
                and result['scores_test'] is not None):
            result['scores_test'] = np.asarray(
                result['scores_test'], dtype=float)
        if ('labels_test' in result
                and result['labels_test'] is not None):
            result['labels_test'] = np.asarray(
                result['labels_test'], dtype=int)
    except (ValueError, TypeError):
        return None
    return result


def run_detection(
    data_path: str,
    plan: str,
    test_data_path: str = "",
    exclude_columns: str = "",
    csv_header: Optional[bool] = None
) -> str:
    """Run anomaly detection with a given plan.

    Wraps ``ADEngine.run_detection``. The returned JSON omits the
    fitted ``detector`` instance (not JSON-serializable) and converts
    numpy arrays to lists so the result can round-trip through the
    MCP transport. Pass the returned JSON back into
    ``analyze_results`` and ``explain_findings``.

    Args:
        data_path: Path to training data file (CSV, NPY, NPZ, JSON, MAT).
            CSV columns are chosen as by profile_data: every column with
            a number, the last one included. A label or ID column must be
            named in exclude_columns, or it is used as a feature.
        plan: JSON string from plan_detection().
        test_data_path: Optional path to held-out test data. From a CSV,
            the columns of a CSV training file are taken, by name, and
            its other columns, such as a label, are ignored. It needs a
            header when the training file has one. Without headers, both
            files need the same columns in the same order.
        exclude_columns: Comma-separated CSV column names or 0-based
            positions to leave out. A name wins over a position. Repeat
            what was passed to profile_data().
        csv_header: Whether the first line of the CSV holds column names.
            Repeat what was passed to profile_data().
    """
    try:
        plan_dict = json.loads(plan)
    except (json.JSONDecodeError, TypeError) as e:
        return _to_json({"error": "Invalid plan JSON", "details": str(e)})
    if not isinstance(plan_dict, dict):
        return _to_json({"error": "plan must be a JSON object"})
    try:
        X_train, columns = _load_table(data_path, exclude_columns,
                                       csv_header)
    except (OSError, ValueError) as e:
        return _to_json({"error": "Failed to load training data",
                         "details": str(e)})
    X_test = None
    if test_data_path:
        try:
            X_test = _load_table(test_data_path, csv_header=csv_header,
                                 like=columns)[0]
        except (OSError, ValueError) as e:
            return _to_json({"error": "Failed to load test data",
                             "details": str(e)})
    try:
        result = _get_engine().run_detection(
            X_train, plan_dict, X_test=X_test)
    except Exception as e:
        return _to_json({"error": "Detection failed",
                         "type": type(e).__name__,
                         "details": str(e)})
    out = {k: v for k, v in result.items() if k != 'detector'}
    for key in ('scores_train', 'labels_train',
                'scores_test', 'labels_test'):
        val = out.get(key)
        if val is not None and hasattr(val, 'tolist'):
            out[key] = val.tolist()
    if columns is not None:
        out['csv'] = columns
    return _to_json(out)


def analyze_results(
    result: str,
    data_path: str = "",
    top_k: int = 10
) -> str:
    """Analyze a detection result.

    Wraps ``ADEngine.analyze_results``. Pass the JSON returned by
    ``run_detection`` as ``result``; optionally include the original
    training data path to enable feature-importance analysis.

    Args:
        result: JSON string from run_detection().
        data_path: Optional path to training data for feature importance.
            From a CSV, the columns that the run used are taken.
        top_k: Number of top anomalies to return.
    """
    parsed = _deserialize_result(result)
    if parsed is None:
        return _to_json({"error": "Invalid result JSON"})
    X = None
    if data_path:
        try:
            X = _load_table(data_path, like=parsed.get('csv'))[0]
        except (OSError, ValueError) as e:
            return _to_json({"error": "Failed to load data",
                             "details": str(e)})
    try:
        analysis = _get_engine().analyze_results(
            parsed, X=X, top_k=top_k)
    except Exception as e:
        return _to_json({"error": "Analysis failed",
                         "type": type(e).__name__,
                         "details": str(e)})
    return _to_json(analysis)


def explain_findings(
    result: str,
    indices: str = "",
    top_k: int = 5,
    data_path: str = ""
) -> str:
    """Explain why specific samples were flagged as anomalies.

    Wraps ``ADEngine.explain_findings``. Pass the JSON returned by
    ``run_detection`` as ``result``. Provide ``indices`` to explain
    specific rows, or leave it empty to explain the top-k anomalies.

    Args:
        result: JSON string from run_detection().
        indices: Comma-separated 0-based row indices, e.g. "0,5,12".
            Empty means top-k.
        top_k: Number of top anomalies to explain when indices is empty.
        data_path: Optional path to data for feature-level explanations.
            From a CSV, the columns that the run used are taken and the
            features carry their column names.
    """
    parsed = _deserialize_result(result)
    if parsed is None:
        return _to_json({"error": "Invalid result JSON"})
    idx_list = None
    if indices:
        try:
            idx_list = [int(s.strip()) for s in indices.split(',')
                        if s.strip()]
        except ValueError as e:
            return _to_json({"error": "Invalid indices",
                             "details": str(e)})
    X = feature_names = None
    if data_path:
        try:
            X, columns = _load_table(data_path, like=parsed.get('csv'))
        except (OSError, ValueError) as e:
            return _to_json({"error": "Failed to load data",
                             "details": str(e)})
        if columns is not None:
            feature_names = columns['columns_used']
    try:
        explanations = _get_engine().explain_findings(
            parsed, indices=idx_list, top_k=top_k, X=X,
            feature_names=feature_names)
    except Exception as e:
        return _to_json({"error": "Explanation failed",
                         "type": type(e).__name__,
                         "details": str(e)})
    return _to_json(explanations)


def _load_data(path):
    """Load data from file path."""
    import numpy as np

    ext = os.path.splitext(path)[1].lower()
    if ext == '.npy':
        return np.load(path, allow_pickle=False)
    elif ext == '.npz':
        data = np.load(path, allow_pickle=False)
        return data[data.files[0]]
    elif ext == '.csv':
        return _read_csv(path)[0]
    elif ext == '.json':
        with open(path, 'r') as f:
            return json.load(f)
    elif ext == '.mat':
        from scipy.io import loadmat
        data = loadmat(path)
        if 'X' in data:
            return data['X']
        for key in data:
            if not key.startswith('_'):
                return data[key]
    else:
        raise ValueError("Unsupported file format: %s" % ext)


def _load_table(path, exclude_columns="", csv_header=None, like=None):
    """Load data, with the ``"csv"`` entry of the tool results.

    The entry is None for other file types, where excluding columns is
    an error.
    """
    if os.path.splitext(path)[1].lower() == '.csv':
        return _read_csv(path, exclude_columns, csv_header, like)
    if exclude_columns:
        raise ValueError("exclude_columns works with CSV files only")
    return _load_data(path), None


def _number(field):
    """The field as a float, or None when it is not a number."""
    if '_' in field:  # float() takes 2024_01 for 202401
        return None
    try:
        return float(field)
    except ValueError:
        return None


def _has_header(first):
    """Whether a first line holds column names, or None when unclear.

    Names have no number among them, data has nothing else. A mix can be
    either, and so can 0,1,2,..., which pandas writes for unnamed columns.
    """
    filled = [field for field in first if field]
    numbers = [field for field in filled if _number(field) is not None]
    if filled and not numbers:
        return True
    positions = [str(j) for j in range(len(filled))]
    if filled and (len(numbers) < len(filled) or filled == positions):
        return None
    return False


def _read_csv(path, exclude_columns="", csv_header=None, like=None):
    """Read the numeric columns of a CSV file.

    Every column with at least one number is used, and its other cells
    are NaN. A blank name becomes "(column 0)" and a repeated one
    "x (column 0)", with the 0-based position, so that neither can pass
    for the name of another column in another file.

    Parameters
    ----------
    path : str
        Path to the file. A URL is not opened.
    exclude_columns : str
        Comma-separated column names or 0-based positions to leave out.
    csv_header : bool or None
        Whether the first line holds the column names. None infers it and
        raises ValueError when it is unclear.
    like : dict or None
        The ``"csv"`` entry of an earlier read. The first line is read in
        the same way, and the same columns are taken, by name.

    Returns
    -------
    X : ndarray of shape (n_rows, n_used_columns)
    columns : dict
        The ``"csv"`` entry of the tool results.
    """
    import numpy as np

    # Open as numpy.genfromtxt does: './http://...' is a file name and not
    # a URL, and data.csv.gz is found for data.csv.
    with np.lib.npyio.DataSource().open(
            os.path.join('.', path), 'rt', encoding='utf-8-sig',
            newline='') as f:
        # strict: an unclosed quote is an error and does not swallow lines
        reader = csv.reader(f, skipinitialspace=True, strict=True)
        try:
            lines = [(reader.line_num, row) for row in reader]
        except csv.Error as e:
            raise ValueError("Line %d of %s: %s" % (reader.line_num, path, e))
    while lines and not lines[-1][1]:
        lines.pop()
    while lines and not lines[0][1]:
        del lines[0]
    n_columns = next((len(row) for _, row in lines if row), 0)
    rows = []
    for number, row in lines:
        if row in ([], ['']):
            # A missing value in a file with one column, else a blank line
            if n_columns == 1:
                rows.append([''])
            continue
        if len(row) != n_columns:
            raise ValueError("Line %d of %s has %d fields, expected %d"
                             % (number, path, len(row), n_columns))
        rows.append(row)

    first = [field.strip() for field in rows[0]] if rows else []
    header_row = csv_header if like is None else like['header_row']
    if header_row is None:
        header_row = _has_header(first)
        if header_row is None:
            raise ValueError(
                "The first line of %s can be a header or data. Set "
                "csv_header to true or false." % path)
    if len(rows) <= header_row:
        raise ValueError("No data rows in %s" % path)
    names = [str(j) for j in range(n_columns)]
    if header_row:
        del rows[0]
        counts = Counter(first)
        names = [name if name and counts[name] == 1
                 else ("%s (column %d)" % (name, j)).lstrip()
                 for j, name in enumerate(first)]
    values = np.array([[_number(field) for field in row] for row in rows],
                      dtype=float)
    numeric = [j for j in range(n_columns)
               if not np.isnan(values[:, j]).all()]

    excluded = set()
    if like is None:
        for entry in exclude_columns.split(','):
            entry = entry.strip()
            if not entry:
                continue
            if entry in names:
                excluded.add(names.index(entry))
            elif entry.isdecimal() and int(entry) < n_columns:
                excluded.add(int(entry))
            else:
                raise ValueError(
                    "Unknown column %r in exclude_columns. Available "
                    "columns: %s" % (entry, ", ".join(names)))
        used = [j for j in numeric if j not in excluded]
        if not used:
            raise ValueError("No numeric column to use in %s" % path)
    else:
        earlier = {name for key in _CSV_LISTS for name in like[key]}
        if not header_row and len(earlier) != n_columns:
            raise ValueError(
                "%s has %d columns and no header, expected %d. Keep the "
                "excluded columns or add a header to both files."
                % (path, n_columns, len(earlier)))
        available = {names[j]: j for j in numeric}
        missing = [name for name in like['columns_used']
                   if name not in available]
        if missing:
            raise ValueError("%s lacks these numeric columns: %s"
                             % (path, ", ".join(missing)))
        used = [available[name] for name in like['columns_used']]

    columns = {
        "header_row": header_row,
        "columns_used": [names[j] for j in used],
        "columns_skipped": [names[j] for j in range(n_columns)
                            if j not in numeric],
        "columns_excluded": [names[j] for j in sorted(excluded)],
    }
    return values[:, used], columns


_TOOL_FUNCTIONS = (
    profile_data,
    plan_detection,
    build_detector,
    list_detectors,
    explain_detector,
    compare_detectors,
    get_benchmarks,
    run_detection,
    analyze_results,
    explain_findings,
)


def main() -> int:
    """Entry point for `python -m pyod.mcp_server` and `pyod mcp serve`.

    Creates the server instance, registers every tool function, and
    blocks on mcp.run(). If the `mcp` extra is not installed or cannot
    be imported, print the reason to stderr and return exit code 1.
    """
    server_class = _check_mcp()
    if server_class is None:
        if importlib.util.find_spec("mcp") is None:
            message = ("PyOD MCP server requires the 'mcp' package. "
                       "Install with: pip install pyod[mcp]")
        else:
            message = ("PyOD MCP server cannot use the installed 'mcp' "
                       "package. Try: pip install -U mcp")
            for error in _mcp_import_errors:
                message += "\n  %s: %s" % (type(error).__name__, error)
        print(message, file=sys.stderr)
        return 1

    mcp = server_class("pyod")
    for fn in _TOOL_FUNCTIONS:
        mcp.tool()(fn)

    mcp.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
