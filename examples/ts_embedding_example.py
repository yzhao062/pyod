"""Benchmark frozen Chronos embeddings against raw-window Isolation Forest.

Run with a Chronos T5 model ID or local directory. The synthetic benchmark is
reproducible and split chronologically. It is a smoke benchmark, not a claim
of superiority on real-world time-series anomaly detection.
"""
import argparse
import csv
from datetime import datetime, timedelta
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from pyod.models.ts_embedding import TimeSeriesEmbeddingOD
from pyod.utils.encoders.chronos import ChronosEncoder


def raw_windows(windows):
    return windows.reshape(len(windows), -1)


def make_series(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(768)
    X = np.sin(2 * np.pi * t / 40) + rng.normal(0, 0.05, len(t))
    train, test = X[:384].copy(), X[384:].copy()
    labels = np.zeros(len(test), dtype=int)
    for start, end in ((80, 120), (230, 270)):
        test[start:end] = np.sin(2 * np.pi * np.arange(end - start) / 7)
        labels[start:end] = 1
    return train, test, labels


def regularize(timestamps, values):
    """Forward-fill hourly gaps within one split; mark original observations."""
    lookup = dict(zip(timestamps, values))
    output, observed, times = [], [], []
    current = values[0]
    tick = timestamps[0]
    while tick <= timestamps[-1]:
        present = tick in lookup
        if present:
            current = lookup[tick]
        output.append(current)
        observed.append(present)
        times.append(tick)
        tick += timedelta(hours=1)
    if sum(observed) != len(values):
        raise ValueError('NAB timestamps must align to the hourly grid')
    return np.asarray(output), np.asarray(observed), times


def read_nab(csv_path, labels_path):
    with csv_path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    X = np.array([float(row['value']) for row in rows])
    timestamps = [datetime.fromisoformat(row['timestamp']) for row in rows]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError('CSV timestamps must be strictly increasing')
    windows = json.loads(labels_path.read_text())[
        'realKnownCause/ambient_temperature_system_failure.csv']
    intervals = [(datetime.fromisoformat(a), datetime.fromisoformat(b))
                 for a, b in windows]
    split = len(X) // 4
    train, _, train_times = regularize(timestamps[:split], X[:split])
    test, observed, test_times = regularize(timestamps[split:], X[split:])
    if any(a <= t <= b for t in train_times for a, b in intervals):
        raise ValueError('The fixed training prefix contains labeled anomalies')
    labels = np.array([any(a <= t <= b for a, b in intervals)
                       for t in test_times], dtype=int)
    return train, test, labels, observed


def benchmark(model_name, data=None):
    encoder = ChronosEncoder(model_name)
    results = []
    # Loading is measured separately so inference latency excludes weight loading.
    started = time.perf_counter()
    encoder.encode(np.ones((1, 1, 32)), batch_size=1)
    load_seconds = time.perf_counter() - started
    for seed in (42, 43, 44):
        if data is None:
            train, test, labels = make_series(seed)
            observed = np.ones(len(test), dtype=bool)
        else:
            train, test, labels, observed = data
        for name, backend in (('raw_windows', raw_windows), ('chronos', encoder)):
            model = TimeSeriesEmbeddingOD(
                encoder=backend, detector='IForest', window_size=32,
                batch_size=32, random_state=seed)
            started = time.perf_counter()
            model.fit(train)
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter()
            scores = model.decision_function(test)
            score_seconds = time.perf_counter() - started
            results.append(dict(
                method=name, seed=seed, roc_auc=roc_auc_score(labels[observed], scores[observed]),
                average_precision=average_precision_score(labels[observed], scores[observed]),
                fit_seconds=fit_seconds, score_seconds=score_seconds,
                embedding_features=model.embedding_detector_.detector_.n_features_in_))
    return dict(model=model_name, load_seconds=load_seconds,
                protocol='Chronological split; offline overlap-mean scores; no point adjustment; NAB gaps forward-filled within each split and only observed test timestamps evaluated',
                dataset='synthetic_frequency_change' if data is None else 'NAB ambient_temperature_system_failure',
                train_timestamps=len(train), test_timestamps=len(test), evaluated_timestamps=int(observed.sum()), window_size=32,
                results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='amazon/chronos-t5-tiny')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--nab-csv', type=Path)
    parser.add_argument('--nab-labels', type=Path)
    args = parser.parse_args()
    if bool(args.nab_csv) != bool(args.nab_labels):
        parser.error('--nab-csv and --nab-labels must be provided together')
    data = read_nab(args.nab_csv, args.nab_labels) if args.nab_csv else None
    result = benchmark(args.model, data=data)
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + '\n', encoding='utf-8')
