"""Tests for offline time-series embedding anomaly detection."""
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from pyod.models.ts_embedding import TimeSeriesEmbeddingOD
from pyod.utils.encoders import BaseEncoder


def window_features(windows):
    return np.concatenate([windows.mean(axis=-1), windows.std(axis=-1)], axis=1)


class RecordingEncoder(BaseEncoder):
    def __init__(self):
        self.seen = []

    def encode(self, X, batch_size=32, show_progress=True):
        self.seen.append(np.array(X))
        return window_features(X)


@pytest.fixture
def series():
    return np.random.default_rng(42).normal(size=(80, 2))


def test_windows_and_timestamp_alignment(series):
    encoder = RecordingEncoder()
    model = TimeSeriesEmbeddingOD(encoder=encoder, window_size=8,
                                  detector='IForest', random_state=42)
    model.fit(series)
    windows = encoder.seen[0]
    assert windows.shape == (73, 2, 8)
    assert_array_equal(windows[0], series[:8].T)
    assert_array_equal(windows[-1], series[-8:].T)
    expected = [[] for _ in range(len(series))]
    for start, score in enumerate(model.embedding_detector_.decision_scores_):
        for index in range(start, start + 8):
            expected[index].append(score)
    assert_allclose(model.decision_scores_, [np.mean(x) for x in expected])
    assert_allclose(model.decision_function(series), model.decision_scores_)
    assert np.isfinite(model.threshold_)
    assert_array_equal(model.labels_, model.decision_scores_ > model.threshold_)


def test_prediction_clone_and_serialization(series):
    model = TimeSeriesEmbeddingOD(encoder=window_features, window_size=8,
                                  detector='IForest', random_state=42)
    cloned = clone(model).fit(series)
    assert not hasattr(model, 'decision_scores_')
    scores = cloned.decision_function(series[:20])
    assert scores.shape == (20,)
    labels, confidence = cloned.predict(series[:20], return_confidence=True)
    assert labels.shape == confidence.shape == (20,)
    assert np.isfinite(confidence).all()
    for method in ('linear', 'unify'):
        proba = cloned.predict_proba(series[:20], method=method)
        assert proba.shape == (20, 2)
        assert np.isfinite(proba).all()
        assert_allclose(proba.sum(axis=1), 1)
    restored = pickle.loads(pickle.dumps(cloned))
    assert_allclose(restored.decision_function(series[:20]), scores)


def test_test_windows_never_include_training_data(series):
    encoder = RecordingEncoder()
    model = TimeSeriesEmbeddingOD(encoder=encoder, window_size=8,
                                  detector='IForest', random_state=42).fit(series)
    scaler_mean = model.embedding_detector_.scaler_.mean_.copy()
    test = series[:20] + 100
    model.decision_function(test)
    assert_array_equal(encoder.seen[0][0], series[:8].T)
    assert_array_equal(encoder.seen[-1][0], test[:8].T)
    assert encoder.seen[-1].min() > 90
    assert_array_equal(model.embedding_detector_.scaler_.mean_, scaler_mean)


def test_univariate_and_exact_window_length():
    X = np.sin(np.arange(40))
    model = TimeSeriesEmbeddingOD(encoder=window_features, window_size=8,
                                  detector='IForest', random_state=42).fit(X)
    assert model.decision_function(X[:8]).shape == (8,)
    assert len(model.predict(X)) == len(X)
    windows = model._windows(X.reshape(-1, 1))
    assert np.shares_memory(windows, X)


@pytest.mark.parametrize('window_size', [0, -1, 2.5, True])
def test_invalid_window_size(series, window_size):
    with pytest.raises((ValueError, TypeError), match='window_size'):
        TimeSeriesEmbeddingOD(encoder=window_features,
                              window_size=window_size).fit(series)


@pytest.mark.parametrize('batch_size', [0, -1, 1.5, True])
def test_invalid_batch_size(series, batch_size):
    with pytest.raises((ValueError, TypeError), match='batch_size'):
        TimeSeriesEmbeddingOD(encoder=window_features,
                              batch_size=batch_size).fit(series)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_reject_nonfinite(series, value):
    series[10, 0] = value
    with pytest.raises(ValueError):
        TimeSeriesEmbeddingOD(encoder=window_features, window_size=8).fit(series)


def test_invalid_prediction_input(series):
    model = TimeSeriesEmbeddingOD(encoder=window_features, window_size=8,
                                  detector='IForest', random_state=42)
    with pytest.raises(NotFittedError):
        model.decision_function(series)
    model.fit(series)
    with pytest.raises(ValueError, match='window_size'):
        model.decision_function(series[:7])
    with pytest.raises(ValueError, match='channels'):
        model.decision_function(series[:, :1])
    with pytest.raises(ValueError):
        model.decision_function(np.ones((2, 3, 4)))


def test_invalid_encoder_output(series):
    with pytest.raises(ValueError):
        TimeSeriesEmbeddingOD(encoder=lambda X: np.ones((1, 2)),
                              window_size=8).fit(series)


def test_complex_series_is_not_silently_cast(series):
    with pytest.raises(ValueError, match='Complex'):
        TimeSeriesEmbeddingOD(encoder=window_features, window_size=8).fit(
            series.astype(complex) + 1j)
