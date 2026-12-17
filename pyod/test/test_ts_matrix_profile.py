# -*- coding: utf-8 -*-
"""Tests for MatrixProfile."""

import os
import sys
import unittest

import numpy as np

# temporary solution for relative imports in case pyod is not installed
# if pyod is installed, no need to use the following line
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pyod.models.ts_matrix_profile import MatrixProfile
from pyod.utils.data import generate_ts_data


class TestMatrixProfile(unittest.TestCase):
    def setUp(self):
        self.X_train, self.X_test, self.y_train, self.y_test = \
            generate_ts_data(n_train=300, n_test=100, contamination=0.05,
                             random_state=42)

    def test_fit(self):
        clf = MatrixProfile(window_size=20, contamination=0.1)
        clf.fit(self.X_train)
        assert len(clf.decision_scores_) == 300
        assert hasattr(clf, 'labels_')
        assert hasattr(clf, 'threshold_')

    def test_multivariate(self):
        X_multi = generate_ts_data(
            n_train=300, n_test=100, n_channels=3, contamination=0.05,
            random_state=42)[0]
        clf = MatrixProfile(window_size=20)
        clf.fit(X_multi)
        assert len(clf.decision_scores_) == 300

    def test_transductive_no_decision_function(self):
        clf = MatrixProfile(window_size=20)
        clf.fit(self.X_train)
        with self.assertRaises(NotImplementedError):
            clf.decision_function(np.random.randn(100))

    def test_transductive_no_predict(self):
        clf = MatrixProfile(window_size=20)
        clf.fit(self.X_train)
        with self.assertRaises(NotImplementedError):
            clf.predict(np.random.randn(100))

    def test_short_series_raises(self):
        with self.assertRaises(ValueError):
            clf = MatrixProfile(window_size=50)
            clf.fit(np.random.randn(30))

    def test_anomaly_scores_nonnegative(self):
        clf = MatrixProfile(window_size=20)
        clf.fit(self.X_train)
        # After threshold fill, some boundary scores equal threshold
        # All valid MP scores should be >= 0
        assert np.all(clf.decision_scores_ >= 0)

    def test_constant_channel_multivariate(self):
        rng = np.random.default_rng(42)
        t = np.arange(200)
        sig = np.sin(2 * np.pi * t / 20) + 0.05 * rng.normal(size=200)
        sig[100:104] += 5.0
        X = np.column_stack([sig, np.zeros(200)])
        clf = MatrixProfile(window_size=8, contamination=0.1)
        clf.fit(X)
        assert np.all(np.isfinite(clf.decision_scores_))
        assert np.isfinite(clf.threshold_)
        assert len(clf.decision_scores_) == 200
        # the injected burst is flagged
        assert np.all(clf.labels_[100:104] == 1)

    def test_constant_channel_nonzero_offset(self):
        # A flat sensor channel sits at a non-zero level in practice, where
        # round-off in the rolling statistics must not hide the constancy.
        rng = np.random.default_rng(42)
        sig = rng.normal(size=200)
        for level in (3.7, 23.7, 1000.1):
            X = np.column_stack([sig, np.full(200, level)])
            for agg in ('max', 'mean'):
                uni = MatrixProfile(window_size=8, contamination=0.1,
                                    channel_aggregation=agg).fit(sig)
                clf = MatrixProfile(window_size=8, contamination=0.1,
                                    channel_aggregation=agg)
                clf.fit(X)
                assert np.all(np.isfinite(clf.decision_scores_))
                assert np.isfinite(clf.threshold_)
                assert np.sum(clf.labels_) >= 1
                np.testing.assert_allclose(
                    clf.decision_scores_, uni.decision_scores_,
                    rtol=1e-6, atol=1e-6)

    def test_fully_constant_series_raises(self):
        for X in (np.zeros(200), np.full((200, 2), 5.0),
                  np.full(200, 3.7), np.full((200, 2), 23.7)):
            clf = MatrixProfile(window_size=8)
            with self.assertRaises(ValueError):
                clf.fit(X)

    def test_short_plateau_still_flagged(self):
        # A flat stretch inside a channel keeps its 3.6.9 behavior in this
        # release: its timestamps score inf and are labeled outliers while
        # the threshold stays finite.
        rng = np.random.default_rng(42)
        x = rng.normal(size=200)
        x[100:110] = 0.0
        clf = MatrixProfile(window_size=8, contamination=0.1).fit(x)
        assert np.isfinite(clf.threshold_)
        assert np.all(clf.labels_[100:110] == 1)


if __name__ == '__main__':
    unittest.main()
