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

    def test_univariate_constant_plateau(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=200)
        x[:40] = 0.0
        clf = MatrixProfile(window_size=8, contamination=0.1)
        clf.fit(x)
        assert np.all(np.isfinite(clf.decision_scores_))
        assert np.isfinite(clf.threshold_)

    def test_multivariate_plateau_in_one_channel(self):
        rng = np.random.default_rng(42)
        ch0 = rng.normal(size=200)
        ch1 = rng.normal(size=200)
        ch1[:40] = 0.0
        X = np.column_stack([ch0, ch1])
        for agg in ('max', 'mean'):
            clf = MatrixProfile(window_size=8, contamination=0.1,
                                channel_aggregation=agg)
            clf.fit(X)
            assert np.all(np.isfinite(clf.decision_scores_))
            assert np.isfinite(clf.threshold_)

    def test_fully_constant_series_raises(self):
        for X in (np.zeros(200), np.full((200, 2), 5.0),
                  np.full(200, 3.7), np.full((200, 2), 23.7)):
            clf = MatrixProfile(window_size=8)
            with self.assertRaises(ValueError):
                clf.fit(X)

    def test_series_too_short_for_exclusion_zone_raises(self):
        # Length passes the n >= window_size + 1 check, but every pair of
        # subsequences lies inside the exclusion zone, so no profile value
        # is finite.
        rng = np.random.default_rng(42)
        clf = MatrixProfile(window_size=8)
        with self.assertRaises(ValueError):
            clf.fit(rng.normal(size=10))
        clf.fit(rng.normal(size=11))
        assert np.all(np.isfinite(clf.decision_scores_))

    def test_spike_during_other_channel_plateau(self):
        rng = np.random.default_rng(42)
        t = np.arange(200)
        ch_a = np.sin(2 * np.pi * t / 20) + 0.05 * rng.normal(size=200)
        ch_b = np.sin(2 * np.pi * t / 20) + 0.05 * rng.normal(size=200)
        ch_b[10:70] = 0.0
        ch_a[30:34] += 5.0
        X = np.column_stack([ch_a, ch_b])
        for agg in ('max', 'mean'):
            clf = MatrixProfile(window_size=8, contamination=0.1,
                                channel_aggregation=agg)
            clf.fit(X)
            assert np.all(np.isfinite(clf.decision_scores_))
            assert np.isfinite(clf.threshold_)
            if agg == 'mean':
                assert np.all(clf.labels_[30:34] == 1)
            else:
                # Under 'max' the plateau edges of channel b compete for
                # the contamination quota, so check the ranking instead.
                assert clf.decision_scores_[30:34].min() > np.percentile(
                    clf.decision_scores_, 75)

    def test_overlapping_plateaus_across_channels(self):
        rng = np.random.default_rng(42)
        base0 = rng.normal(size=200)
        base1 = rng.normal(size=200)
        ch0 = base0.copy()
        ch1 = base1.copy()
        ch0[:120] = 0.0
        ch1[80:] = 0.0
        X = np.column_stack([ch0, ch1])
        for agg in ('max', 'mean'):
            clf = MatrixProfile(window_size=8, contamination=0.1,
                                channel_aggregation=agg)
            clf.fit(X)
            assert np.all(np.isfinite(clf.decision_scores_))
            assert np.isfinite(clf.threshold_)
            # Overlap where both channels are inside plateaus (87..112)
            # is filled with threshold_, while non-overlapping regions
            # remain valid.
            np.testing.assert_allclose(
                clf.decision_scores_[87:113], clf.threshold_)
            assert not np.allclose(
                clf.decision_scores_[:80], clf.threshold_)


if __name__ == '__main__':
    unittest.main()
