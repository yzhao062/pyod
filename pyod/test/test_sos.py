# -*- coding: utf-8 -*-


import os
import sys
import unittest
import warnings

import numpy as np
# noinspection PyProtectedMember
from numpy.testing import assert_allclose
from numpy.testing import assert_array_less
from numpy.testing import assert_equal
from numpy.testing import assert_raises
from scipy.stats import rankdata
from sklearn.base import clone

# temporary solution for relative imports in case pyod is not installed
# if pyod is installed, no need to use the following line
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pyod.models.sos import SOS
from pyod.utils.data import generate_data


# TODO: check performance is turned off due to poor performance.

class TestSOS(unittest.TestCase):
    def setUp(self):
        self.n_train = 200
        self.n_test = 100
        self.contamination = 0.1
        # self.roc_floor = 0.8
        self.X_train, self.X_test, self.y_train, self.y_test = generate_data(
            n_train=self.n_train, n_test=self.n_test, n_features=5,
            contamination=self.contamination, random_state=42)

        self.clf = SOS(contamination=self.contamination)
        self.clf.fit(self.X_train)

    def test_parameters(self):
        assert (hasattr(self.clf, 'decision_scores_') and
                self.clf.decision_scores_ is not None)
        assert (hasattr(self.clf, 'labels_') and
                self.clf.labels_ is not None)
        assert (hasattr(self.clf, 'threshold_') and
                self.clf.threshold_ is not None)

    def test_train_scores(self):
        assert_equal(len(self.clf.decision_scores_), self.X_train.shape[0])

    def test_prediction_scores(self):
        pred_scores = self.clf.decision_function(self.X_test)

        # check score shapes
        assert_equal(pred_scores.shape[0], self.X_test.shape[0])

        # check performance
        # assert (roc_auc_score(self.y_test, pred_scores) >= self.roc_floor)

    def test_prediction_labels(self):
        pred_labels = self.clf.predict(self.X_test)
        assert_equal(pred_labels.shape, self.y_test.shape)

    def test_prediction_proba(self):
        pred_proba = self.clf.predict_proba(self.X_test)
        assert (pred_proba.min() >= 0)
        assert (pred_proba.max() <= 1)

    def test_prediction_proba_linear(self):
        pred_proba = self.clf.predict_proba(self.X_test, method='linear')
        assert (pred_proba.min() >= 0)
        assert (pred_proba.max() <= 1)

    def test_prediction_proba_unify(self):
        pred_proba = self.clf.predict_proba(self.X_test, method='unify')
        assert (pred_proba.min() >= 0)
        assert (pred_proba.max() <= 1)

    def test_prediction_proba_parameter(self):
        with assert_raises(ValueError):
            self.clf.predict_proba(self.X_test, method='something')

    def test_prediction_labels_confidence(self):
        pred_labels, confidence = self.clf.predict(self.X_test,
                                                   return_confidence=True)
        assert_equal(pred_labels.shape, self.y_test.shape)
        assert_equal(confidence.shape, self.y_test.shape)
        assert (confidence.min() >= 0)
        assert (confidence.max() <= 1)

    def test_prediction_proba_linear_confidence(self):
        pred_proba, confidence = self.clf.predict_proba(self.X_test,
                                                        method='linear',
                                                        return_confidence=True)
        assert (pred_proba.min() >= 0)
        assert (pred_proba.max() <= 1)

        assert_equal(confidence.shape, self.y_test.shape)
        assert (confidence.min() >= 0)
        assert (confidence.max() <= 1)

    def test_prediction_with_rejection(self):
        pred_labels = self.clf.predict_with_rejection(self.X_test,
                                                      return_stats=False)
        assert_equal(pred_labels.shape, self.y_test.shape)

    def test_prediction_with_rejection_stats(self):
        _, [expected_rejrate, ub_rejrate,
            ub_cost] = self.clf.predict_with_rejection(self.X_test,
                                                       return_stats=True)
        assert (expected_rejrate >= 0)
        assert (expected_rejrate <= 1)
        assert (ub_rejrate >= 0)
        assert (ub_rejrate <= 1)
        assert (ub_cost >= 0)

    def test_fit_predict(self):
        pred_labels = self.clf.fit_predict(self.X_train)
        assert_equal(pred_labels.shape, self.y_train.shape)

    def test_fit_predict_score(self):
        self.clf.fit_predict_score(self.X_test, self.y_test)
        self.clf.fit_predict_score(self.X_test, self.y_test,
                                   scoring='roc_auc_score')
        self.clf.fit_predict_score(self.X_test, self.y_test,
                                   scoring='prc_n_score')
        with assert_raises(NotImplementedError):
            self.clf.fit_predict_score(self.X_test, self.y_test,
                                       scoring='something')

    def test_predict_rank(self):
        pred_socres = self.clf.decision_function(self.X_test)
        pred_ranks = self.clf._predict_rank(self.X_test)

        # assert the order is reserved
        assert_allclose(rankdata(pred_ranks), rankdata(pred_socres), atol=2)
        assert_array_less(pred_ranks, self.X_train.shape[0] + 1)
        assert_array_less(-0.1, pred_ranks)

    def test_predict_rank_normalized(self):
        pred_socres = self.clf.decision_function(self.X_test)
        pred_ranks = self.clf._predict_rank(self.X_test, normalized=True)

        # assert the order is reserved
        assert_allclose(rankdata(pred_ranks), rankdata(pred_socres), atol=2)
        assert_array_less(pred_ranks, 1.01)
        assert_array_less(-0.1, pred_ranks)

    def test_model_clone(self):
        clone_clf = clone(self.clf)

    def test_get_perplexity_numerical_equivalence(self):
        # Equivalence test for issue #635: switching `np.sum(A)` to
        # `A.sum()` (and likewise for the inner `np.sum(D * A)`) must
        # not change the numerical output of _get_perplexity. Verify
        # against an explicit closed-form computation on a fixed input.
        import numpy as np
        from pyod.models.sos import _get_perplexity

        rng = np.random.default_rng(0)
        D = rng.uniform(0.1, 5.0, size=64)
        beta = 0.7
        H, A = _get_perplexity(D, beta)

        # Reference computation, written without using the optimized
        # ndarray method, so a future regression that "improves" the
        # function in a way that changes its semantics would be caught.
        A_ref = np.exp(-D * beta)
        sumA_ref = float(np.sum(A_ref))
        H_ref = float(np.log(sumA_ref) + beta * np.sum(D * A_ref) / sumA_ref)
        assert_allclose(np.asarray(A), A_ref, rtol=1e-12, atol=1e-15)
        assert_allclose(float(H), H_ref, rtol=1e-12, atol=1e-15)

    def test_duplicate_rows_finite_no_warning(self):
        # Regression test for issue #83: >=6 identical rows with default
        # perplexity=4.5 must yield finite scores without overflow warning.
        rng = np.random.RandomState(0)
        base = rng.randn(40, 3)
        X = np.vstack([base, np.repeat(base[:1], 5, axis=0)])
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='overflow encountered',
                                    category=RuntimeWarning)
            clf = SOS().fit(X)
            pred_scores = clf.decision_function(X)
        assert np.all(np.isfinite(clf.decision_scores_))
        assert np.all(np.isfinite(pred_scores))

    def test_binary_data_finite_no_warning(self):
        # Regression test for issue #83: binary/low-cardinality data with
        # many exact-zero neighbors must yield finite scores.
        rng = np.random.RandomState(0)
        X = rng.randint(0, 2, size=(60, 4)).astype(float)
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='overflow encountered',
                                    category=RuntimeWarning)
            clf = SOS().fit(X)
            pred_scores = clf.decision_function(X)
        assert np.all(np.isfinite(clf.decision_scores_))
        assert np.all(np.isfinite(pred_scores))

    def test_duplicate_rows_cityblock_finite_no_warning(self):
        # Regression test for issue #83: 7x repeat with cityblock metric
        # produces exact zero distances reliably.
        rng = np.random.RandomState(0)
        base = rng.randn(40, 3)
        X = np.vstack([base, np.repeat(base[:1], 6, axis=0)])
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='overflow encountered',
                                    category=RuntimeWarning)
            clf = SOS(metric='cityblock').fit(X)
            pred_scores = clf.decision_function(X)
        assert np.all(np.isfinite(clf.decision_scores_))
        assert np.all(np.isfinite(pred_scores))

    def test_tiny_scale_scores_unchanged(self):
        # The overflow stop in _d2a must not fire on legitimate data whose
        # pairwise distances are very small: rescaled data needs a precision
        # near the reciprocal of its distances (above 1e300 for cityblock
        # distances near 1e-302) and must give the same scores up to the
        # bisection tolerance.
        rng = np.random.RandomState(0)
        X = rng.randn(60, 3)
        ref = SOS().fit(X).decision_scores_
        scaled = SOS().fit(X * 1e-120).decision_scores_
        assert_allclose(scaled, ref, atol=1e-3)
        X = rng.rand(10, 3)
        ref = SOS(metric='cityblock').fit(X).decision_scores_
        scaled = SOS(metric='cityblock').fit(X * 1e-302).decision_scores_
        assert_allclose(scaled, ref, atol=1e-3)

    def test_binary_unique_cityblock_finite(self):
        # Regression test for issue #83: binary data without exact duplicates
        # under cityblock metric can hit unreachable perplexity due to tied
        # minimum nonzero distances, causing sumA=0 NaN oscillation.
        rng = np.random.RandomState(0)
        X = np.unique(rng.randint(0, 2, size=(100, 12)).astype(float), axis=0)
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='overflow encountered',
                                    category=RuntimeWarning)
            clf = SOS(metric='cityblock').fit(X)
            pred_scores = clf.decision_function(X)
        assert np.all(np.isfinite(clf.decision_scores_))
        assert np.all(np.isfinite(pred_scores))

    def test_equidistant_nonzero_neighbors_finite(self):
        # Regression test for issue #83: a point with >= perplexity equidistant
        # neighbors at the same nonzero distance (6 neighbors at radius 3.0)
        # cannot reach default perplexity=4.5 and must still yield finite
        # scores.
        rng = np.random.RandomState(0)
        X = np.vstack([
            np.zeros((1, 3)),
            3.0 * np.eye(3),
            -3.0 * np.eye(3),
            rng.randn(20, 3) + 20.0,
        ])
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='overflow encountered',
                                    category=RuntimeWarning)
            clf = SOS().fit(X)
            pred_scores = clf.decision_function(X)
        assert np.all(np.isfinite(clf.decision_scores_))
        assert np.all(np.isfinite(pred_scores))

    def test_single_sample_query_does_not_raise(self):
        # A one-row query has no neighbors. The fallback in _d2a must leave
        # the (NaN) result of that degenerate input alone instead of raising.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            scores = self.clf.decision_function(self.X_test[:1])
        assert scores.shape == (1,)

    def test_integer_input_matches_float_input(self):
        X = np.random.RandomState(42).randint(0, 100, (60, 3))
        expected = SOS().fit(X.astype(np.float64)).decision_scores_
        for dtype in (np.int8, np.uint8, np.int16, np.int64):
            clf = SOS().fit(X.astype(dtype))
            assert_allclose(clf.decision_scores_, expected)
            assert_allclose(clf.decision_function(X.astype(dtype)), expected)

    def test_metric_none_uint8_distance_matrix(self):
        X = np.random.RandomState(42).randint(0, 50, (30, 3))
        diff = X[:, None, :] - X[None, :, :]
        D = np.clip(np.rint(np.sqrt(np.sum(diff ** 2, axis=-1))), 0, 255).astype(np.uint8)
        np.fill_diagonal(D, 0)
        expected = SOS(metric='none').fit(D.astype(np.float64)).decision_scores_
        clf = SOS(metric='none').fit(D)
        assert_allclose(clf.decision_scores_, expected)
        assert_allclose(clf.decision_function(D), expected)

    def tearDown(self):
        pass


if __name__ == '__main__':
    unittest.main()
