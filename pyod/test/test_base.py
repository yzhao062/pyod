# -*- coding: utf-8 -*-

import os
import sys
import unittest
import warnings

import numpy as np
from numpy.testing import assert_allclose
from numpy.testing import assert_equal
from numpy.testing import assert_raises
from scipy.special import erf

# temporary solution for relative imports in case pyod is not installed
# if pyod is installed, no need to use the following line
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pyod.models.base import BaseDetector
from pyod.models.knn import KNN
from pyod.utils.data import generate_data

from sklearn.utils.validation import check_is_fitted

try:
    # Present in newer sklearn versions (1.3+, 1.4+, 1.8rc1, etc.)
    from sklearn.utils._tags import get_tags
except ImportError:
    get_tags = None


# Check sklearn\tests\test_base
# A few test classes
# noinspection PyMissingConstructor,PyPep8Naming
class MyEstimator(BaseDetector):

    def __init__(self, l1=0, empty=None):
        self.l1 = l1
        self.empty = empty

    def fit(self, X, y=None):
        pass

    def decision_function(self, X):
        pass


# noinspection PyMissingConstructor
class K(BaseDetector):
    def __init__(self, c=None, d=None):
        self.c = c
        self.d = d

    def fit(self, X, y=None):
        pass

    def decision_function(self, X):
        pass


# noinspection PyMissingConstructor
class T(BaseDetector):
    def __init__(self, a=None, b=None):
        self.a = a
        self.b = b

    def fit(self, X, y=None):
        pass

    def decision_function(self, X):
        pass


# noinspection PyMissingConstructor
class ModifyInitParams(BaseDetector):
    """Deprecated behavior.
    Equal parameters but with a type cast.
    Doesn't fulfill a is a
    """

    def __init__(self, a=np.array([0])):
        self.a = a.copy()

    def fit(self, X, y=None):
        pass

    def decision_function(self, X):
        pass


# noinspection PyMissingConstructor
class VargEstimator(BaseDetector):
    """scikit-learn estimators shouldn't have vargs."""

    def __init__(self, *vargs):
        pass

    def fit(self, X, y=None):
        pass

    def decision_function(self, X):
        pass


class Dummy1(BaseDetector):
    def __init__(self, contamination=0.1):
        super(Dummy1, self).__init__(contamination=contamination)

    def decision_function(self, X):
        pass

    def fit(self, X, y=None):
        pass


class Dummy2(BaseDetector):
    def __init__(self, contamination=0.1):
        super(Dummy2, self).__init__(contamination=contamination)

    def decision_function(self, X):
        pass

    def fit(self, X, y=None):
        return X


class Dummy3(BaseDetector):
    def __init__(self, contamination=0.1):
        super(Dummy3, self).__init__(contamination=contamination)

    def decision_function(self, X):
        pass

    def fit(self, X, y=None):
        self.labels_ = X


class ScorePassthrough(BaseDetector):
    """Uses the supplied values as decision scores.

    ``fit`` stores ``X`` as the training scores. ``decision_function``
    returns ``X`` unchanged, so ``predict_proba`` can be tested without a
    real detector.
    """

    def __init__(self, contamination=0.1):
        super(ScorePassthrough, self).__init__(contamination=contamination)

    def fit(self, X, y=None):
        self.decision_scores_ = np.asarray(X, dtype=float).ravel()
        self._process_decision_scores()
        return self._set_n_classes(y)

    def decision_function(self, X):
        return np.asarray(X, dtype=float).ravel()


class TestPredictProbaUnify(unittest.TestCase):
    def test_zero_training_std_is_finite_and_quiet(self):
        # Issue #510: identical training scores make _sigma 0, and the
        # unifying conversion divides by that standard deviation.
        clf = ScorePassthrough().fit(np.ones(30))
        assert_equal(clf._sigma, 0.0)
        test_scores = np.array([1.0, 5.0, 0.0])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            proba = clf.predict_proba(test_scores, method="unify")

        runtime_warnings = [
            item for item in caught
            if issubclass(item.category, RuntimeWarning)
        ]
        assert_equal(len(runtime_warnings), 0)
        assert_equal(np.isfinite(proba).all(), True)
        # At the training score the Gaussian z-score is 0. Scores above it
        # are infinitely high and scores below it are infinitely low.
        assert_allclose(proba[:, 1], [0.0, 1.0, 0.0])
        assert_allclose(proba.sum(axis=1), [1.0, 1.0, 1.0])

    def test_zero_training_std_preserves_nan_scores(self):
        clf = ScorePassthrough().fit(np.ones(30))
        test_scores = np.array([1.0, np.nan, 5.0])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            proba = clf.predict_proba(test_scores, method="unify")

        runtime_warnings = [
            item for item in caught
            if issubclass(item.category, RuntimeWarning)
        ]
        assert_equal(len(runtime_warnings), 0)
        assert_allclose(proba[0], [1.0, 0.0])
        assert_equal(np.isnan(proba[1]).all(), True)
        assert_allclose(proba[2], [0.0, 1.0])

    def test_nonzero_training_std_matches_erf(self):
        train_scores = np.array([0.0, 1.0, 2.0, 3.0])
        clf = ScorePassthrough().fit(train_scores)
        test_scores = np.array([1.0, 4.0, -1.0])

        proba = clf.predict_proba(test_scores, method="unify")
        expected = erf(
            (test_scores - clf._mu) / (clf._sigma * np.sqrt(2))
        ).clip(0, 1)
        assert_allclose(proba[:, 1], expected)
        assert_allclose(proba[:, 0], 1 - expected)

    def test_nonrepresentable_constant_scores_unify(self):
        # Non-representable constant scores (e.g. 0.1, 0.7) can yield
        # non-zero np.std from mean summation rounding unless handled.
        for c, n in ((0.1, 7), (0.7, 30), (1.0 / 3.0, 30)):
            clf = ScorePassthrough().fit(np.full(n, c))
            assert_equal(clf._sigma, 0.0)
            test_scores = np.array([c, c + 1.0, c - 1.0, np.nan])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                proba = clf.predict_proba(test_scores, method="unify")
            runtime_warnings = [
                item for item in caught
                if issubclass(item.category, RuntimeWarning)
            ]
            assert_equal(len(runtime_warnings), 0)
            assert_allclose(proba[0], [1.0, 0.0])
            assert_allclose(proba[1], [0.0, 1.0])
            assert_allclose(proba[2], [1.0, 0.0])
            assert_equal(np.isnan(proba[3]).all(), True)


class TestBASE(unittest.TestCase):
    def setUp(self):
        self.n_train = 100
        self.n_test = 50
        self.contamination = 0.1
        self.roc_floor = 0.6
        self.X_train, self.X_test, self.y_train, self.y_test = generate_data(
            n_train=self.n_train, n_test=self.n_test,
            contamination=self.contamination)

    def test_init(self):
        """
        Test base class initialization

        :return:
        """
        self.dummy_clf = Dummy1()
        assert_equal(self.dummy_clf.contamination, 0.1)

        self.dummy_clf = Dummy1(contamination=0.2)
        assert_equal(self.dummy_clf.contamination, 0.2)

        with assert_raises(ValueError):
            Dummy1(contamination=0.51)

        with assert_raises(ValueError):
            Dummy1(contamination=0)

        with assert_raises(ValueError):
            Dummy1(contamination=-0.5)

    def test_fit(self):
        self.dummy_clf = Dummy2()
        assert_equal(self.dummy_clf.fit(0), 0)

    def test_fit_predict(self):
        # TODO: add more testcases

        self.dummy_clf = Dummy3()

        assert_equal(self.dummy_clf.fit_predict(0), 0)

    def test_predict_proba(self):
        # TODO: create uniform testcases
        pass

    def test_predict_proba_list_input(self):
        # predict_proba accepts the same array-likes as predict.
        clf = KNN(contamination=self.contamination).fit(self.X_train)
        X_list = self.X_test.tolist()
        for method in ('linear', 'unify'):
            assert_allclose(clf.predict_proba(X_list, method=method),
                            clf.predict_proba(self.X_test, method=method))
        probs, confidence = clf.predict_proba(X_list, return_confidence=True)
        assert_equal(probs.shape, (self.n_test, 2))
        assert_equal(confidence.shape, (self.n_test,))

    def test_predict_proba_single_class_y(self):
        # Issues #292, #299: single-class y must keep 2 probability columns.
        ref = KNN(contamination=self.contamination).fit(self.X_train)
        for y_val in (0, 1):
            y_single = np.full(self.n_train, y_val, dtype=int)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                clf = KNN(contamination=self.contamination).fit(
                    self.X_train, y_single)
            assert_equal(clf._classes, 2)
            for method in ('linear', 'unify'):
                proba = clf.predict_proba(self.X_test, method=method)
                assert_equal(proba.shape, (self.n_test, 2))
                assert_allclose(
                    proba, ref.predict_proba(self.X_test, method=method))

        # 3+ distinct labels retain their column count.
        y_three = np.arange(self.n_train) % 3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            clf3 = KNN(contamination=self.contamination).fit(
                self.X_train, y_three)
        for method in ('linear', 'unify'):
            assert_equal(
                clf3.predict_proba(self.X_test, method=method).shape,
                (self.n_test, 3))

    def test_predict_confidence(self):
        # TODO: create uniform testcases
        pass

    def test_rank(self):
        # TODO: create uniform testcases
        pass

    def test_repr(self):
        # Smoke test the repr of the base estimator.
        my_estimator = MyEstimator()
        repr(my_estimator)
        test = T(K(), K())
        assert_equal(
            repr(test),
            "T(a=K(c=None, d=None), b=K(c=None, d=None))"
        )

        some_est = T(a=["long_params"] * 1000)
        assert_equal(len(repr(some_est)), 415)

    def test_str(self):
        # Smoke test the str of the base estimator
        my_estimator = MyEstimator()
        str(my_estimator)

    def test_get_params(self):
        test = T(K(), K())

        assert ('a__d' in test.get_params(deep=True))
        assert ('a__d' not in test.get_params(deep=False))

        test.set_params(a__d=2)
        assert (test.a.d == 2)
        assert_raises(ValueError, test.set_params, a__a=2)

    def tearDown(self):
        pass

    @unittest.skipIf(get_tags is None, "sklearn is too old and does not provide get_tags")
    def test_sklearn_tags_and_check_is_fitted(self):
        # Dummy1 is a BaseDetector subclass
        clf = Dummy1()

        # 1. get_tags should work and identify it as outlier_detector
        tags = get_tags(clf)
        assert_equal(tags.estimator_type, "outlier_detector")

        # 2. Simulate a fitted model
        clf.labels_ = np.zeros(10)
        clf.decision_scores_ = np.zeros(10)
        clf.threshold_ = 0.5

        # This should NOT raise AttributeError on sklearn >= 1.8
        check_is_fitted(clf, ['decision_scores_', 'threshold_', 'labels_'])



if __name__ == '__main__':
    unittest.main()
