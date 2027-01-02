# -*- coding: utf-8 -*-


import os
import sys
import unittest

import numpy as np
# noinspection PyProtectedMember
from numpy.testing import (assert_allclose, assert_array_less, assert_equal,
                           assert_raises)
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from pyod.models.gmm import GMM
from pyod.utils.data import generate_data_clusters

# temporary solution for relative imports in case pyod is not installed
# if pyod is installed, no need to use the following line
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class TestGMM(unittest.TestCase):
    def setUp(self):
        self.n_train = 200
        self.n_test = 100
        self.contamination = 0.1
        self.n_components = 4
        self.roc_floor = 0.8
        self.X_train, self.X_test, self.y_train, self.y_test = generate_data_clusters(
            n_train=self.n_train,
            n_test=self.n_test,
            n_clusters=self.n_components,
            contamination=self.contamination,
            random_state=42,
        )

        self.clf = GMM(n_components=self.n_components,
                       contamination=self.contamination)
        self.clf.fit(self.X_train)

    def test_parameters(self):
        assert (
                hasattr(self.clf, "decision_scores_")
                and self.clf.decision_scores_ is not None
        )
        assert hasattr(self.clf, "labels_") and self.clf.labels_ is not None
        assert hasattr(self.clf,
                       "threshold_") and self.clf.threshold_ is not None
        assert hasattr(self.clf, "weights_") and self.clf.weights_ is not None
        assert hasattr(self.clf, "means_") and self.clf.means_ is not None
        assert hasattr(self.clf,
                       "covariances_") and self.clf.covariances_ is not None
        assert hasattr(self.clf,
                       "precisions_") and self.clf.precisions_ is not None
        assert (
                hasattr(self.clf, "precisions_cholesky_")
                and self.clf.precisions_cholesky_ is not None
        )
        assert hasattr(self.clf,
                       "converged_") and self.clf.converged_ is not None
        assert hasattr(self.clf, "n_iter_") and self.clf.n_iter_ is not None
        assert hasattr(self.clf,
                       "lower_bound_") and self.clf.lower_bound_ is not None

    def test_train_scores(self):
        assert_equal(len(self.clf.decision_scores_), self.X_train.shape[0])

    def test_prediction_scores(self):
        pred_scores = self.clf.decision_function(self.X_test)

        # check score shapes
        assert_equal(pred_scores.shape[0], self.X_test.shape[0])

        # check performance
        assert roc_auc_score(self.y_test, pred_scores) >= self.roc_floor

    def test_prediction_labels(self):
        pred_labels = self.clf.predict(self.X_test)
        assert_equal(pred_labels.shape, self.y_test.shape)

    def test_prediction_proba(self):
        pred_proba = self.clf.predict_proba(self.X_test)
        assert pred_proba.min() >= 0
        assert pred_proba.max() <= 1

    def test_prediction_proba_linear(self):
        pred_proba = self.clf.predict_proba(self.X_test, method="linear")
        assert pred_proba.min() >= 0
        assert pred_proba.max() <= 1

    def test_prediction_proba_unify(self):
        pred_proba = self.clf.predict_proba(self.X_test, method="unify")
        assert pred_proba.min() >= 0
        assert pred_proba.max() <= 1

    def test_prediction_proba_parameter(self):
        with assert_raises(ValueError):
            self.clf.predict_proba(self.X_test, method="something")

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

    def test_predict_rank(self):
        pred_socres = self.clf.decision_function(self.X_test)
        pred_ranks = self.clf._predict_rank(self.X_test)

        # assert the order is reserved
        # assert_allclose(rankdata(pred_ranks), rankdata(pred_socres), atol=2)
        assert_array_less(pred_ranks, self.X_train.shape[0] + 1)
        assert_array_less(-0.1, pred_ranks)

    def test_predict_rank_normalized(self):
        pred_socres = self.clf.decision_function(self.X_test)
        pred_ranks = self.clf._predict_rank(self.X_test, normalized=True)

        # assert the order is reserved
        # assert_allclose(rankdata(pred_ranks), rankdata(pred_socres), atol=2)
        assert_array_less(pred_ranks, 1.01)
        assert_array_less(-0.1, pred_ranks)

    def test_model_clone(self):
        clone_clf = clone(self.clf)

    def test_dataframe_no_feature_name_warning(self):
        """Regression test for GitHub issue #540.

        Scoring a pandas DataFrame must not raise the scikit-learn
        feature-name UserWarning. ``fit`` strips column names via
        ``check_array``, so ``decision_function`` (and the predict paths
        that route through it) must do the same.
        """
        import warnings

        import pytest

        pd = pytest.importorskip("pandas")

        cols = ["f%d" % i for i in range(self.X_train.shape[1])]
        df_train = pd.DataFrame(self.X_train, columns=cols)
        df_test = pd.DataFrame(self.X_test, columns=cols)

        clf = GMM(n_components=self.n_components,
                  contamination=self.contamination)
        clf.fit(df_train)

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            clf.decision_function(df_test)
            clf.predict(df_test)
            clf.predict_proba(df_test)

    def test_integer_input_matches_float_input(self):
        X = np.random.RandomState(42).randint(0, 200, (60, 3))
        clf_int = GMM(random_state=42).fit(X)
        clf_float = GMM(random_state=42).fit(X.astype(np.float64))

        assert_allclose(clf_int.decision_scores_,
                        clf_float.decision_scores_)
        assert_allclose(clf_int.decision_function(X),
                        clf_float.decision_function(X))

    def tearDown(self):
        pass


if __name__ == "__main__":
    unittest.main()
