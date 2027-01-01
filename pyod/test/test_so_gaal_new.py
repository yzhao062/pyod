# -*- coding: utf-8 -*-


import os
import sys
import unittest

import numpy as np
import torch
from numpy.testing import assert_allclose

# temporary solution for relative imports in case pyod is not installed
# if pyod is installed, no need to use the following line
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname("__file__"), '..')))
sys.path.append(os.path.abspath(os.path.dirname("__file__")))

from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score

from pyod.models.so_gaal_new import SO_GAAL
from pyod.utils.data import generate_data


class TestSO_GAAL(unittest.TestCase):
    """
    Notes: GAN may yield unstable results, so the test is design for running
    models only, without any performance check.
    """

    def assertHasAttr(self, obj, intended_attr):
        self.assertTrue(hasattr(obj, intended_attr))

    def assertInRange(self, data, lower, upper):
        self.assertGreaterEqual(data.min(), lower)
        self.assertLessEqual(data.max(), upper)

    def setUp(self):
        self.n_train = 1000
        self.n_test = 200
        self.n_features = 2
        self.contamination = 0.1

        self.X_train, self.X_test, self.y_train, self.y_test = generate_data(
            n_train=self.n_train, n_test=self.n_test,
            n_features=self.n_features, contamination=self.contamination,
            random_state=42)

        self.clf = SO_GAAL(contamination=self.contamination)
        self.clf.fit(self.X_train)

    def test_parameters(self):
        self.assertTrue(hasattr(self.clf, 'decision_scores_'))
        self.assertIsNotNone(self.clf.decision_scores_)
        self.assertTrue(hasattr(self.clf, 'labels_'))
        self.assertIsNotNone(self.clf.labels_)
        self.assertTrue(hasattr(self.clf, 'threshold_'))
        self.assertIsNotNone(self.clf.threshold_)
        self.assertTrue(hasattr(self.clf, '_mu'))
        self.assertIsNotNone(self.clf._mu)
        self.assertTrue(hasattr(self.clf, '_sigma'))
        self.assertIsNotNone(self.clf._sigma)
        self.assertTrue(hasattr(self.clf, 'discriminator'))
        self.assertIsNotNone(self.clf.discriminator)
        self.assertTrue(hasattr(self.clf, 'history_'))
        self.assertIsNotNone(self.clf.history_)

    def test_history(self):
        self.assertIn('loss', self.clf.history_)
        self.assertEqual(len(self.clf.history_['loss']), self.clf.epoch_num)

    def test_train_scores(self):
        self.assertEqual(len(self.clf.decision_scores_), self.X_train.shape[0])

    def test_prediction_scores(self):
        pred_scores = self.clf.decision_function(self.X_test)

        # check score shapes
        self.assertEqual(pred_scores.shape[0], self.X_test.shape[0])

    def test_prediction_labels(self):
        pred_labels = self.clf.predict(self.X_test)
        self.assertEqual(pred_labels.shape, self.y_test.shape)

    def test_prediction_proba(self):
        pred_proba = self.clf.predict_proba(self.X_test)
        self.assertInRange(pred_proba, 0, 1)

    def test_prediction_proba_linear(self):
        pred_proba = self.clf.predict_proba(self.X_test, method='linear')
        self.assertInRange(pred_proba, 0, 1)

    def test_prediction_proba_unify(self):
        pred_proba = self.clf.predict_proba(self.X_test, method='unify')
        self.assertInRange(pred_proba, 0, 1)

    def test_prediction_proba_parameter(self):
        self.assertRaises(ValueError, self.clf.predict_proba, self.X_test,
                          method='something')

    def test_prediction_labels_confidence(self):
        pred_labels, confidence = self.clf.predict(self.X_test,
                                                   return_confidence=True)
        self.assertEqual(pred_labels.shape, self.y_test.shape)
        self.assertEqual(confidence.shape, self.y_test.shape)
        self.assertInRange(confidence, 0, 1)

    def test_prediction_proba_linear_confidence(self):
        pred_proba, confidence = self.clf.predict_proba(self.X_test,
                                                        method='linear',
                                                        return_confidence=True)
        self.assertInRange(pred_proba, 0, 1)
        self.assertEqual(confidence.shape, self.y_test.shape)
        self.assertInRange(confidence, 0, 1)

    def test_prediction_with_rejection(self):
        pred_labels = self.clf.predict_with_rejection(self.X_test,
                                                      return_stats=False)
        self.assertEqual(pred_labels.shape, self.y_test.shape)

    def test_prediction_with_rejection_stats(self):
        _, [expected_rejrate, ub_rejrate,
            ub_cost] = self.clf.predict_with_rejection(self.X_test,
                                                       return_stats=True)
        self.assertGreaterEqual(expected_rejrate, 0)
        self.assertLessEqual(expected_rejrate, 1)
        self.assertGreaterEqual(ub_rejrate, 0)
        self.assertLessEqual(ub_rejrate, 1)
        self.assertGreaterEqual(ub_cost, 0)

    def test_fit_predict(self):
        pred_labels = self.clf.fit_predict(self.X_train)
        self.assertEqual(pred_labels.shape, self.y_train.shape)

    def test_fit_predict_score(self):
        self.clf.fit_predict_score(self.X_test, self.y_test)
        self.clf.fit_predict_score(self.X_test, self.y_test,
                                   scoring='roc_auc_score')
        self.clf.fit_predict_score(self.X_test, self.y_test,
                                   scoring='prc_n_score')
        self.assertRaises(NotImplementedError, self.clf.fit_predict_score,
                          self.X_test, self.y_test, scoring='something')

    def tearDown(self):
        pass


class TestSO_GAALClone(unittest.TestCase):
    """Regression tests for #758: clone() must keep criterion_name."""

    def test_clone_default(self):
        cloned = clone(SO_GAAL())
        self.assertEqual(cloned.get_params()['criterion_name'], 'bce')

    def test_clone_keeps_params_and_criterion(self):
        clf = SO_GAAL(criterion_name='mse', epoch_num=6, verbose=0)
        cloned = clone(clf)
        self.assertEqual(cloned.get_params(), clf.get_params())
        self.assertIs(type(cloned.criterion), type(clf.criterion))


class TestSO_GAALScores(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(42)
        self.X = np.vstack([rng.normal(0.5, 0.05, (380, 2)),
                            rng.uniform(0, 1, (20, 2))])

    def fit(self, X, **kwargs):
        return SO_GAAL(contamination=0.05, random_state=0, verbose=0,
                       **kwargs).fit(X)

    def score(self, clf, X):
        with torch.no_grad():
            output = clf.discriminator(
                torch.tensor(X, dtype=torch.float32, device=clf.device))
        return 1 - output.cpu().numpy().ravel()

    def test_score_is_one_minus_discriminator_on_unit_range(self):
        X = 1000 * self.X - 300
        scaled = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
        clf = self.fit(X)
        assert_allclose(clf.decision_scores_, self.score(clf, scaled),
                        rtol=1e-4)

        clf = self.fit(self.X, preprocessing=False)
        assert_allclose(clf.decision_scores_, self.score(clf, self.X),
                        rtol=1e-6)

    def test_scores_do_not_depend_on_units(self):
        X = np.column_stack([self.X, np.ones(len(self.X))])
        clf, small = self.fit(X), self.fit(1e-10 * X)
        assert_allclose(small.decision_scores_, clf.decision_scores_,
                        rtol=1e-4)
        assert_allclose(small.decision_function(1e-10 * X),
                        clf.decision_scores_, rtol=1e-4)

    def test_deprecated(self):
        with self.assertWarnsRegex(FutureWarning, 'pyod.models.so_gaal'):
            clf = SO_GAAL()
        assert clf.epoch_num == 60  # as stop_epochs=20 in so_gaal

    def test_scattered_outliers_score_higher(self):
        # a concentrated cluster, with outliers spread evenly over [0, 1]
        rng = np.random.RandomState(42)
        X = np.vstack([rng.normal(0.5, 0.05, (1900, 10)),
                       rng.uniform(0, 1, (100, 10))])
        y = np.r_[np.zeros(1900), np.ones(100)]
        assert roc_auc_score(y, self.fit(X).decision_scores_) > 0.7

    def test_generator_trains_until_the_stop_epoch(self):
        clf = self.fit(self.X, epoch_num=9)
        losses = np.array(clf.history_['loss'])[:, 1]
        # epochs 1 to 3, and the one in which the stop takes effect
        assert (losses[:4] > 0).all()
        assert (losses[4:] == 0).all()
        weight = clf.generator.layer1.weight.detach().cpu()
        assert not torch.equal(weight, torch.eye(2))

        clf.set_params(epoch_num=3).fit(self.X)
        losses = np.array(clf.history_['loss'])[:, 1]
        assert (losses[:2] > 0).all() and losses[2] == 0

    def test_discriminator_loss_is_a_mean(self):
        clf = self.fit(self.X, lr_d=0, lr_g=0, preprocessing=False)
        # with fixed networks, the generated points are uniform noise
        fake = 1 - clf.decision_function(
            np.random.RandomState(0).uniform(size=(20000, 2)))
        real = 1 - clf.decision_scores_
        expected = -(np.log(real).mean() + np.log(1 - fake).mean()) / 2
        losses = np.array(clf.history_['loss'])[:, 0]
        assert_allclose(losses.mean(), expected, rtol=0.02)

    def test_model_from_earlier_version(self):
        clf = self.fit(self.X, epoch_num=3)
        # the networks of PyOD 3.6.10 have block1 and block2
        clf.discriminator.block1 = clf.discriminator.layer1
        with self.assertRaisesRegex(NotFittedError, '3.6.10'):
            clf.predict(self.X)
        clf.fit(self.X).predict(self.X)


if __name__ == '__main__':
    unittest.main()
