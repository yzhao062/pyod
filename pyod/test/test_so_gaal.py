# -*- coding: utf-8 -*-


import contextlib
import io
import os
import sys
import unittest
from unittest import mock

import numpy as np
import torch
# noinspection PyProtectedMember
from numpy.testing import assert_allclose
from numpy.testing import assert_equal
from numpy.testing import assert_raises
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score

# temporary solution for relative imports in case pyod is not installed
# if pyod is installed, no need to use the following line
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pyod.models import gaal_base
from pyod.models.gaal_base import Discriminator, Generator
from pyod.models.so_gaal import SO_GAAL
from pyod.utils.data import generate_data


class TestSO_GAAL(unittest.TestCase):
    """
    Notes: GAN may yield unstable results, so the test is design for running
    models only, without any performance check.
    """

    def setUp(self):
        self.n_train = 1000
        self.n_test = 200
        self.n_features = 2
        self.contamination = 0.1
        # GAN may yield unstable results; turning performance check off
        # self.roc_floor = 0.8
        self.X_train, self.X_test, self.y_train, self.y_test = generate_data(
            n_train=self.n_train, n_test=self.n_test,
            n_features=self.n_features, contamination=self.contamination,
            random_state=42)

        self.clf = SO_GAAL(contamination=self.contamination)
        self.clf.fit(self.X_train)

    def test_parameters(self):
        assert (hasattr(self.clf, 'decision_scores_') and
                self.clf.decision_scores_ is not None)
        assert (hasattr(self.clf, 'labels_') and
                self.clf.labels_ is not None)
        assert (hasattr(self.clf, 'threshold_') and
                self.clf.threshold_ is not None)
        assert (hasattr(self.clf, '_mu') and
                self.clf._mu is not None)
        assert (hasattr(self.clf, '_sigma') and
                self.clf._sigma is not None)
        assert (hasattr(self.clf, 'discriminator') and
                self.clf.discriminator is not None)
        assert (hasattr(self.clf, 'history_') and
                self.clf.history_ is not None)

    def test_history(self):
        self.assertIn('discriminator_loss', self.clf.history_)
        self.assertIn('generator_loss', self.clf.history_)
        self.assertGreater(len(self.clf.history_['generator_loss']), 0)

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

    def test_model_clone(self):
        clone_clf = clone(self.clf)

    def tearDown(self):
        pass


class TestSO_GAALScores(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(42)
        self.X = np.vstack([rng.normal(0.5, 0.05, (380, 2)),
                            rng.uniform(0, 1, (20, 2))])

    def fit(self, X, **kwargs):
        torch.manual_seed(0)
        return SO_GAAL(contamination=0.05, **kwargs).fit(X)

    def test_rows_are_flagged_on_unscaled_data(self):
        clf = self.fit(1000 * self.X - 300)
        assert_equal(clf.labels_.sum(), 20)

    def test_scores_do_not_depend_on_units(self):
        # powers of two, so the scaled data is the same
        original = self.fit(self.X)
        scaled = self.fit(1024 * self.X)
        assert_allclose(original.decision_scores_, scaled.decision_scores_,
                        rtol=1e-6)

    def test_scores_do_not_depend_on_precision(self):
        X = np.arange(400, dtype='float32').reshape(200, 2)
        tiny = self.fit(1e-9 * X)
        assert_allclose(self.fit(1024 * (1e-9 * X)).decision_scores_,
                        tiny.decision_scores_, rtol=1e-6)
        large = self.fit((X + 1e8).astype('float64'))
        assert_allclose(large.decision_function(X + 1e8),
                        large.decision_scores_, rtol=1e-6)

    def test_random_state_repeats_a_fit(self):
        def scores(random_state):
            return SO_GAAL(random_state=random_state, verbose=0).fit(
                self.X).decision_scores_

        first = scores(0)
        torch.rand(3)
        assert np.array_equal(first, scores(0))
        assert not np.array_equal(first, scores(1))
        assert np.array_equal(scores(np.random.RandomState(7)),
                              scores(np.random.RandomState(7)))

    def test_verbose(self):
        for verbose, lines in ((0, 0), (1, 6)):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.fit(self.X, stop_epochs=2, verbose=verbose)
            assert_equal(len(output.getvalue().splitlines()), lines)

    def test_device(self):
        # the parameter wins over the automatic choice
        with mock.patch('torch.cuda.is_available', return_value=True):
            clf = self.fit(self.X, device='cpu')
        assert_equal(next(clf.discriminator.parameters()).device.type, 'cpu')
        assert_equal(clone(clf).device, 'cpu')

        with mock.patch('torch.cuda.is_available', return_value=True), \
                mock.patch.object(Discriminator, 'to') as to:
            to.side_effect = RuntimeError  # stop before CUDA is used
            with assert_raises(RuntimeError):
                self.fit(self.X)
        to.assert_called_once_with('cuda')

    def test_decision_function_matches_training_scores(self):
        for preprocessing in (True, False):
            clf = self.fit(self.X, preprocessing=preprocessing)
            assert_allclose(clf.decision_function(self.X),
                            clf.decision_scores_, rtol=1e-6)

    def test_score_is_one_minus_discriminator(self):
        clf = self.fit(self.X, preprocessing=False)
        with torch.no_grad():
            output = clf.discriminator(torch.tensor(
                self.X, dtype=torch.float32,
                device=next(clf.discriminator.parameters()).device))
        assert_allclose(clf.decision_scores_,
                        1 - output.cpu().numpy().ravel(), rtol=1e-6)

    def test_model_from_earlier_version(self):
        clf = self.fit(self.X)
        # absent in PyOD 3.6.10
        del clf.scaler_, clf.preprocessing
        del clf.random_state, clf.device, clf.verbose
        with self.assertRaisesRegex(NotFittedError, '3.6.10'):
            clf.predict(self.X)
        assert clone(clf).preprocessing
        assert_allclose(clf.fit(self.X).decision_function(self.X),
                        clf.decision_scores_, rtol=1e-6)
        assert clf.scaler_ is not None

    def test_scattered_outliers_score_higher(self):
        # a concentrated cluster, with outliers spread evenly over [0, 1]
        rng = np.random.RandomState(42)
        X = np.vstack([rng.normal(0.5, 0.05, (1900, 10)),
                       rng.uniform(0, 1, (100, 10))])
        y = np.r_[np.zeros(1900), np.ones(100)]
        assert roc_auc_score(y, self.fit(X).decision_scores_) > 0.7

    def test_earlier_network_names(self):
        assert gaal_base.create_generator is Generator
        assert gaal_base.create_discriminator is Discriminator

    def test_initial_networks(self):
        generator = Generator(3)
        noise = torch.rand(50, 3)
        assert_allclose(generator(noise).detach().numpy(), noise.numpy())

        torch.manual_seed(0)
        discriminator = Discriminator(100, 10000)
        for layer in (discriminator.layer1, discriminator.layer2):
            assert_equal(layer.bias.detach().numpy(), 0)
            assert layer.weight.abs().max() <= 0.2  # two standard deviations
        # 0.88 is the spread of a normal distribution cut at two deviations
        assert_allclose(discriminator.layer1.weight.std().item(), 0.088,
                        rtol=0.05)

    def test_discriminator_loss_is_a_mean(self):
        clf = self.fit(self.X, lr_d=0, lr_g=0, preprocessing=False)
        # with fixed networks, the generated points are uniform noise
        fake = 1 - clf.decision_function(
            np.random.RandomState(0).uniform(size=(20000, 2)))
        real = 1 - clf.decision_scores_
        expected = -(np.log(real).mean() + np.log(1 - fake).mean()) / 2
        assert_allclose(np.mean(clf.history_['discriminator_loss']), expected,
                        rtol=0.02)


if __name__ == '__main__':
    unittest.main()
