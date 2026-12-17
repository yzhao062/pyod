# -*- coding: utf-8 -*-


import copy
import os
import sys
import unittest
import warnings

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from numpy.testing import assert_allclose
from sklearn.base import clone

from pyod.models.lscp import LSCP
from pyod.models.lof import LOF
from pyod.models.knn import KNN


def _two_lof_detectors():
    return [LOF(), LOF()]


def _six_lof_detectors():
    return [LOF(n_neighbors=k) for k in (5, 10, 15, 20, 25, 30)]


class TestLSCPParameterContract(unittest.TestCase):
    """get_params()/clone() must describe the estimator the user built.

    fit used to write check_random_state(self.random_state) and the n_bins
    clamp back onto the constructor parameters (#754), so one fit changed
    what clone() produced and what get_params() reported.
    """

    def setUp(self):
        rng = np.random.RandomState(42)
        self.X = np.vstack([rng.rand(60, 6), rng.rand(6, 6) + 8.0])

    def test_parameters_stored_as_given(self):
        clf = LSCP(detector_list=_two_lof_detectors(),
                   n_bins=10, random_state=0)
        clf.fit(self.X)
        assert clf.n_bins == 10
        assert clf.random_state == 0
        assert clf.get_params(deep=False)["n_bins"] == 10
        assert clf.get_params(deep=False)["random_state"] == 0

    def test_random_state_not_replaced_by_generator(self):
        # fit used to store the resolved RandomState object in place of the
        # seed, so get_params() leaked a live generator (#754).
        clf = LSCP(detector_list=_two_lof_detectors(), random_state=0)
        clf.fit(self.X)
        assert not isinstance(clf.random_state, np.random.RandomState)

    def test_clone_preserves_parameters(self):
        clf = LSCP(detector_list=_two_lof_detectors(),
                   n_bins=10, random_state=0)
        clf.fit(self.X)
        cloned = clone(clf)
        assert cloned.n_bins == 10
        assert cloned.random_state == 0
        assert cloned.get_params(deep=False)["n_bins"] == 10
        assert cloned.get_params(deep=False)["random_state"] == 0

    def test_fitted_attributes_expose_resolved_values(self):
        clf = LSCP(detector_list=_two_lof_detectors(),
                   n_bins=10, random_state=0)
        clf.fit(self.X)
        assert isinstance(clf.random_state_, np.random.RandomState)
        # n_bins=10 with two detectors clamps, so the fitted attribute is 2
        # while the parameter stays 10 (checked above and in the clamp test).
        assert clf.n_bins_ == 2

    def test_n_bins_clamped_to_fitted_attribute_only(self):
        # n_bins=10 with two detectors used to overwrite self.n_bins to 2.
        clf = LSCP(detector_list=_two_lof_detectors(), n_bins=10)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.fit(self.X)
        assert clf.n_bins == 10
        assert clf.n_bins_ == 2
        reduction = [w for w in caught
                     if "reducing n_bins to n_clf" in str(w.message)]
        assert len(reduction) == 1

    def test_warning_fires_once_per_fit_not_per_instance(self):
        # The n_bins clamp warning fires once in fit and does not repeat
        # during decision_function.
        clf = LSCP(detector_list=_two_lof_detectors(), n_bins=10)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.fit(self.X)
        reduction = [w for w in caught
                     if "reducing n_bins to n_clf" in str(w.message)]
        assert len(reduction) == 1
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.decision_function(self.X)
        reduction = [w for w in caught
                     if "reducing n_bins to n_clf" in str(w.message)]
        assert len(reduction) == 0

    def test_clone_after_fit_round_trips_scores(self):
        # A cloned estimator must reproduce the original's scores from the
        # same seed; before #754 the clone inherited the advanced generator.
        X = np.random.RandomState(1).randn(300, 8)
        base = LSCP(detector_list=_six_lof_detectors(),
                    n_bins=10, random_state=0)
        first = base.fit(X).decision_scores_.copy()
        assert_allclose(base.fit(X).decision_scores_, first)
        assert_allclose(clone(base).fit(X).decision_scores_, first)

    def test_none_random_state_keeps_advancing_behavior(self):
        # random_state=None stays None after fit and draws from the global
        # numpy RNG on each fit.
        clf = LSCP(detector_list=_six_lof_detectors(), random_state=None)
        np.random.seed(0)
        first = clf.fit(self.X).decision_scores_.copy()
        assert clf.random_state is None
        second = clf.fit(self.X).decision_scores_.copy()
        assert not np.allclose(first, second)
        np.random.seed(0)
        again = clf.fit(self.X).decision_scores_.copy()
        assert_allclose(first, again)

    def test_local_max_features_not_mutated_on_clamp(self):
        # #789: local_max_features > 1.0 must stay as given in get_params()
        # and clone(), and warn at most once per fit.
        clf = LSCP(detector_list=_two_lof_detectors(),
                   local_max_features=1.5, random_state=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.fit(self.X)
        clamp_warns = [w for w in caught
                       if "Local max features greater than 1.0" in str(w.message)]
        assert len(clamp_warns) == 1
        assert clf.get_params(deep=False)["local_max_features"] == 1.5
        assert clone(clf).get_params(deep=False)["local_max_features"] == 1.5

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.decision_function(self.X)
        clamp_warns = [w for w in caught
                       if "Local max features greater than 1.0" in str(w.message)]
        assert len(clamp_warns) == 0

    def test_refit_after_1d_preserves_local_min_features(self):
        # #804: fitting on 1-feature data used to mutate local_min_features to
        # 1.0, breaking subsequent multi-feature refits on the same instance.
        rng = np.random.RandomState(0)
        X_1d = rng.randn(80, 1)
        X_6d = rng.randn(80, 6)

        clf = LSCP(detector_list=_six_lof_detectors(),
                   n_bins=6, random_state=0)
        with warnings.catch_warnings(record=True) as caught_1d:
            warnings.simplefilter("always")
            clf.fit(X_1d)
        equals_1d = [w for w in caught_1d
                     if "Local min features equals" in str(w.message)]
        assert len(equals_1d) == 1

        with warnings.catch_warnings(record=True) as caught_6d:
            warnings.simplefilter("always")
            clf.fit(X_6d)
        equals_6d = [w for w in caught_6d
                     if "Local min features equals" in str(w.message)]
        assert len(equals_6d) == 0
        assert clf.local_min_features == 0.5

        fresh = LSCP(detector_list=_six_lof_detectors(),
                     n_bins=6, random_state=0).fit(X_6d)
        assert_allclose(clf.decision_scores_, fresh.decision_scores_)

    def test_small_n_train_clamps_local_region_size_locally(self):
        # #132: fewer training samples than local_region_size must clamp
        # locally with a warning instead of raising in KDTree.query.
        X_small = np.random.RandomState(0).randn(25, 8)
        clf = LSCP(detector_list=[KNN(n_neighbors=2), KNN(n_neighbors=4)],
                   random_state=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.fit(X_small)
        clamp_warns = [w for w in caught
                       if "Local region size of 30 is larger" in str(w.message)]
        assert len(clamp_warns) == 1
        assert clf.local_region_size == 30
        assert clf.get_params(deep=False)["local_region_size"] == 30
        assert np.isfinite(clf.decision_scores_).all()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scores = clf.decision_function(X_small)
        clamp_warns = [w for w in caught
                       if "Local region size of 30 is larger" in str(w.message)]
        assert len(clamp_warns) == 0
        assert scores.shape == (25,)
        assert np.isfinite(scores).all()

    def test_single_training_row_raises(self):
        # The local region needs two distinct training rows; one row used
        # to reach an assertion, or loop forever under python -O.
        clf = LSCP(detector_list=_two_lof_detectors(), random_state=0)
        with self.assertRaisesRegex(ValueError, "minimum of 2"):
            clf.fit(np.zeros((1, 2)))

    def test_legacy_v369_attribute_layout_fallback(self):
        # Models pickled on <= v3.6.9 lack random_state_ and n_bins_, and
        # store resolved values on random_state and n_bins instead.
        # Data and detectors are those of the clone test: the scores depend
        # on the generator state, so a wrong fallback changes them.
        X = np.random.RandomState(1).randn(300, 8)
        clf = LSCP(detector_list=_six_lof_detectors(),
                   n_bins=10, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X)
        # the twin keeps the new layout and the same generator state
        twin = copy.deepcopy(clf)
        clf.random_state = clf.random_state_
        clf.n_bins = clf.n_bins_
        del clf.random_state_
        del clf.n_bins_

        scores = clf.decision_function(X)
        assert scores.shape == (X.shape[0],)
        assert np.isfinite(scores).all()
        assert_allclose(scores, twin.decision_function(X))


class TestLSCPBehaviorUnchanged(unittest.TestCase):
    """The clamp semantics and scores must not change for untouched paths."""

    def setUp(self):
        rng = np.random.RandomState(42)
        self.X = np.vstack([rng.rand(60, 6), rng.rand(6, 6) + 8.0])

    def test_scores_unchanged_when_no_clamp(self):
        # n_bins <= n_clf: the fitted attribute equals the parameter, so
        # scores match fixed reference values.
        dets = [LOF(n_neighbors=k) for k in (5, 10, 15, 20)]
        clf = LSCP(detector_list=dets, n_bins=4, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(self.X)
        assert clf.n_bins_ == 4
        idx = [0, 1, 2, 60, 63, 65]
        expected = [-0.320606, 0.48373, -0.297334, 2.728658, 2.731513,
                    2.74689]
        assert_allclose(clf.decision_scores_[idx], expected,
                        rtol=1e-5, atol=1e-6)

    def test_no_clamp_means_no_warning(self):
        # n_bins <= n_clf takes the else branch: fitted attribute equals the
        # parameter and the reduction warning never fires.
        clf = LSCP(detector_list=_two_lof_detectors(), n_bins=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.fit(self.X)
        reduction = [w for w in caught
                     if "reducing n_bins to n_clf" in str(w.message)]
        assert len(reduction) == 0
        assert clf.n_bins_ == 2


def suite():
    return unittest.TestLoader().loadTestsFromModule(
        __import__(__name__, fromlist=['_x']))


if __name__ == '__main__':
    unittest.main()
