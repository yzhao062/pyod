# -*- coding: utf-8 -*-
"""Check history_ of the torch detectors outside BaseDeepLearningDetector.

The base class and the GAN detectors are covered in test_base_dl.py and
test_gan_history.py. Here each detector must record one finite value per
epoch and start a fresh history on every call to fit.
"""

import numpy as np
import pytest

from pyod.models.ae1svm import AE1SVM
from pyod.models.deep_sad import DeepSAD
from pyod.models.deep_svdd import DeepSVDD
from pyod.models.devnet import DevNet
from pyod.models.lunar import LUNAR
from pyod.models.ts_anomaly_transformer import AnomalyTransformer
from pyod.models.ts_lstm import LSTMAD

_X = np.random.RandomState(0).normal(size=(100, 3))
_Y = np.zeros(100, dtype=int)
_Y[:10] = 1
_TS = np.random.RandomState(0).normal(size=(120, 2))


@pytest.mark.parametrize(
    "factory, fit_args",
    [
        (lambda: AE1SVM(epochs=2), (_X,)),
        (lambda: DeepSAD(n_features=3, epochs=2, verbose=0), (_X, _Y)),
        (lambda: DeepSVDD(n_features=3, epochs=2, verbose=0), (_X,)),
        (lambda: DevNet(epochs=2, batch_size=32), (_X, _Y)),
        (lambda: LUNAR(n_epochs=2, verbose=0), (_X,)),
        (lambda: LSTMAD(window_size=10, epochs=2), (_TS,)),
        (lambda: AnomalyTransformer(window_size=20, d_model=16, n_heads=2,
                                    n_layers=1, epochs=2), (_TS,)),
    ],
)
def test_history_reset_on_refit(factory, fit_args):
    clf = factory()
    assert not hasattr(clf, "history_")

    clf.fit(*fit_args)
    first_history = clf.history_
    first_loss = list(first_history["loss"])
    assert len(first_loss) == 2
    assert np.isfinite(first_loss).all()

    clf.fit(*fit_args)

    assert clf.history_ is not first_history
    assert len(clf.history_["loss"]) == 2
    assert np.isfinite(clf.history_["loss"]).all()
    # Refitting must not alter the previous history.
    assert first_history["loss"] == first_loss
