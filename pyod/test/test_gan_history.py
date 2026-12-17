import numpy as np
import pytest

from pyod.models.alad import ALAD
from pyod.models.anogan import AnoGAN
from pyod.models.mo_gaal import MO_GAAL
from pyod.models.so_gaal import SO_GAAL
from pyod.models.so_gaal_new import SO_GAAL as SO_GAAL_NEW


@pytest.mark.parametrize(
    "factory, expected_length",
    [
        (lambda: ALAD(epochs=2, batch_size=8), 2),
        (lambda: AnoGAN(epochs=2, epochs_query=1, batch_size=8), 8),
        (lambda: MO_GAAL(k=2, stop_epochs=1), 3),
        (lambda: SO_GAAL(stop_epochs=1), 3),
    ],
)
def test_gan_history_refit(factory, expected_length):
    X = np.random.RandomState(42).normal(size=(32, 2))
    clf = factory()

    assert not hasattr(clf, "history_")

    clf.fit(X)

    first_history = clf.history_
    # A plain dict: a missing key raises instead of being inserted.
    assert type(first_history) is dict
    with pytest.raises(KeyError):
        first_history["loss"]
    original_values = {
        key: list(values)
        for key, values in first_history.items()
    }

    for key in ("generator_loss", "discriminator_loss"):
        assert key in first_history

    for values in first_history.values():
        assert len(values) == expected_length
        assert np.isfinite(values).all()

    if isinstance(clf, MO_GAAL):
        expected = np.mean(
            [
                clf.history_[f"sub_generator{i}_loss"]
                for i in range(clf.k)
            ],
            axis=0,
        )
        np.testing.assert_allclose(
            clf.history_["generator_loss"], expected
        )

    clf.fit(X)

    assert clf.history_ is not first_history

    for key, values in clf.history_.items():
        assert len(values) == expected_length
        assert np.isfinite(values).all()

    # Refitting must not alter the previous history.
    assert first_history == original_values


def test_so_gaal_new_history_refit():
    X = np.random.RandomState(42).normal(size=(32, 2))
    clf = SO_GAAL_NEW(epoch_num=2, verbose=0)

    assert not hasattr(clf, "history_")

    clf.fit(X)
    first_history = clf.history_

    losses = np.asarray(first_history["loss"])
    assert losses.shape == (2, 2)
    assert np.isfinite(losses).all()

    clf.fit(X)

    assert clf.history_ is not first_history

    losses = np.asarray(clf.history_["loss"])
    assert losses.shape == (2, 2)
    assert np.isfinite(losses).all()
