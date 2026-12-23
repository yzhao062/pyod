"""Exercise the actual Chronos API using locally initialized tiny T5 weights."""
from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyod.utils.encoders.chronos import ChronosEncoder


@pytest.fixture
def encoder(tmp_path):
    torch = pytest.importorskip('torch')
    chronos = pytest.importorskip('chronos')
    from transformers import T5Config, T5ForConditionalGeneration
    config = T5Config(vocab_size=64, d_model=8, d_kv=4, d_ff=16,
                      num_layers=1, num_decoder_layers=1, num_heads=2,
                      decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
    config.chronos_config = asdict(chronos.ChronosConfig(
        tokenizer_class='MeanScaleUniformBins',
        tokenizer_kwargs={'low_limit': -15.0, 'high_limit': 15.0},
        context_length=16, prediction_length=4, n_tokens=64,
        n_special_tokens=2, pad_token_id=0, eos_token_id=1,
        use_eos_token=True, model_type='seq2seq', num_samples=2,
        temperature=1.0, top_k=0, top_p=1.0))
    with torch.random.fork_rng():
        torch.manual_seed(42)
        T5ForConditionalGeneration(config).save_pretrained(tmp_path)
    return ChronosEncoder(str(tmp_path))


def test_real_encoder_batching_and_pooling(encoder):
    import torch
    X = np.random.default_rng(42).normal(size=(5, 2, 8))
    result = encoder.encode(X, batch_size=3)
    assert result.shape == (5, 16)
    assert np.isfinite(result).all()
    assert_allclose(result, encoder.encode(X, batch_size=1), atol=1e-6)
    direct, _ = encoder.pipeline_.embed(
        torch.tensor(X.reshape(-1, 8), dtype=torch.float32))
    expected = direct.float().mean(dim=1).numpy().reshape(5, -1)
    assert_allclose(result, expected, atol=1e-6)
    with patch.object(encoder.pipeline_, 'embed', wraps=encoder.pipeline_.embed) as embed:
        encoder.encode(X, batch_size=3)
    assert [call.args[0].shape[0] for call in embed.call_args_list] == [3, 3, 3, 1]
    model = encoder.pipeline_.model.model
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert all(parameter.grad is None for parameter in model.parameters())


def test_oversized_context_is_not_silently_truncated(encoder):
    with pytest.raises(ValueError, match='silent truncation'):
        encoder.encode(np.ones((2, 1, 17)))


@pytest.mark.parametrize('shape', [(0, 1, 8), (2, 0, 8), (2, 1, 0), (2, 8)])
def test_invalid_window_shape(encoder, shape):
    with pytest.raises(ValueError, match='n_windows'):
        encoder.encode(np.ones(shape))


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf, 1e100])
def test_invalid_window_values(encoder, value):
    with np.errstate(over='ignore', invalid='ignore'):
        with pytest.raises(ValueError, match='finite|float32'):
            encoder.encode(np.full((2, 1, 8), value))


@pytest.mark.parametrize('batch_size', [0, -1, 1.5, True])
def test_invalid_batch_size(encoder, batch_size):
    with pytest.raises((ValueError, TypeError), match='batch_size'):
        encoder.encode(np.ones((2, 1, 8)), batch_size=batch_size)
