# -*- coding: utf-8 -*-
"""Frozen Chronos T5 embeddings for time-series windows."""
# License: BSD 2 clause

from numbers import Integral

import numpy as np

from . import BaseEncoder


class ChronosEncoder(BaseEncoder):
    """Mean-pool frozen Chronos T5 encoder states independently per channel.

    Parameters
    ----------
    model_name : str, optional (default='amazon/chronos-t5-tiny')
        Chronos T5 checkpoint ID or local directory. Chronos Bolt/2 checkpoints
        are not supported by this adapter. Use a custom BaseEncoder for other
        foundation-model APIs.
    device : str, optional (default='cpu')
        Torch device passed to Chronos during lazy model loading.

    Notes
    -----
    ``encode`` expects finite windows shaped (n_windows, n_channels, n_steps).
    It returns (n_windows, n_channels * hidden_size), concatenating channels in
    input order. Mean pooling includes the EOS state when the tokenizer adds
    it. Chronos scales each context internally; embeddings may consequently
    be insensitive to absolute amplitude. No forecasting samples are drawn.
    """

    def __init__(self, model_name='amazon/chronos-t5-tiny', device='cpu'):
        self.model_name = model_name
        self.device = device

    def _load_pipeline(self):
        if not hasattr(self, 'pipeline_'):
            try:
                import torch
                from chronos import ChronosPipeline
            except ImportError as error:
                raise ImportError(
                    'ChronosEncoder requires pip install pyod[ts-embedding]'
                ) from error
            pipeline = ChronosPipeline.from_pretrained(
                self.model_name, device_map=self.device,
                torch_dtype=torch.float32)
            if pipeline.model.config.model_type != 'seq2seq':
                raise ValueError('ChronosEncoder requires a Chronos T5 checkpoint')
            pipeline.model.model.eval()
            pipeline.model.model.requires_grad_(False)
            self.pipeline_ = pipeline
        return self.pipeline_

    def encode(self, X, batch_size=32, show_progress=True):
        """Encode window/channel pairs in batches, without gradient tracking."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral):
            raise TypeError('batch_size must be a positive integer')
        if batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        X = np.asarray(X)
        if X.ndim != 3 or any(size == 0 for size in X.shape):
            raise ValueError('Expected nonempty (n_windows, n_channels, n_steps) input')
        pipeline = self._load_pipeline()
        n_windows, n_channels, n_steps = X.shape
        if n_steps > pipeline.model.config.context_length:
            raise ValueError(
                'window_size=%d exceeds the Chronos context length %d; '
                'reduce window_size to avoid silent truncation'
                % (n_steps, pipeline.model.config.context_length))

        import torch
        parts = []
        # Gather only each batch. Reshaping the full strided input would copy
        # all overlapping windows before any inference could start.
        for start in range(0, n_windows * n_channels, batch_size):
            indices = np.arange(start, min(start + batch_size,
                                           n_windows * n_channels))
            batch = X[indices // n_channels, indices % n_channels]
            if not np.isfinite(batch).all():
                raise ValueError('Time-series windows must contain only finite values')
            tensor = torch.tensor(batch, dtype=torch.float32)
            if not torch.isfinite(tensor).all():
                raise ValueError('Window values exceed the float32 range')
            with torch.inference_mode():
                embeddings, _ = pipeline.embed(tensor)
                pooled = embeddings.float().mean(dim=1).cpu().numpy()
            parts.append(pooled)
        embeddings = np.concatenate(parts, axis=0).reshape(n_windows, -1)
        return self._validate_output(embeddings, n_samples=n_windows)
