# -*- coding: utf-8 -*-
"""Offline time-series anomaly detection with frozen encoder embeddings."""
# License: BSD 2 clause

from numbers import Integral

import numpy as np
from sklearn.utils.validation import check_array, check_is_fitted

from .base import BaseDetector
from .embedding import EmbeddingOD
from ._ts_utils import map_scores_to_timestamps, validate_ts_input
from ..utils.encoders import resolve_encoder


class TimeSeriesEmbeddingOD(BaseDetector):
    """Apply an embedding detector to overlapping time-series windows.

    Training and inference each construct windows from their own input series.
    Preprocessing and the inner detector are fitted on training windows only.
    Window scores are averaged over the timestamps they cover, following the
    offline time-series convention. A timestamp's score can therefore use later
    observations in the same input series. This is not a streaming detector.

    Parameters
    ----------
    encoder : str, BaseEncoder or callable, optional
        Default is 'amazon/chronos-t5-tiny'. A string selects a Chronos T5
        checkpoint or local path. Other foundation models can be supplied as a
        BaseEncoder or callable taking windows of shape
        (n_windows, n_channels, window_size) and returning a 2D embedding array.
        The built-in backend requires ``pip install pyod[ts-embedding]``.
    detector : str or BaseDetector, optional (default='IForest')
        Detector used by EmbeddingOD on the window embeddings.
    window_size : int, optional (default=64)
        Number of observations per window. Windows advance by one timestamp.
        Each input series must contain at least this many timestamps.
    batch_size : int, optional (default=32)
        Encoding batch size. The Chronos backend batches window/channel pairs.
    contamination : float, optional (default=0.1)
        Expected fraction of anomalous timestamps, used for threshold selection.
    standardize : bool, optional (default=True)
        Standardize embeddings using training-window statistics.
    reduce_dim : int or None, optional (default=None)
        Optional training-fitted PCA dimension, passed to EmbeddingOD.
    random_state : int or None, optional (default=None)
        Seed for the inner detector and optional PCA.

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_timestamps,)
        Training scores, with larger values indicating greater abnormality.
    threshold_ : float
        Threshold computed from training timestamp scores.
    labels_ : ndarray of shape (n_timestamps,)
        Training labels, 0 for inliers and 1 for outliers.
    embedding_detector_ : EmbeddingOD
        Fitted window-embedding pipeline, including encoder and preprocessing.
    n_channels_ : int
        Number of fitted channels.

    Notes
    -----
    Requires NumPy >= 1.20 for a sliding-window view. The view avoids allocating
    a full copy of overlapping raw windows. Embeddings are still retained for
    fitting the classical detector. Split series before fitting/scoring; do not
    randomly split overlapping windows between training and evaluation.
    """

    def __init__(self, encoder='amazon/chronos-t5-tiny', detector='IForest',
                 window_size=64, batch_size=32, contamination=0.1,
                 standardize=True, reduce_dim=None, random_state=None):
        super(TimeSeriesEmbeddingOD, self).__init__(contamination=contamination)
        self.encoder = encoder
        self.detector = detector
        self.window_size = window_size
        self.batch_size = batch_size
        self.standardize = standardize
        self.reduce_dim = reduce_dim
        self.random_state = random_state

    def _windows(self, X):
        return np.lib.stride_tricks.sliding_window_view(
            X, self.window_size, axis=0)

    def _validate_series(self, X):
        for name in ('window_size', 'batch_size'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError('%s must be a positive integer' % name)
            if value < 1:
                raise ValueError('%s must be a positive integer' % name)
        if np.iscomplexobj(X):
            raise ValueError('Complex time series are not supported')
        X = check_array(validate_ts_input(X), dtype=np.float64)
        if len(X) < self.window_size:
            raise ValueError('Input length must be at least window_size=%d'
                             % self.window_size)
        return X

    def _timestamp_scores(self, window_scores, n_timestamps):
        scores, _ = map_scores_to_timestamps(
            window_scores, self.window_size, 1, n_timestamps,
            aggregation='mean')
        return scores

    def fit(self, X, y=None):
        """Fit the frozen-encoder pipeline on a training series.

        Parameters
        ----------
        X : array-like of shape (n_timestamps,) or (n_timestamps, n_channels)
            Finite, regularly sampled observations in chronological order.
        y : Ignored
            Not used for fitting, present for API consistency.

        Returns
        -------
        self : object
            Fitted detector.
        """
        X = self._validate_series(X)
        if isinstance(self.encoder, str):
            from ..utils.encoders.chronos import ChronosEncoder
            encoder = ChronosEncoder(self.encoder)
        else:
            encoder = resolve_encoder(self.encoder)
        self.embedding_detector_ = EmbeddingOD(
            encoder=encoder, detector=self.detector,
            contamination=self.contamination, batch_size=self.batch_size,
            standardize=self.standardize, reduce_dim=self.reduce_dim,
            random_state=self.random_state)
        self.embedding_detector_.fit(self._windows(X))
        self.n_channels_ = X.shape[1]
        self.decision_scores_ = self._timestamp_scores(
            self.embedding_detector_.decision_scores_, len(X))
        self._set_n_classes(y)
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        """Score a separate input series without refitting preprocessing.

        Parameters
        ----------
        X : array-like of shape (n_timestamps,) or (n_timestamps, n_channels)
            Finite observations with the training channel count and at least
            ``window_size`` timestamps. Windows do not cross call boundaries.

        Returns
        -------
        scores : ndarray of shape (n_timestamps,)
            Overlap-averaged anomaly scores; larger values are more abnormal.
        """
        check_is_fitted(self, ['embedding_detector_', 'n_channels_',
                              'decision_scores_'])
        X = self._validate_series(X)
        if X.shape[1] != self.n_channels_:
            raise ValueError('Expected %d channels, got %d'
                             % (self.n_channels_, X.shape[1]))
        scores = self.embedding_detector_.decision_function(self._windows(X))
        return self._timestamp_scores(scores, len(X))
