Layer 1: Time Series Anomaly Detection
========================================

PyOD ships 5 stable time series detectors plus 2 experimental (``SAND``, ``AnomalyTransformer``), all using the same ``fit``/``predict``/``decision_function`` API. The stable five are what ``ADEngine.list_detectors(data_type='time_series')`` returns; the experimental pair is available by class import but not routed by ADEngine yet. Rankings from `TSB-AD benchmark <https://github.com/TheDatumOrg/TSB-AD>`_ :cite:`a-liu2024tsb` (NeurIPS 2024, 1,070 datasets, 40 algorithms).

**Input format**: numpy array of shape ``(n_timestamps,)`` for univariate or ``(n_timestamps, n_channels)`` for multivariate.

**Output**: ``decision_scores_`` of shape ``(n_timestamps,)``.

.. code-block:: python

    from pyod.models.ts_kshape import KShape
    clf = KShape(window_size=20)
    clf.fit(X_train)
    scores = clf.decision_scores_

----

Detectors
---------

.. list-table::
   :widths: 16 52 8 24
   :header-rows: 1

   * - Type
     - Detector
     - Year
     - Ref
   * - Windowed
     - `TimeSeriesOD <https://github.com/yzhao062/pyod/blob/development/examples/ts_od_example.py>`__: any PyOD detector on sliding windows
     - 2026
     -
   * - Subsequence
     - `MatrixProfile <https://github.com/yzhao062/pyod/blob/development/examples/ts_matrix_profile_example.py>`__: STOMP, transductive
     - 2016
     - Yeh et al.
   * - Frequency
     - `SpectralResidual <https://github.com/yzhao062/pyod/blob/development/examples/ts_spectral_residual_example.py>`__: FFT saliency
     - 2019
     - Ren et al.
   * - Clustering
     - `KShape <https://github.com/yzhao062/pyod/blob/development/examples/ts_kshape_example.py>`__: shape-based, #2 TSB-AD overall
     - 2015
     - Paparrizos et al.
   * - Streaming
     - `SAND <https://github.com/yzhao062/pyod/blob/development/examples/ts_sand_example.py>`__: drift adaptation
     - 2021
     - Boniol et al.
   * - Deep Learning
     - LSTMAD: LSTM prediction + Mahalanobis
     - 2015
     - Malhotra et al.
   * - Deep Learning
     - AnomalyTransformer: attention discrepancy
     - 2022
     - Xu et al.

----

Transductive vs Inductive
--------------------------

Most time series detectors support both ``fit()`` and ``decision_function(X_test)``. One exception:

* ``MatrixProfile`` is **transductive**: use ``decision_scores_`` after ``fit()``, no out-of-sample ``predict()``.


Frozen time-series embeddings
-----------------------------

``TimeSeriesEmbeddingOD`` applies the existing ``EmbeddingOD`` pipeline to
sliding windows, then averages overlapping window scores at each timestamp.
The built-in backend uses frozen Chronos T5 encoder states. It does not train
or sample forecasts from the foundation model.

Install with ``pip install 'pyod[ts-embedding]'``. The built-in Chronos backend
also follows the Python version requirements of ``chronos-forecasting``.

.. code-block:: python

    import numpy as np
    from pyod.models.ts_embedding import TimeSeriesEmbeddingOD

    rng = np.random.default_rng(42)
    train = rng.normal(size=(200, 2))  # time, channels
    test = rng.normal(size=(100, 2))
    detector = TimeSeriesEmbeddingOD(
        encoder="amazon/chronos-t5-tiny", window_size=32,
        detector="IForest", random_state=42,
    ).fit(train)
    scores = detector.decision_function(test)  # shape (100,)
    labels = detector.predict(test)

Each call constructs windows from that input series only. Split data
chronologically before calling ``fit`` and ``decision_function``. PCA,
standardization and the classical detector are fitted on training embeddings
only. A checkpoint is downloaded on first use; use a local Chronos T5
checkpoint directory for offline inference.

This is **offline** scoring. A score may use later observations within the
same test series, because a window contributes to every timestamp it covers.
Do not treat this as a causal or streaming alarm. Overlap averaging smooths
and can spread anomaly scores across segment boundaries.

Inputs must be finite, regularly sampled, and have the same channels at
training and inference. Short series and windows longer than the encoder's
context limit are rejected. Missing observations must be handled before
calling the detector. Chronos scales each context internally; absolute-level
anomalies may require an additional detector on the original values.

Other encoders can be supplied through a ``BaseEncoder`` or callable accepting
``(n_windows, n_channels, window_size)`` and returning a 2D feature matrix.
Only Chronos T5 checkpoints are supported by the built-in adapter. To choose
a device explicitly, pass a configured ``ChronosEncoder(model_name, device)``.

For an executable three-seed comparison with a raw-window Isolation Forest,
run ``python examples/ts_embedding_example.py --model MODEL_OR_LOCAL_PATH``.
The example reports ROC AUC, average precision and fit/scoring latency without
point adjustment. It uses a synthetic frequency-change dataset and does not
establish real-world accuracy or production readiness.

For a real-data comparison, the example also accepts ``--nab-csv PATH`` and
``--nab-labels PATH`` for NAB's ``realKnownCause/ambient_temperature_system_failure.csv``
and ``labels/combined_windows.json``. It fits the first chronological quarter,
requires that prefix to contain no labeled anomalies, and scores the rest.
Hourly gaps are forward-filled separately within each split, using only past
values; only originally observed test timestamps enter the metrics. The
benchmark uses labels for evaluation and a training-prefix check, never to
fit the detector.
