# -*- coding: utf-8 -*-
"""Deep One-Class Classification for outlier detection
"""
# Author: Rafal Bodziony <bodziony.rafal@gmail.com> for the TensorFlow version
# Author: Yuehan Qin <yuehanqi@usc.edu> for the PyTorch version
# License: BSD 2 clause


import copy
import numbers
import warnings

import numpy as np

try:
    import torch
except ImportError:
    print('please install torch first')

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_array
from sklearn.utils import check_random_state
from torch.utils.data import DataLoader, TensorDataset

from .base import BaseDetector
from ..utils.torch_utility import get_activation_by_name
from ..utils.utility import check_parameter

optimizer_dict = {
    'sgd': optim.SGD,
    'adam': optim.Adam,
    'rmsprop': optim.RMSprop,
    'adagrad': optim.Adagrad,
    'adadelta': optim.Adadelta,
    'adamw': optim.AdamW,
    'nadam': optim.NAdam,
    'sparseadam': optim.SparseAdam,
    'asgd': optim.ASGD,
    'lbfgs': optim.LBFGS
}


class InnerDeepSVDD(nn.Module):
    """Inner class for DeepSVDD model.

    Parameters
    ----------
    n_features:
        Number of features in the input data.

    use_ae: bool, optional (default=False)
        The AutoEncoder type of DeepSVDD it reverse neurons from hidden_neurons
        if set to True.

    hidden_neurons : list, optional (default=[64, 32])
        The number of neurons per hidden layers. if use_ae is True, neurons
        will be reversed eg. [64, 32] -> [64, 32, 32, 64, n_features]

    hidden_activation : str, optional (default='relu')
        Activation function to use for hidden layers.
        All hidden layers are forced to use the same type of activation.

    output_activation : str, optional (default='sigmoid')
        Activation function to use for output layer.

    dropout_rate : float in (0., 1), optional (default=0.2)
        The dropout to be used across all layers.

    l2_regularizer : float in (0., 1), optional (default=0.5e-6)
        Weight decay passed to the optimizer (L2 regularization on the
        network weights). The default matches the reference Deep SVDD
        implementation; larger values push the weights toward zero and can
        collapse the hypersphere.
    """

    def __init__(self, n_features, use_ae,
                 hidden_neurons, hidden_activation,
                 output_activation,
                 dropout_rate, l2_regularizer):
        super(InnerDeepSVDD, self).__init__()
        self.n_features = n_features
        self.use_ae = use_ae
        self.hidden_neurons = hidden_neurons or [64, 32]
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.dropout_rate = dropout_rate
        self.l2_regularizer = l2_regularizer
        self.model = self._build_model()

    def _init_c(self, X_norm, eps=0.1):
        # The center must live in the same representation space used by the
        # loss. In particular, include the activation after ``net_output``.
        self.eval()
        with torch.no_grad():
            self.c = torch.mean(self.model(X_norm), dim=0)
        self.c[(torch.abs(self.c) < eps) & (self.c < 0)] = -eps
        self.c[(torch.abs(self.c) < eps) & (self.c > 0)] = eps
        return self.c

    def _build_model(self):
        layers = nn.Sequential()
        layers.add_module('input_layer',
                          nn.Linear(self.n_features, self.hidden_neurons[0],
                                    bias=False))
        layers.add_module('hidden_activation_e0',
                          get_activation_by_name(self.hidden_activation))
        for i in range(1, len(self.hidden_neurons) - 1):
            layers.add_module(f'hidden_layer_e{i}',
                              nn.Linear(self.hidden_neurons[i - 1],
                                        self.hidden_neurons[i], bias=False))
            layers.add_module(f'hidden_activation_e{i}',
                              get_activation_by_name(self.hidden_activation))
            layers.add_module(f'hidden_dropout_e{i}',
                              nn.Dropout(self.dropout_rate))
        layers.add_module(f'net_output', nn.Linear(self.hidden_neurons[-2],
                                                   self.hidden_neurons[-1],
                                                   bias=False))
        layers.add_module(f'hidden_activation_e{len(self.hidden_neurons)}',
                          get_activation_by_name(self.hidden_activation))

        if self.use_ae:
            for j in range(len(self.hidden_neurons) - 1, 0, -1):
                layers.add_module(f'hidden_layer_d{j}',
                                  nn.Linear(self.hidden_neurons[j],
                                            self.hidden_neurons[j - 1],
                                            bias=False))
                layers.add_module(f'hidden_activation_d{j}',
                                  get_activation_by_name(
                                      self.hidden_activation))
                layers.add_module(f'hidden_dropout_d{j}',
                                  nn.Dropout(self.dropout_rate))
            layers.add_module(f'output_layer',
                              nn.Linear(self.hidden_neurons[0],
                                        self.n_features, bias=False))
            layers.add_module(f'output_activation',
                              get_activation_by_name(self.output_activation))
        return layers

    def forward(self, x):
        return self.model(x)


class DeepSVDD(BaseDetector):
    """Deep One-Class Classifier with AutoEncoder (AE) is a type of neural
        networks for learning useful data representations in an unsupervised way.
        DeepSVDD trains a neural network while minimizing the volume of a
        hypersphere that encloses the network representations of the data,
        forcing the network to extract the common factors of variation.
        Similar to PCA, DeepSVDD could be used to detect outlying objects in the
        data by calculating the distance from center
        See :cite:`ruff2018deepsvdd` for details.

        This one-class objective works best when the fitting samples are
        predominantly normal; PyOD fits it unsupervised on contaminated data,
        so accuracy can trail a clean one-class setup. With ``use_ae=True``
        the hypersphere distance and the anomaly scores are computed from the
        decoder reconstructions; the encoder's latent layer remains an
        intermediate activation.

        Parameters
        ----------
        n_features: int, 
            Number of features in the input data.

        c: float, numpy array, or torch tensor, optional (default=None)
            Hypersphere center, kept as configuration and never overwritten by
            ``fit``. When None (the default) the center is initialized from the
            first forward pass of the freshly built network; set
            ``random_state`` for repeatable results. A scalar is expanded to
            the network output width; a vector must match that width, which is
            ``hidden_neurons[-1]`` normally and ``n_features`` when
            ``use_ae=True``. The value must be finite and not all zeros: an
            all-zero center is the trivial solution of the Deep SVDD objective
            for a bias-free network and collapses the hypersphere. The fitted
            center is exposed as ``c_``.

        use_ae: bool, optional (default=False)
            The AutoEncoder type of DeepSVDD it reverse neurons from hidden_neurons
            if set to True.

        hidden_neurons : list, optional (default=[64, 32])
            The number of neurons per hidden layers. if use_ae is True, neurons
            will be reversed eg. [64, 32] -> [64, 32, 32, 64, n_features]

        hidden_activation : str, optional (default='relu')
            Activation function to use for hidden layers.
            All hidden layers are forced to use the same type of activation.
            See https://keras.io/activations/

        output_activation : str, optional (default='sigmoid')
            Activation function to use for output layer.
            See https://keras.io/activations/

        optimizer : str, optional (default='adam')
            String (name of optimizer) or optimizer instance.
            See https://keras.io/optimizers/

        learning_rate : float, optional (default=1e-4)
            Learning rate used by the optimizer.

        epochs : int, optional (default=100)
            Number of epochs to train the model.

        batch_size : int, optional (default=32)
            Number of samples per gradient update.

        dropout_rate : float in (0., 1), optional (default=0.2)
            The dropout to be used across all layers.

        l2_regularizer : float in (0., 1), optional (default=0.5e-6)
            Weight decay passed to the optimizer (L2 regularization on the
            network weights). The default matches the reference Deep SVDD
            implementation; larger values push the weights toward zero and
            can collapse the hypersphere.

        validation_size : float in (0., 1), optional (default=0.1)
            Not used. DeepSVDD trains on all of ``X``; the parameter is left
            over from the Keras version. It is deprecated since 3.6.8 and
            will be removed in a future release.

        preprocessing : bool, optional (default=True)
            If True, apply standardization on the data.

        verbose : int, optional (default=1)
            Verbosity mode.

        random_state : random_state: int, RandomState instance or None, optional
            (default=None)
            Seeds torch at the start of each ``fit``. If int, it is the
            torch seed; if a RandomState instance, a seed is drawn from it;
            if None, torch is not seeded.

        contamination : float in (0., 0.5), optional (default=0.1)
            The amount of contamination of the data set, i.e.
            the proportion of outliers in the data set. When fitting this is used
            to define the threshold on the decision function.

        Attributes
        ----------
        history_ : dict
            Training history containing 'loss', with one value per training
            epoch. Each value is the sum of the mini-batch losses in that
            epoch (the same quantity the verbose log prints), so its scale
            grows with the number of mini-batches. Reset on every call to
            fit.

        decision_scores_ : numpy array of shape (n_samples,)
            The outlier scores of the training data.
            The higher, the more abnormal. Outliers tend to have higher
            scores. This value is available once the detector is
            fitted.

        threshold_ : float
            The threshold is based on ``contamination``. It is the
            ``n_samples * contamination`` most abnormal samples in
            ``decision_scores_``. The threshold is calculated for generating
            binary outlier labels.

        labels_ : numpy array of shape (n_samples,)
            The binary labels of the training data. 0 stands for inliers
            and 1 for outliers/anomalies. It is generated by applying
            ``threshold_`` on ``decision_scores_``.

        c_ : torch tensor of shape (output_width,)
            The fitted hypersphere center actually used by the training
            objective and by ``decision_function``. Either the center
            initialized from the data (when ``c`` is None) or a validated
            copy of the user-supplied ``c``.
        """

    def __init__(self, n_features, c=None, use_ae=False, hidden_neurons=None,
                 hidden_activation='relu',
                 output_activation='sigmoid', optimizer='adam', epochs=100,
                 batch_size=32,
                 dropout_rate=0.2, l2_regularizer=0.5e-6,
                 validation_size=0.1,
                 preprocessing=True,
                 verbose=1, random_state=None, contamination=0.1,
                 learning_rate=1e-4):
        super(DeepSVDD, self).__init__(contamination=contamination)

        self.n_features = n_features
        self.c = c
        self.use_ae = use_ae
        self.hidden_neurons = hidden_neurons or [64, 32]
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout_rate = dropout_rate
        self.l2_regularizer = l2_regularizer
        self.validation_size = validation_size
        self.preprocessing = preprocessing
        self.verbose = verbose
        self.random_state = random_state
        self.model_ = None
        self.best_model_dict = None

        check_parameter(dropout_rate, 0, 1, param_name='dropout_rate',
                        include_left=True)

    def fit(self, X, y=None):
        """Fit detector. y is ignored in unsupervised methods.

        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            The input samples.

        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        # validate inputs X and y (optional)
        X = check_array(X)
        self._set_n_classes(y)
        self.history_ = {'loss': []}

        if self.validation_size != 0.1:
            warnings.warn(
                'validation_size is not used: DeepSVDD trains on all of X. '
                'It is deprecated since 3.6.8 and will be removed in a '
                'future release.', FutureWarning)

        # Seed in fit rather than __init__ so that a refit repeats the run,
        # and accept a RandomState, which torch.manual_seed rejects.
        if self.random_state is not None:
            seed = self.random_state
            if not isinstance(seed, numbers.Integral):
                seed = check_random_state(seed).randint(
                    np.iinfo(np.int32).max)
            torch.manual_seed(int(seed))

        # Verify and construct the hidden units
        self.n_samples_, self.n_features_ = X.shape[0], X.shape[1]

        # Standardize data for better performance
        if self.preprocessing:
            self.scaler_ = StandardScaler()
            X_norm = self.scaler_.fit_transform(X)
        else:
            X_norm = np.copy(X)

        # Validate and complete the number of hidden neurons
        if np.min(self.hidden_neurons) > self.n_features_ and self.use_ae:
            raise ValueError("The number of neurons should not exceed "
                             "the number of features")

        # Build DeepSVDD model & fit with X
        self.model_ = InnerDeepSVDD(self.n_features, use_ae=self.use_ae,
                                    hidden_neurons=self.hidden_neurons,
                                    hidden_activation=self.hidden_activation,
                                    output_activation=self.output_activation,
                                    dropout_rate=self.dropout_rate,
                                    l2_regularizer=self.l2_regularizer)
        X_norm = torch.tensor(X_norm, dtype=torch.float32)
        # ``c`` is a constructor parameter and must stay untouched so that
        # get_params/clone round-trip and a refit re-initializes the center
        # for the freshly built network. The fitted center lives in ``c_``.
        if self.c is None:
            center = self.model_._init_c(X_norm)
        else:
            center = torch.as_tensor(self.c, dtype=X_norm.dtype,
                                     device=X_norm.device)

        # The center must match the width of whatever ``forward()`` returns:
        # the decoder reconstruction under use_ae, else the final embedding.
        output_width = (self.n_features if self.use_ae
                        else self.hidden_neurons[-1])
        if center.ndim == 0:
            center = center.repeat(output_width)
        elif center.ndim != 1 or center.numel() != output_width:
            raise ValueError(
                f'DeepSVDD: c must be a scalar or a vector of length '
                f'{output_width}, got shape {tuple(center.shape)}.')
        if not torch.isfinite(center).all():
            raise ValueError('DeepSVDD: c must contain only finite values.')
        if not torch.any(center != 0):
            # An all-zero center is the trivial solution of the Deep SVDD
            # objective for a bias-free network (Ruff et al., ICML 2018,
            # Proposition 1): all-zero weights map every input to it, so
            # training would converge to a collapsed hypersphere.
            raise ValueError(
                'DeepSVDD: the hypersphere center is all zeros, which makes '
                'the trivial all-zero-weights solution optimal and collapses '
                'the hypersphere. Pass c=None to initialize the center from '
                'the data, or supply a non-zero center.')
        # clone() so a mutable user-supplied array/tensor cannot alias (and
        # later mutate) the fitted center.
        self.c_ = center.detach().clone()

        dataset = TensorDataset(X_norm, X_norm)
        dataloader = DataLoader(dataset, batch_size=self.batch_size,
                                shuffle=True)

        best_loss = float('inf')
        best_model_dict = None

        optimizer = optimizer_dict[self.optimizer](
            self.model_.parameters(), lr=self.learning_rate,
            weight_decay=self.l2_regularizer)
        for epoch in range(self.epochs):
            self.model_.train()
            epoch_loss = 0
            for batch_x, _ in dataloader:
                optimizer.zero_grad()
                outputs = self.model_(batch_x)
                dist = torch.sum((outputs - self.c_) ** 2, dim=-1)
                # L2 regularization term, recomputed every step so that it
                # is part of the current batch's computation graph
                w_d = 1e-6 * sum(
                    [torch.linalg.norm(w) for w in self.model_.parameters()])
                if self.use_ae:
                    loss = torch.mean(dist) + w_d + torch.mean(
                        torch.square(outputs - batch_x))
                else:
                    loss = torch.mean(dist) + w_d

                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            self.history_['loss'].append(epoch_loss)
            # keep the best performing model across epochs (epoch_loss is the
            # accumulated loss over the whole epoch, so this must run after
            # the batch loop, not inside it)
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                # state_dict() returns references to the live parameters, so
                # a later optimizer.step() would mutate this snapshot in
                # place and leave the final weights here instead of the best
                # ones. Copy it.
                best_model_dict = copy.deepcopy(self.model_.state_dict())
            if self.verbose >= 1:
                print(f"Epoch {epoch + 1}/{self.epochs}, Loss: {epoch_loss}")
        self.best_model_dict = best_model_dict
        if self.best_model_dict is not None:
            self.model_.load_state_dict(self.best_model_dict)

        scores = self.decision_function(X)
        if not np.isfinite(scores).all():
            raise ValueError(
                'DeepSVDD: the anomaly scores contain NaN or infinite values. '
                'Training may have diverged, or the squared distances may '
                'have overflowed in float32. Check X and c for extreme '
                'values, or try preprocessing=True or a lower learning_rate.')
        self.decision_scores_ = scores
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        """Predict raw anomaly score of X using the fitted detector.

        The anomaly score of an input sample is computed based on different
        detector algorithms. For consistency, outliers are assigned with
        larger anomaly scores.

        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            The training input samples. Sparse matrices are accepted only
            if they are supported by the base estimator.

        Returns
        -------
        anomaly_scores : numpy array of shape (n_samples,)
            The anomaly score of the input samples.
        """
        # check_is_fitted(self, ['model_', 'history_'])
        X = check_array(X)

        if self.preprocessing:
            X_norm = self.scaler_.transform(X)
        else:
            X_norm = np.copy(X)
        X_norm = torch.tensor(X_norm, dtype=torch.float32)
        self.model_.eval()
        with torch.no_grad():
            outputs = self.model_(X_norm)
            dist = torch.sum((outputs - self.c_) ** 2, dim=-1)
        anomaly_scores = dist.numpy()
        return anomaly_scores
