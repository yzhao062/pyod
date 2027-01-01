# -*- coding: utf-8 -*-
"""Base class for deep learning models
"""
# Author: Tiankai Yang <tiankaiy@usc.edu>
# License: BSD 2 clause


import itertools
import os
import pickle
import random
import time
from abc import abstractmethod
from inspect import isfunction

import numpy as np

try:
    import torch
except ImportError:
    print('please install torch first')

import torch
import tqdm
from sklearn.utils import check_array

from .base import BaseDetector
from ..utils.torch_utility import TorchDataset, \
    get_optimizer_by_name, get_criterion_by_name


_ZIP_MAGIC = b'PK\x03\x04'


def _is_zip_archive(path):
    """Return True if ``path`` starts with the zip signature torch.save writes.

    Only the leading magic bytes are checked (not the central directory), so
    a truncated torch archive is still routed to ``torch.load`` and reports
    its own error.  File-like objects are rewound to their original position.
    """
    if hasattr(path, 'read'):
        pos = path.tell()
        try:
            return path.read(len(_ZIP_MAGIC)) == _ZIP_MAGIC
        finally:
            path.seek(pos)
    with open(path, 'rb') as f:
        return f.read(len(_ZIP_MAGIC)) == _ZIP_MAGIC


def _module_attrs(detector):
    """Yield every ``torch.nn.Module`` stored as an attribute of the detector.

    Covers ``self.model`` as well as networks kept under other names, such
    as ``generator`` / ``discriminator`` in SO_GAAL, including
    ``torch.compile`` wrappers (which are themselves ``nn.Module``).
    """
    for value in vars(detector).values():
        if isinstance(value, torch.nn.Module):
            yield value


def _first_tensor_device(detector, state_dict=None):
    """Device of the loaded weights, or None if the detector holds none."""
    if state_dict:
        for value in state_dict.values():
            if isinstance(value, torch.Tensor):
                return value.device
    for module in _module_attrs(detector):
        for tensor in itertools.chain(module.parameters(), module.buffers()):
            return tensor.device
    return None


def _sync_device(detector, map_location, state_dict=None):
    """Make ``detector.device`` agree with where the weights were loaded and
    move every module attribute there.

    ``state_dict`` is the saved ``model`` weights, already remapped by
    ``torch.load``; it takes precedence because ``build_model()`` creates the
    fresh ``model`` on CPU before the weights are copied in.
    """
    if map_location is None and state_dict is None:
        # Nothing was remapped; trust the saved attributes, as before.
        return
    if isinstance(map_location, (str, torch.device)):
        device = torch.device(map_location)
    else:
        device = _first_tensor_device(detector, state_dict)
        if device is None and isinstance(map_location, dict):
            saved = getattr(detector, 'device', None)
            mapped = map_location.get(str(saved)) if saved is not None \
                else None
            device = torch.device(mapped) if mapped is not None else None
    if device is None:
        return
    detector.device = device
    for module in _module_attrs(detector):
        module.to(device)


class BaseDeepLearningDetector(BaseDetector):
    """
    Abstract class for all deep learning models.

    Parameters
    ----------
    contamination : float in (0., 0.5), optional (default=0.1)
        The amount of contamination of the data set,
        i.e. the proportion of outliers in the data set.
        Used when fitting to define the threshold on the decision function.

    preprocessing : bool, optional (default=True)
        If True, apply the preprocessing step before training the model.

    lr : float, optional (default=1e-3)
        The learning rate for the optimizer.

    epoch_num : int, optional (default=10)
        The number of epochs to train the model.

    batch_size : int, optional (default=32)
        The batch size for training the model.

    optimizer_name : str, optional (default='adam')
        The name of optimizer used to train the model.
        Available optimizers: 'adam', 'sgd'.

    loss_func : str, optional (default=None)
        The loss function used to train the model.

    criterion : torch.nn.modules, optional (default=None)
        The (customized) loss class inherited from torch.nn.modules.
        Applicable when loss_func is None.

    criterion_name : str, optional (default='mse')
        The name of the criterion used to train the model.
        Available criteria: 'mse', 'mae', 'bce'(binary classification).
        Applicable when loss_func and criterion are None.

    device : str, optional (default=None)
        The device to use for the model. If None, it will be decided
        automatically. If you want to use MPS, set it to 'mps'.

    random_state : int, optional (default=42)
        The random seed for reproducibility.

    use_compile : bool, optional (default=False)
        Whether to compile the model.
        If True, the model will be compiled before training.
        This is only available for
        PyTorch version >= 2.0.0. and Python < 3.12.

    compile_mode : str, optional (default='default')
        The mode to compile the model.
        Can be either “default”, “reduce-overhead”,
        “max-autotune” or “max-autotune-no-cudagraphs”.
        See https://pytorch.org/docs/stable/generated/torch.compile.html#torch-compile for details.

    verbose : int, optional (default=1)
        Verbosity mode.
        - 0 = silent
        - 1 = progress bar
        - 2 = one line per epoch.

    optimizer_params : dict, optional (default={})
        Additional parameters for the optimizer.
        For example, `optimizer_params={'weight_decay': 1e-4}`.

    criterion_params : dict, optional (default={})
        Additional parameters for the criterion.
        For example, `criterion_params={'reduction': 'sum'}`.

    Attributes
    ----------
    history_ : dict
        Training history containing 'loss', with one entry per epoch.
        Scalar losses are stored as floats, and multiple loss components
        are stored as lists of their mean values across batches.
        The history is reset on every call to fit.
    """

    def __init__(self,
                 contamination=0.1, preprocessing=True,
                 lr=1e-3, epoch_num=10, batch_size=32,
                 optimizer_name='adam',
                 loss_func=None, criterion=None, criterion_name='mse',
                 device=None, random_state=42,
                 use_compile=False, compile_mode='default',
                 verbose=1,
                 optimizer_params: dict = {},
                 criterion_params: dict = {}):
        super(BaseDeepLearningDetector, self).__init__(
            contamination=contamination)
        self.preprocessing = preprocessing
        self.lr = lr
        self.epoch_num = epoch_num
        self.batch_size = batch_size
        self.optimizer_name = optimizer_name
        self.device = device
        self.random_state = random_state
        self.use_compile = use_compile
        self.compile_mode = compile_mode
        self.verbose = verbose
        self.optimizer_params = optimizer_params
        self.criterion_params = criterion_params

        self.X_mean = None
        self.X_std = None
        self.data_num = None
        self.feature_size = None

        if (isinstance(contamination, (float, int))):
            if not (0. < contamination <= 0.5):
                raise ValueError(f"contamination must be in (0., 0.5], "
                                 f"got {contamination}")

        # set loss function or criterion
        if isfunction(loss_func):
            self.criterion = loss_func
        elif loss_func is not None:
            raise ValueError('Invalid loss function.')
        else:
            if isinstance(criterion, torch.nn.Module):
                self.criterion = criterion
            elif criterion is not None:
                raise ValueError('Invalid criterion class.')
            else:
                if isinstance(criterion_name, str):
                    self.criterion = get_criterion_by_name(name=criterion_name,
                                                           **self.criterion_params)
                else:
                    raise ValueError('Invalid criterion name.')

        # set random seed for reproducibility
        self._set_seed(self.random_state)

        # decide device based on availablity
        if self.device is None:
            self.device = torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu")
            # If you want to use MPS, uncomment the following lines
            # self.device = torch.device(
            #     "mps" if torch.backends.mps.is_available() else self.device)

    def fit(self, X, y=None):
        """Fit detector. y is ignored in unsupervised methods.

        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            The input samples.

        y : numpy array of shape (n_samples,), optional (default=None)
            The ground truth of input samples. Not used in unsupervised methods.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        # validate inputs X and y (optional)
        X = check_array(X)
        self._set_n_classes(y)
        self.history_ = {'loss': []}

        self.data_num, self.feature_size = X.shape
        self.build_model()
        self.training_prepare()

        if self.preprocessing:
            self.X_mean, self.X_std = self._shift_and_scale(X)
            train_set = TorchDataset(X=X, y=None, mean=self.X_mean,
                                     std=self.X_std, eps=self._scale_eps)
        else:
            train_set = TorchDataset(X=X, y=None)

        # create data loader
        # Keep the final partial batch when it is the only one. With
        # drop_last=True a dataset smaller than batch_size yields no batches
        # at all, so train() iterates zero times and then reads a `loss` that
        # was never assigned. dif.py builds its loader with drop_last=False.
        train_loader = torch.utils.data.DataLoader(
            dataset=train_set, batch_size=self.batch_size,
            shuffle=True, drop_last=self.data_num >= self.batch_size)

        # train the model
        self.train(train_loader)

        self.decision_scores_ = self.decision_function(X)
        self._process_decision_scores()

        return self

    _scale_eps = 1e-8

    def _shift_and_scale(self, X):
        """Return what preprocessing subtracts from X and divides it by.

        ``_scale_eps`` is added to the divisor. The default standardizes X. A
        subclass can override both.
        """
        return np.mean(X, axis=0), np.std(X, axis=0)

    def training_prepare(self):
        self.model = self.model.to(self.device)

        # set optimizer
        self.optimizer = get_optimizer_by_name(model=self.model,
                                               name=self.optimizer_name,
                                               lr=self.lr,
                                               **self.optimizer_params)

        if self.use_compile:
            self.model = torch.compile(model=self.model,
                                       mode=self.compile_mode)
            print('Model compiled.')

        self.model.train()

    def train(self, train_loader):
        """Train the deep learning model.

        Parameters
        ----------
        train_loader : torch.utils.data.DataLoader
            The data loader for training the model.
        """
        for epoch in tqdm.trange(self.epoch_num,
                                 desc=f'Training: ',
                                 disable=not self.verbose == 1):
            start_time = time.time()
            overall_loss = []
            for batch_data in train_loader:
                loss = self.training_forward(batch_data)
                overall_loss.append(loss)
            # Record the mean loss of each epoch.
            # Preserve individual components for multi-loss detectors.
            epoch_loss = np.mean(overall_loss, axis=0)
            self.history_['loss'].append(epoch_loss.tolist())

            # Preserve existing verbose logging behavior.
            if isinstance(loss, (tuple, list)):
                overall_loss = np.mean([l for l in overall_loss])
            else:
                overall_loss = np.mean(overall_loss)

            # loss could be a tuple or a single value
            if self.verbose == 2:
                if isinstance(loss, (tuple, list)):
                    print(f'Epoch {epoch + 1}/{self.epoch_num},', end=' ')
                    for i, l in enumerate(loss):
                        print(f'loss_{i}={l:.4f}', end=', ')
                    print(f'time={time.time() - start_time:.2f}s')
                else:
                    print(f'Epoch {epoch + 1}/{self.epoch_num}, '
                          f'loss={overall_loss:.4f}, '
                          f'time={time.time() - start_time:.2f}s')

            self.epoch_update()

    def decision_function(self, X, batch_size=None):
        """
        Predict raw anomaly score of X using the fitted detector.

        The anomaly score of an input sample is computed based on different
        detector algorithms. For consistency, outliers are assigned with
        larger anomaly scores.
        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            The training input samples. Sparse matrices are accepted only
            if they are supported by the base estimator.
        batch_size : int, optional (default=None)
            The batch size for processing the input samples.
            If not specified, the default batch size is used.
        Returns
        -------
        anomaly_scores : numpy array of shape (n_samples,)
            The anomaly score of the input samples.
        """
        X = check_array(X)
        if self.preprocessing:
            dataset = TorchDataset(X=X, y=None, mean=self.X_mean,
                                   std=self.X_std, eps=self._scale_eps)
        else:
            dataset = TorchDataset(X=X, y=None)

        data_loader = torch.utils.data.DataLoader(
            dataset=dataset,
            batch_size=self.batch_size if batch_size is None else batch_size,
            shuffle=False, drop_last=False)

        # evaluate the model
        anomaly_scores = self.evaluate(data_loader)
        anomaly_scores = self.decision_function_update(anomaly_scores)
        return anomaly_scores

    def evaluating_prepare(self):
        self.model.eval()

    def evaluate(self, data_loader):
        """
        Evaluate the deep learning model.

        Parameters
        ----------
        data_loader : torch.utils.data.DataLoader
            The data loader for evaluating the model.

        Returns
        -------
        outlier_scores : numpy array of shape (n_samples,)
            The outlier scores of the input samples.
        """
        self.evaluating_prepare()
        anamoly_scores = []
        with torch.no_grad():
            for batch_data in data_loader:
                score = self.evaluating_forward(batch_data)
                anamoly_scores.append(score)
        anamoly_scores = np.concatenate(anamoly_scores)
        return anamoly_scores

    def save(self, path):
        """Save the detector to the specified path.

        Model weights are stored as a ``state_dict`` so that
        :meth:`load` can remap them to a different device via its
        ``map_location`` parameter.  All other detector attributes are
        preserved alongside the weights in a single file.

        Subclasses that store their network in an attribute other than
        ``self.model`` (e.g. ``self.generator`` / ``self.discriminator``)
        will have those modules persisted through ``detector_attrs`` as
        ordinary pickle-serialised objects; their weights are not stored
        as a separate state dict.

        Parameters
        ----------
        path : str
            The path to save the detector.
        """
        model = getattr(self, 'model', None)
        payload = {
            '_pyod_save_version': 1,
            'cls': type(self),
            'detector_attrs': {k: v for k, v in self.__dict__.items()
                               if k not in ('model', 'optimizer')},
        }
        if model is not None:
            # Unwrap torch.compile wrapper before saving: compiled modules
            # prefix every key with '_orig_mod.' which prevents loading into
            # an uncompiled model built by build_model().
            orig_mod = getattr(model, '_orig_mod', model)
            payload['model_state_dict'] = orig_mod.state_dict()
        torch.save(payload, path)

    @classmethod
    def load(cls, path, map_location=None, trusted: bool = False):
        """Load a detector from the specified path.

        .. warning::
            ``torch.load`` (with ``weights_only=False``) and the pickle
            fallback both execute arbitrary Python code during
            deserialization.  Set ``trusted=True`` only for artifacts
            produced by a trusted training pipeline, model registry, or
            other trusted source.  ``trusted=False`` (the default) raises
            before any deserialization begins.

        .. versionchanged:: 3.6.9
            ``trusted=True`` is now required.  Existing calls of the form
            ``Detector.load(path)`` raise ``ValueError`` and must be updated
            to ``Detector.load(path, trusted=True)`` for artifacts you
            control.  This applies to artifacts written by the current
            :meth:`save` and to legacy pickle files written by earlier
            versions alike.

        Parameters
        ----------
        path : str or file-like object
            The path to load the detector from.

        map_location : str, torch.device, dict, or callable, optional (default=None)
            Passed to :func:`torch.load` to remap tensor storage locations.
            Use ``'cpu'`` when loading a model that was trained on a GPU
            onto a machine without one.

            * ``str`` / ``torch.device``: ``detector.device`` is set to it
              and every ``torch.nn.Module`` attribute of the detector (for
              example ``model``, or ``generator`` and ``discriminator``) is
              moved there.
            * ``dict`` / callable: ``detector.device`` is inferred from the
              loaded weights (the saved ``model`` state dict if present,
              otherwise the first parameter or buffer of any module
              attribute).  If the detector holds no tensors at all, a
              ``dict`` is applied to the saved ``detector.device``; a
              callable leaves it unchanged.

            Legacy pickle files (written by ``save()`` before the
            ``torch.save`` format) are read with :mod:`pickle`, which does
            not remap tensor storage; ``map_location`` only updates
            ``detector.device`` and moves modules after unpickling.

        trusted : bool, default False
            Required acknowledgement that the artifact comes from a trusted
            source.  When ``False``, ``load()`` raises before invoking
            ``torch.load`` so a malicious pickle cannot execute code before
            any validation.  Set to ``True`` only for artifacts you control.
            Only the boolean ``True`` is accepted; any other value,
            including truthy ones such as the string ``"false"`` or ``1``,
            raises ``ValueError``.

        Returns
        -------
        detector : BaseDeepLearningDetector subclass
            The loaded detector, ready for inference.

        Raises
        ------
        ValueError
            If ``trusted`` is anything other than the boolean ``True``.
        """
        # Require the literal True, not truthiness: a forwarded config string
        # such as trusted="false" must not count as approval.
        if trusted is not True:
            raise ValueError(
                "load(): refusing to deserialize an untrusted artifact. "
                "Pass trusted=True only for artifacts from a trusted source; "
                "torch.load with weights_only=False can execute arbitrary "
                "Python code during deserialization.")

        # Dispatch on the file format instead of catching every torch.load
        # error: torch.save writes a zip archive, the legacy API wrote a raw
        # pickle.  A corrupt or truncated torch archive, a device error or a
        # missing class therefore surfaces as torch.load's own exception
        # rather than as a misleading pickle failure.
        if not _is_zip_archive(path):
            if hasattr(path, 'read'):
                detector = pickle.load(path)
            else:
                with open(path, 'rb') as f:
                    detector = pickle.load(f)
            _sync_device(detector, map_location)
            return detector

        payload = torch.load(path, map_location=map_location,
                             weights_only=False)

        # Backward compatibility: raw pickled detector (no structured envelope)
        if not isinstance(payload, dict) or '_pyod_save_version' not in payload:
            _sync_device(payload, map_location)
            return payload

        # Restore the exact subclass that was saved so that callers using the
        # base class directly (BaseDeepLearningDetector.load(...)) still get
        # back the correct concrete type with a working build_model().
        saved_cls = payload.get('cls')
        if (isinstance(saved_cls, type)
                and issubclass(saved_cls, BaseDeepLearningDetector)):
            target_cls = saved_cls
        else:
            target_cls = cls

        detector = object.__new__(target_cls)
        detector.__dict__.update(payload['detector_attrs'])

        state_dict = payload.get('model_state_dict')
        if state_dict is not None:
            # Rebuild model architecture (uses self.feature_size etc. which
            # are restored from detector_attrs above) then load saved weights.
            detector.build_model()
            detector.model.load_state_dict(state_dict)

        _sync_device(detector, map_location, state_dict=state_dict)

        if state_dict is not None:
            detector.model.eval()

        return detector

    @staticmethod
    def _set_seed(random_state):
        """Set random seed for reproducibility
        """
        os.environ['PYTHONHASHSEED'] = str(random_state)
        random.seed(random_state)
        np.random.seed(random_state)
        torch.manual_seed(random_state)

    @abstractmethod
    def build_model(self):
        """
        Need to define model in this method.
        self.feature_size is the number of features in the input data.
        """
        pass

    @abstractmethod
    def training_forward(self, batch_data):
        """
        Forward pass for training the model.
        Abstract method to be implemented.

        Parameters
        ----------
        batch_data : tuple
            The batch data for training the model.

        Returns
        -------
        loss : float or tuple of float
            The loss.item of the model, or a tuple of loss.item 
            if there are multiple losses.
        """
        # An example implementation:
        # x = batch_data
        # x = x.to(self.device)
        # # x, y = batch_data
        # # x = x.to(self.device)
        # # y = y.to(self.device)
        # self.optimizer.zero_grad()
        # output = self.model(x)
        # loss = self.criterion(output, x)
        # loss.backward()
        # self.optimizer.step()
        # return loss.item()
        pass

    @abstractmethod
    def evaluating_forward(self, batch_data):
        """
        Forward pass for evaluating the model.
        Abstract method to be implemented.

        Parameters
        ----------
        batch_data : tuple
            The batch data for evaluating the model.

        Returns
        -------
        output : numpy array
            The output of the model.
        """
        # An example implementation:
        # x = batch_data
        # x_gpu = x.to(self.device)
        # # x, y = batch_data
        # # x_gpu = x.to(self.device)
        # # y = y.to(self.device)
        # output = self.model(x_gpu)
        # return pairwise_distances_no_broadcast(x.numpy(),
        #                                        output.cpu().numpy())
        pass

    def epoch_update(self):
        """
        For any additional operations after each epoch.
        """
        pass

    def decision_function_update(self, anomaly_scores):
        """
        For any additional operations after each decision function call.
        """
        return anomaly_scores
