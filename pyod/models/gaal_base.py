# -*- coding: utf-8 -*-
"""Base file for Generative Adversarial Active Learning.
Part of the codes are adapted from
https://github.com/leibinghe/GAAL-based-outlier-detection
"""

import math
import numbers

import numpy as np
from sklearn.utils import check_random_state

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as e:
    raise ImportError(
        "PyTorch is required for GAAL models. Please install it with "
        "`pip install pyod[torch]` or `pip install torch`."
    ) from e


class Generator(nn.Module):
    def __init__(self, latent_size):
        super(Generator, self).__init__()
        self.layer1 = nn.Linear(latent_size, latent_size)
        self.layer2 = nn.Linear(latent_size, latent_size)
        # The generated points start as the noise itself, so no random bias
        for layer in (self.layer1, self.layer2):
            nn.init.eye_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return x


class Discriminator(nn.Module):
    def __init__(self, latent_size, data_size):
        super(Discriminator, self).__init__()
        self.layer1 = nn.Linear(latent_size, math.ceil(math.sqrt(data_size)))
        self.layer2 = nn.Linear(math.ceil(math.sqrt(data_size)), 1)
        # Variance scaling, as in the authors' code
        for layer in (self.layer1, self.layer2):
            std = 1 / math.sqrt(layer.in_features)
            nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std,
                                  b=2 * std)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = torch.sigmoid(self.layer2(x))
        return x


# the names used by PyOD 3.6.10 and earlier
create_generator = Generator
create_discriminator = Discriminator


def seed_torch(random_state):
    """Seed torch with an int or a RandomState. None changes nothing."""
    if random_state is None:
        return
    if not isinstance(random_state, numbers.Integral):
        random_state = check_random_state(random_state).randint(
            np.iinfo(np.int32).max)
    torch.manual_seed(int(random_state))
