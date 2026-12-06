"""Gaussian mixtures over each geometry parameter."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class BackboneMLP(nn.Module):
    def __init__(self, input_dim, hidden_sizes):
        super().__init__()
        layers = []
        width = input_dim
        for hidden_width in hidden_sizes:
            layers.extend((nn.Linear(width, hidden_width), nn.ReLU()))
            width = hidden_width
        self.net = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.net(inputs)


class MDNHead(nn.Module):
    def __init__(self, hidden_dim, num_params, mixtures):
        super().__init__()
        self.num_params = num_params
        self.mixtures = mixtures
        self.out = nn.Linear(hidden_dim, num_params * mixtures * 3)

    def forward(self, hidden, temperature=1.0):
        raw = self.out(hidden).reshape(-1, self.num_params, self.mixtures, 3)
        mean, scale, logits = raw.unbind(dim=-1)
        return mean.sigmoid(), F.softplus(scale) + 1e-6, F.log_softmax(logits / temperature, dim=-1)


class MDNModel(nn.Module):
    def __init__(self, input_dim, num_params, mixtures, hidden_sizes):
        super().__init__()
        self.backbone = BackboneMLP(input_dim, hidden_sizes)
        self.mdn = MDNHead(hidden_sizes[-1], num_params, mixtures)

    def forward(self, inputs, temperature=1.0):
        return self.mdn(self.backbone(inputs), temperature)


def negative_log_likelihood(target, mean, scale, log_weight):
    standardized_error = (target.unsqueeze(-1) - mean) / scale
    log_density = -0.5 * standardized_error.square() - scale.log() - 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp(log_weight + log_density, dim=-1).mean()


def representative(mean, log_weight):
    """Return the mean of the highest-weight component for each parameter."""
    component = log_weight.argmax(dim=-1, keepdim=True)
    return mean.gather(-1, component).squeeze(-1)


def sample_candidates(mean, scale, log_weight, count, minimum_sigma):
    """Draw bounded samples in normalized parameter space."""
    component = torch.distributions.Categorical(logits=log_weight).sample((count,))
    mean = mean.expand(count, *mean.shape).gather(-1, component.unsqueeze(-1)).squeeze(-1)
    scale = scale.expand(count, *scale.shape).gather(-1, component.unsqueeze(-1)).squeeze(-1)
    return (mean + scale.clamp_min(minimum_sigma) * torch.randn_like(mean)).clamp(0, 1)
