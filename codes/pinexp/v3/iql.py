"""Offline hybrid implicit Q-learning with a portable NumPy actor.

The critic learns only logged actions. The expectile value uses logged actions
rather than action maximization. Project the conditional actor onto offered,
supported alternatives at inference. No online exploration or policy dispatch.
"""
from __future__ import annotations

import numpy as np

from ..design import require
from .front import vector


def train(c, rows, iterations, seed):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from copy import deepcopy

    require(rows and type(seed) is int and 0 <= seed < 2**32, 'training rows/seed')
    def tensor(x):
        return torch.tensor(x, dtype=torch.float32)
    x, y = [tensor([row[k] for row in rows]) for k in ('x', 'y')]
    a = tensor([vector(c, row['action']).tolist() for row in rows])
    r, g = [tensor([row[k] for row in rows]) for k in ('reward', 'discount')]
    widths = (32, 32)
    def network(inputs, outputs):
        return nn.Sequential(nn.Linear(inputs, widths[0]), nn.ReLU(),
                             nn.Linear(*widths), nn.ReLU(), nn.Linear(widths[1], outputs))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        dim = x.shape[-1]
        critics = nn.ModuleList([network(dim+a.shape[-1], 1), network(dim+a.shape[-1], 1)])
        value, actor = network(dim, 1), network(dim, a.shape[-1])
    target = deepcopy(critics).requires_grad_(False)
    opt = torch.optim.Adam([*critics.parameters(), *value.parameters(), *actor.parameters()], lr=.002)
    tau, beta, sigma, rate = .7, 3., .25, .02
    xa = torch.cat((x, a), 1)
    label = a[:, :3].argmax(1)
    for _ in range(iterations):
        with torch.no_grad():
            low = torch.minimum(target[0](xa), target[1](xa)).flatten()
            td = r + g * value(y).flatten()
        adv = low-value(x).flatten()
        v_loss = (torch.where(adv > 0, tau, 1-tau)*adv.square()).mean()
        q_loss = sum(F.mse_loss(q(xa).flatten(), td) for q in critics)
        pred = actor(x)
        nll = F.cross_entropy(pred[:, :3], label, reduction='none')
        move = (pred[:, 3:].tanh() - a[:, 3:]).square().sum(1) / (2*sigma**2)
        weights = torch.exp(torch.clamp(beta*adv.detach(), -10, 4))
        actor_loss = (weights * (nll + a[:, 1]*move)).mean()
        loss = actor_loss+q_loss+v_loss
        require(torch.isfinite(loss).item(), 'nonfinite optimization')
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([*critics.parameters(), *value.parameters(), *actor.parameters()],
                                 10., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for q, t in zip(critics.parameters(), target.parameters()):
                t.lerp_(q, rate)
    # Subsequent rounds refit all accepted history, not optimizer state.
    def export(net):
        return [[l.weight.detach().tolist(), l.bias.detach().tolist()]
                for l in net if isinstance(l, nn.Linear)]
    return dict(algorithm='hybrid-iql', seed=seed, iterations=iterations, expectile=tau,
                temperature_inverse=beta, std=sigma, target_rate=rate, actor=export(actor),
                q=[export(net) for net in critics], value=export(value),
                loss=dict(actor=actor_loss.item(), value=v_loss.item(), critic=q_loss.item()))


def predict(model, x):
    """Unconstrained statistical output, not a motion command."""
    h = np.asarray(x)
    for i, (w, b) in enumerate(model['actor']):
        h = np.asarray(w) @ h + b
        if i != len(model['actor'])-1:
            h = np.maximum(0., h)
    require(h.shape in ((7,), (10,)) and np.isfinite(h).all(), 'invalid actor output')
    return h[:3], np.tanh(h[3:])


def scores(model, x, offers):
    logits, mu = predict(model, x)
    return [float(logits @ act[:3] - act[1]*np.sum((mu-act[3:])**2)/(2*model['std']**2))
            for act in offers]
