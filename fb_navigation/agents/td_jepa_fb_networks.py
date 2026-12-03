"""Proprioceptive AntMaze FB modules and objectives.

Reference: Bagatella et al., TD-JEPA (2025), facebookresearch/td_jepa
at 840a745455a124f04a58ae7ee31d7d5054e381f5. Reference code is copyright
Meta Platforms, Inc. and affiliates, licensed under CC BY-NC 4.0.
https://github.com/facebookresearch/td_jepa
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def sphere(vectors):
    """Project each vector onto the reference sphere of radius sqrt(d)."""
    return math.sqrt(vectors.shape[-1]) * F.normalize(vectors, dim=-1)


class _Sphere(nn.Module):
    def forward(self, vectors):
        return sphere(vectors)


class _TwinLinear(nn.Module):
    """Use separate weights for each ensemble member in a batched matmul."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(2, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(2, 1, out_features))

    def forward(self, inputs):
        return torch.baddbmm(self.bias, inputs, self.weight)


class _TwinLayerNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2, 1, width))
        self.bias = nn.Parameter(torch.zeros(2, 1, width))

    def forward(self, inputs):
        normalized = F.layer_norm(inputs, (inputs.shape[-1],))
        return normalized * self.weight + self.bias


def _initialize(module):
    if isinstance(module, _TwinLinear):
        for weight in module.weight.unbind(0):
            nn.init.orthogonal_(weight, gain=math.sqrt(2))
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight)
        nn.init.zeros_(module.bias)


def _embedding(input_dim, width, linear, layer_norm):
    return nn.Sequential(
        linear(input_dim, width), layer_norm(width), nn.Tanh(),
        linear(width, width // 2), nn.ReLU(),
    )


def _hidden_stack(width, layers, linear=nn.Linear):
    blocks = []
    for _ in range(layers):
        blocks.extend((linear(width, width), nn.ReLU()))
    return blocks


class _SphericalMap(nn.Module):
    def __init__(self, obs_dim, output_dim, width, depth):
        super().__init__()
        if depth == 0:
            layers = [nn.Linear(obs_dim, output_dim)]
        else:
            layers = [
                nn.Linear(obs_dim, width), nn.LayerNorm(width), nn.Tanh(),
                *_hidden_stack(width, depth - 1), nn.Linear(width, output_dim),
            ]
        self.net = nn.Sequential(*layers, _Sphere())

    def forward(self, obs):
        return self.net(obs)


class _ForwardEnsemble(nn.Module):
    def __init__(self, state_dim, latent_dim, action_dim, width, depth):
        super().__init__()
        self.embed_z = _embedding(state_dim + latent_dim, width, _TwinLinear, _TwinLayerNorm)
        self.embed_sa = _embedding(state_dim + action_dim, width, _TwinLinear, _TwinLayerNorm)
        self.Fs = nn.Sequential(
            *_hidden_stack(width, depth, _TwinLinear), _TwinLinear(width, latent_dim),
        )

    def forward(self, encoded_obs, tasks, actions):
        task_inputs = torch.cat((encoded_obs, tasks), dim=-1).expand(2, -1, -1)
        action_inputs = torch.cat((encoded_obs, actions), dim=-1).expand(2, -1, -1)
        return self.Fs(torch.cat((self.embed_sa(action_inputs), self.embed_z(task_inputs)), dim=-1))


class _Actor(nn.Module):
    def __init__(self, obs_dim, latent_dim, action_dim, width, depth):
        super().__init__()
        self.embed_z = _embedding(obs_dim + latent_dim + action_dim, width, nn.Linear, nn.LayerNorm)
        self.embed_s = _embedding(obs_dim + action_dim, width, nn.Linear, nn.LayerNorm)
        self.policy = nn.Sequential(*_hidden_stack(width, depth), nn.Linear(width, action_dim))

    def forward(self, obs, tasks, noise):
        state = self.embed_s(torch.cat((obs, noise), dim=-1))
        task = self.embed_z(torch.cat((obs, tasks, noise), dim=-1))
        return self.policy(torch.cat((state, task), dim=-1)).tanh()


class _Flow(nn.Module):
    def __init__(self, obs_dim, action_dim, width, depth):
        super().__init__()
        layers = [nn.Linear(obs_dim + action_dim + 1, width), nn.GELU()]
        for _ in range(depth - 1):
            layers.extend((nn.Linear(width, width), nn.GELU()))
        self.net = nn.Sequential(*layers, nn.Linear(width, action_dim))

    def forward(self, obs, actions, time):
        return self.net(torch.cat((obs, actions, time), dim=-1))


class FBNetworks(nn.Module):
    """Online modules used by the deep state FB + FlowBC variant."""

    def __init__(
        self, obs_dim, action_dim, *, latent_dim=50, state_dim=50, hidden_dim=512,
        encoder_layers=4, forward_layers=2, backward_layers=4, actor_layers=2, flow_layers=4,
        device=None,
    ):
        super().__init__()
        self.encoder = _SphericalMap(obs_dim, state_dim, hidden_dim, encoder_layers)
        self.backward_map = _SphericalMap(obs_dim, latent_dim, hidden_dim, backward_layers)
        self.forward_map = _ForwardEnsemble(state_dim, latent_dim, action_dim, hidden_dim, forward_layers)
        self.actor = _Actor(obs_dim, latent_dim, action_dim, hidden_dim, actor_layers)
        self.flow = _Flow(obs_dim, action_dim, hidden_dim, flow_layers)
        self.to(device=device)
        self.apply(_initialize)


@torch.no_grad()
def sample_tasks(backward, next_obs, latent_dim, goal_ratio, *, generator=None):
    """Mix independent spherical vectors and permuted next-state embeddings."""
    size = next_obs.shape[0]
    device = next_obs.device
    random_tasks = sphere(torch.randn(size, latent_dim, device=device, generator=generator))
    permuted = torch.randperm(size, device=device, generator=generator)
    goal_tasks = sphere(backward(next_obs[permuted]))
    use_goal = torch.rand(size, 1, device=device, generator=generator) < goal_ratio
    return torch.where(use_goal, goal_tasks, random_tasks)


def fb_loss(forward, backward, target_forward, target_backward, discount, ortho_coef, *, off_diagonal=None):
    """Reference FB and B orthonormality losses for aligned next-state columns."""
    batch_size = backward.shape[0]
    if off_diagonal is None:
        off_diagonal = 1 - torch.eye(batch_size, device=backward.device, dtype=backward.dtype)
    off_count = off_diagonal.sum()
    with torch.no_grad():
        target_measure = (target_forward @ target_backward.T).mean(dim=0)
        bootstrap = discount.reshape(batch_size, 1) * target_measure
    measure = forward @ backward.T
    residual = measure - bootstrap
    fb_offdiag = (residual * off_diagonal).square().sum() / (2 * off_count)
    fb_diag = -residual.diagonal(dim1=-2, dim2=-1).mean() * forward.shape[0]
    gram = backward @ backward.T
    orth_diag = -gram.diag().mean()
    orth_offdiag = (gram * off_diagonal).square().sum() / (2 * off_count)
    orth_loss = orth_diag + orth_offdiag
    loss = fb_diag + fb_offdiag + ortho_coef * orth_loss
    return loss, {
        "fb_loss": loss, "fb_diag": fb_diag, "fb_offdiag": fb_offdiag, "orth_loss": orth_loss,
        "orth_loss_diag": orth_diag, "orth_loss_offdiag": orth_offdiag,
    }


def flow_matching_loss(flow, obs, action, noise, time):
    """Regress the velocity of the line from Gaussian noise to a replay action."""
    interpolated = (1 - time) * noise + time * action
    return (flow(obs, interpolated, time) - (action - noise)).square().mean()


@torch.no_grad()
def integrate_flow(flow, obs, noise, steps):
    """Euler integration with clipping only at the final time."""
    actions = noise
    for i in range(steps):
        time = torch.full((noise.shape[0], 1), i / steps, device=noise.device, dtype=torch.float32)
        actions = actions + flow(obs, actions, time) / steps
    return actions.clamp(-1, 1)


def actor_loss(forward, tasks, actions, flow_actions, bc_coef):
    """Maximize mean FB Q while distilling actions from the behavior flow."""
    q_values = (forward * tasks).sum(dim=-1)
    q_mean = q_values.mean(dim=0).mean()
    q_loss = -q_mean
    bc_error = torch.zeros((), device=actions.device, dtype=actions.dtype)
    if bc_coef > 0:
        bc_error = (actions - flow_actions.detach()).square().mean()
        q_loss = q_loss / q_values.abs().mean().detach()
    return q_loss + bc_coef * bc_error, {"q": q_mean, "bc_error": bc_error}
