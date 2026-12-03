"""Proprioceptive FB-FlowBC training from the TD-JEPA reference.

Adapted from Meta Platforms, Inc. and affiliates' TD-JEPA FB agent at
https://github.com/facebookresearch/td_jepa/tree/840a745455a124f04a58ae7ee31d7d5054e381f5
under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
"""

from copy import deepcopy
from dataclasses import dataclass
from itertools import chain

import torch
from torch import nn
from torch.func import functional_call

from .td_jepa_fb_networks import (
    FBNetworks,
    actor_loss,
    fb_loss,
    flow_matching_loss,
    integrate_flow,
    sample_tasks,
)


@dataclass(frozen=True)
class FBConfig:
    latent_dim: int = 50
    state_dim: int = 50
    hidden_dim: int = 512
    encoder_layers: int = 4
    forward_layers: int = 2
    backward_layers: int = 4
    actor_layers: int = 2
    flow_layers: int = 4
    batch_size: int = 256
    discount: float = 0.99
    goal_ratio: float = 0.5
    lr_f: float = 1e-4
    lr_b: float = 1e-4
    lr_actor: float = 1e-4
    lr_flow: float = 3e-4
    target_tau_f: float = 0.005
    target_tau_b: float = 0.005
    ortho_coef: float = 100.0
    bc_coef: float = 0.3
    flow_steps: int = 10

    def __post_init__(self):
        for name, minimum in (
            ("latent_dim", 1), ("state_dim", 1), ("hidden_dim", 2), ("flow_layers", 1),
            ("encoder_layers", 0), ("forward_layers", 0), ("backward_layers", 0), ("actor_layers", 0),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.hidden_dim % 2:
            raise ValueError("hidden_dim must be even to concatenate two half-width embeddings")
        if self.batch_size < 2 or self.flow_steps < 1:
            raise ValueError("FB needs at least two replay transitions and one flow step")
        if not all(0 <= value <= 1 for value in (
            self.discount, self.goal_ratio, self.target_tau_f, self.target_tau_b,
        )):
            raise ValueError("Discount, goal probability and target coefficients must be in [0, 1]")


class TDJEPAFBAgent(nn.Module):
    """FB with a shared online state encoder on F's side and a FlowBC actor."""

    def __init__(self, obs_dim, action_dim, config=FBConfig(), *, device="cpu", compile_losses=False):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config
        self.compile_losses = compile_losses
        self.online = FBNetworks(
            obs_dim, action_dim, latent_dim=config.latent_dim, state_dim=config.state_dim,
            hidden_dim=config.hidden_dim, encoder_layers=config.encoder_layers,
            forward_layers=config.forward_layers, backward_layers=config.backward_layers,
            actor_layers=config.actor_layers, flow_layers=config.flow_layers, device=device,
        )
        self.target_encoder = deepcopy(self.online.encoder).requires_grad_(False)
        self.target_forward = deepcopy(self.online.forward_map).requires_grad_(False)
        self.target_backward = deepcopy(self.online.backward_map).requires_grad_(False)
        self.register_buffer(
            "off_diagonal", 1 - torch.eye(config.batch_size, device=device), persistent=False,
        )

        self.optimizers = {
            "forward": torch.optim.Adam(
                chain(self.online.forward_map.parameters(), self.online.encoder.parameters()), lr=config.lr_f,
            ),
            "backward": torch.optim.Adam(self.online.backward_map.parameters(), lr=config.lr_b),
            "actor": torch.optim.Adam(self.online.actor.parameters(), lr=config.lr_actor),
            "flow": torch.optim.Adam(self.online.flow.parameters(), lr=config.lr_flow),
        }
        self._fb_loss = self.fb_objective
        self._actor_losses = self.actor_objectives
        if compile_losses:
            self._fb_loss = torch.compile(self._fb_loss, mode="reduce-overhead")
            self._actor_losses = torch.compile(self._actor_losses, mode="reduce-overhead")

    @property
    def device(self):
        return self.off_diagonal.device

    @torch.no_grad()
    def embed_backward(self, obs):
        return self.online.backward_map(obs)

    @torch.no_grad()
    def embed_forward(self, obs, z, action):
        """Return both F heads for the next-state successor measure."""
        return self.online.forward_map(self.online.encoder(obs), z, action)

    @torch.no_grad()
    def act(self, obs, z, *, mean=True, generator=None):
        """The reference flow actor uses fresh Gaussian noise even with mean=True."""
        noise = torch.randn((len(obs), self.action_dim), device=z.device, dtype=z.dtype, generator=generator)
        return self.online.actor(obs, z, noise)

    def fb_objective(self, obs, action, next_obs, terminated, z, next_noise):
        with torch.no_grad():
            next_action = self.online.actor(next_obs, z, next_noise)
            next_forward = self.target_forward(self.target_encoder(next_obs), z, next_action)
            next_backward = self.target_backward(next_obs)
        forward = self.online.forward_map(self.online.encoder(obs), z, action)
        backward = self.online.backward_map(next_obs)
        discount = self.config.discount * ~terminated
        return fb_loss(
            forward, backward, next_forward, next_backward, discount, self.config.ortho_coef,
            off_diagonal=self.off_diagonal,
        )

    def actor_objectives(self, obs, action, z, flow_noise, flow_time, actor_noise):
        behaviour_loss = flow_matching_loss(self.online.flow, obs, action, flow_noise, flow_time)
        predicted_action = self.online.actor(obs, z, actor_noise)
        with torch.no_grad():
            features = self.online.encoder(obs)
            flow_actions = integrate_flow(self.online.flow, obs, actor_noise, self.config.flow_steps)
        # Differentiate Q with respect to the sampled action. F is updated exclusively by FB.
        critic = self.online.forward_map
        frozen = {name: param.detach() for name, param in critic.named_parameters()}
        forward = functional_call(critic, frozen, (features, z, predicted_action))
        policy_loss, metrics = actor_loss(forward, z, predicted_action, flow_actions, self.config.bc_coef)
        return policy_loss, behaviour_loss, metrics

    @torch.no_grad()
    def update_targets(self):
        for online, target, tau in (
            (self.online.encoder, self.target_encoder, self.config.target_tau_f),
            (self.online.forward_map, self.target_forward, self.config.target_tau_f),
            (self.online.backward_map, self.target_backward, self.config.target_tau_b),
        ):
            target_parameters = tuple(target.parameters())
            torch._foreach_mul_(target_parameters, 1 - tau)
            torch._foreach_add_(target_parameters, tuple(online.parameters()), alpha=tau)

    def update(self, batch):
        obs, action, next_obs, terminated = batch
        if self.compile_losses:
            torch.compiler.cudagraph_mark_step_begin()
        z = sample_tasks(self.online.backward_map, next_obs, self.config.latent_dim, self.config.goal_ratio)
        loss, metrics = self._fb_loss(obs, action, next_obs, terminated, z, torch.randn_like(action))
        self.optimizers["forward"].zero_grad(set_to_none=True)
        self.optimizers["backward"].zero_grad(set_to_none=True)
        loss.backward()
        self.optimizers["forward"].step()
        self.optimizers["backward"].step()

        flow_noise = torch.randn_like(action)
        flow_time = torch.rand((len(obs), 1), device=action.device)
        policy_loss, behaviour_loss, policy_metrics = self._actor_losses(
            obs, action, z, flow_noise, flow_time, torch.randn_like(action),
        )
        self.optimizers["actor"].zero_grad(set_to_none=True)
        self.optimizers["flow"].zero_grad(set_to_none=True)
        (policy_loss + behaviour_loss).backward()
        self.optimizers["actor"].step()
        self.optimizers["flow"].step()
        self.update_targets()
        return {
            **{name: value.detach() for name, value in (metrics | policy_metrics).items()},
            "fb_loss": loss.detach(),
            "actor_loss": (policy_loss + behaviour_loss).detach(),
            "bc_flow_loss": behaviour_loss.detach(),
        }
