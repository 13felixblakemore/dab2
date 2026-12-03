"""CPU comparisons with the pinned TD-JEPA FB source, when locally available."""

from __future__ import annotations

import ast
import copy
import math
import numbers
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fb_navigation.agents.td_jepa_fb_networks import (
    FBNetworks, actor_loss, fb_loss, flow_matching_loss, integrate_flow, sample_tasks, sphere,
)


REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "td_jepa" / "metamotivo"


def load_definitions(relative_path, names, namespace, *, from_class=None):
    """Load the official definitions without importing their optional packages."""
    path = REFERENCE / relative_path
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if from_class:
        source = next(node for node in source.body if getattr(node, "name", None) == from_class)
    nodes = [node for node in source.body if getattr(node, "name", None) in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError(f"Missing reference definitions in {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


class TdjepaFbObjectiveTests(unittest.TestCase):
    def test_tasks_are_spherical_and_goal_sampling_is_permutation(self):
        next_obs = torch.eye(3, requires_grad=True)
        generator = torch.Generator().manual_seed(8)
        goals = sample_tasks(nn.Identity(), next_obs, 3, 1.0, generator=generator)
        torch.testing.assert_close(goals[goals.argmax(-1).argsort()], next_obs.detach() * math.sqrt(3))
        self.assertFalse(goals.requires_grad)
        random_tasks = sample_tasks(nn.Identity(), next_obs, 3, 0.0, generator=generator)
        torch.testing.assert_close(random_tasks.norm(dim=-1), torch.full((3,), math.sqrt(3)))
        self.assertTrue((random_tasks.count_nonzero(dim=-1) == 3).all())

    def test_flow_integrates_euler_steps_and_clips_endpoint(self):
        obs = torch.zeros(1, 2)
        noise = torch.tensor([[0.8, -0.8]], requires_grad=True)
        visited = []

        def velocity(obs, action, time):
            visited.append((action.clone(), time.clone()))
            return torch.tensor([[1.0, -1.0]]) * (1 + time)

        target = integrate_flow(velocity, obs, noise, 4)
        torch.testing.assert_close(torch.stack([time for _, time in visited]).flatten(), torch.arange(4) / 4)
        torch.testing.assert_close(visited[1][0], torch.tensor([[1.05, -1.05]]))
        torch.testing.assert_close(target, torch.tensor([[1.0, -1.0]]))
        self.assertFalse(target.requires_grad)

    def test_fb_loss_diagonal_scaling_and_target_isolation(self):
        backward = torch.eye(2, requires_grad=True)
        forward = torch.tensor([[[3.0, 2.0], [1.0, 4.0]], [[1.0, 6.0], [3.0, 2.0]]], requires_grad=True)
        target_forward = torch.ones_like(forward, requires_grad=True)
        target_backward = torch.eye(2, requires_grad=True)
        loss, metrics = fb_loss(forward, backward, target_forward, target_backward, torch.tensor([1.0, 0.0]), 3.0)
        torch.testing.assert_close(metrics["fb_diag"], torch.tensor(-4.0))
        torch.testing.assert_close(metrics["fb_offdiag"], torch.tensor(9.0))
        torch.testing.assert_close(metrics["orth_loss"], torch.tensor(-1.0))
        loss.backward()
        self.assertIsNone(target_forward.grad)
        self.assertIsNone(target_backward.grad)
        self.assertIsNotNone(forward.grad)
        self.assertIsNotNone(backward.grad)


@unittest.skipUnless(REFERENCE.is_dir(), "Pinned reference clone unavailable")
class TdjepaFbUpstreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = {
            "nn": nn, "torch": torch, "math": math, "numbers": numbers, "F": F, "np": np,
            "gymnasium": SimpleNamespace(spaces=SimpleNamespace(Box=SimpleNamespace)),
            "autocast": torch.amp.autocast,
        }
        load_definitions("nn_models.py", {
            "DenseParallel", "ParallelLayerNorm", "Norm", "simple_embedding", "linear",
            "layernorm", "BackwardMap", "ForwardMap", "NoiseConditionedActor",
        }, cls.upstream)
        load_definitions("agents/td3/nn_models.py", {"VectorField"}, cls.upstream)
        load_definitions("agents/fb/agent.py", {"update_fb", "get_targets_uncertainty"}, cls.upstream,
                         from_class="FBAgent")
        load_definitions("agents/fb/flow_bc/agent.py", {"update_actor", "compute_flow_actions"}, cls.upstream,
                         from_class="FBFlowBCAgent")

    def setUp(self):
        torch.manual_seed(127)
        self.networks = FBNetworks(5, 2, latent_dim=3, state_dim=4, hidden_dim=8)
        self.obs = torch.randn(4, 5)
        self.next_obs = torch.randn(4, 5)
        self.tasks = sphere(torch.randn(4, 3))
        self.action = torch.randn(4, 2).clamp(-1, 1)

    def test_all_five_networks_match_with_identical_parameters(self):
        cfg = SimpleNamespace(hidden_dim=8, hidden_layers=4, norm=True)
        joined_cfg = SimpleNamespace(hidden_dim=8, hidden_layers=2, embedding_layers=2, num_parallel=2)
        obs_space = SimpleNamespace(shape=(5,))
        encoded_space = SimpleNamespace(shape=(4,))
        time = torch.rand(4, 1)
        cases = [
            (self.networks.encoder, self.upstream["BackwardMap"](obs_space, 4, cfg), (self.obs,)),
            (self.networks.backward_map, self.upstream["BackwardMap"](obs_space, 3, cfg), (self.obs,)),
            (self.networks.forward_map, self.upstream["ForwardMap"](encoded_space, 3, 2, joined_cfg),
             (self.networks.encoder(self.obs), self.tasks, self.action)),
            (self.networks.actor, self.upstream["NoiseConditionedActor"](obs_space, 3, 2, joined_cfg),
             (self.obs, self.tasks, self.action)),
            (self.networks.flow, self.upstream["VectorField"](obs_space, 2, cfg), (self.obs, self.action, time)),
        ]
        with torch.no_grad():
            for ours, official, inputs in cases:
                official.load_state_dict(ours.state_dict())
                torch.testing.assert_close(ours(*inputs), official(*inputs), rtol=0, atol=0)

    def make_reference_agent(self, networks):
        target = copy.deepcopy(networks).requires_grad_(False)
        reference = SimpleNamespace(
            cfg=SimpleNamespace(
                model=SimpleNamespace(amp=False, actor_encode_obs=False),
                train=SimpleNamespace(fb_pessimism_penalty=0.0, actor_pessimism_penalty=0.0,
                                      ortho_coef=100.0, bc_coeff=0.3, flow_steps=10),
            ),
            device="cpu",
            off_diag=1 - torch.eye(len(self.obs)),
            _model=SimpleNamespace(
                amp_dtype=torch.bfloat16, _left_encoder=networks.encoder, _forward_map=networks.forward_map,
                _backward_map=networks.backward_map, _actor=networks.actor, _actor_vf=networks.flow,
                _target_left_encoder=target.encoder, _target_forward_map=target.forward_map,
                _target_backward_map=target.backward_map,
            ),
            sample_action_from_norm_obs=lambda obs, z: networks.actor(obs, z, self.action),
        )
        reference.off_diag_sum = reference.off_diag.sum()
        # Exercise upstream forward/backward math without applying any optimizer update.
        optimizer = SimpleNamespace(zero_grad=lambda **kwargs: None, step=lambda: None)
        for name in ("forward_optimizer", "backward_optimizer", "actor_optimizer", "actor_vf_optimizer"):
            setattr(reference, name, optimizer)
        for name in ("get_targets_uncertainty", "compute_flow_actions", "update_fb", "update_actor"):
            setattr(reference, name, MethodType(self.upstream[name], reference))
        return reference

    def test_fb_loss_and_gradients_match_upstream(self):
        official_networks = copy.deepcopy(self.networks)
        official = self.make_reference_agent(official_networks)
        discount = torch.tensor([[0.99], [0.0], [0.99], [0.99]])
        reference_metrics = official.update_fb(self.obs, self.action, discount, self.next_obs, self.next_obs,
                                               self.tasks, None, None)
        with torch.no_grad():
            next_encoded = self.networks.encoder(self.next_obs)
            next_action = self.networks.actor(self.next_obs, self.tasks, self.action)
            target_f = self.networks.forward_map(next_encoded, self.tasks, next_action)
            target_b = self.networks.backward_map(self.next_obs)
        current_f = self.networks.forward_map(self.networks.encoder(self.obs), self.tasks, self.action)
        current_b = self.networks.backward_map(self.next_obs)
        loss, metrics = fb_loss(current_f, current_b, target_f, target_b, discount, 100.0)
        loss.backward()
        for key, value in metrics.items():
            torch.testing.assert_close(value, reference_metrics[key])
        for ours, theirs in zip(self.networks.parameters(), official_networks.parameters(), strict=True):
            torch.testing.assert_close(ours.grad, theirs.grad)

    def test_actor_flow_losses_and_gradients_match_upstream(self):
        official_networks = copy.deepcopy(self.networks)
        official = self.make_reference_agent(official_networks)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(99)
            reference_metrics = official.update_actor(self.obs, self.action, self.tasks, None)
            torch.manual_seed(99)
            flow_noise = torch.randn_like(self.action)
            time = torch.rand(len(self.obs), 1)
            actor_noise = torch.randn_like(self.action)
        actions = self.networks.actor(self.obs, self.tasks, actor_noise)
        flow_target = integrate_flow(self.networks.flow, self.obs, actor_noise, 10)
        torch.testing.assert_close(flow_target, official.compute_flow_actions(self.obs, actor_noise))
        flow_loss = flow_matching_loss(self.networks.flow, self.obs, self.action, flow_noise, time)
        self.networks.forward_map.requires_grad_(False)
        with torch.no_grad():
            encoded = self.networks.encoder(self.obs)
        forward = self.networks.forward_map(encoded, self.tasks, actions)
        policy_loss, policy_metrics = actor_loss(forward, self.tasks, actions, flow_target, 0.3)
        total = policy_loss + flow_loss
        total.backward()
        torch.testing.assert_close(total, reference_metrics["actor_loss"])
        torch.testing.assert_close(flow_loss, reference_metrics["bc_flow_loss"])
        for key, value in policy_metrics.items():
            torch.testing.assert_close(value, reference_metrics[key])
        for name in ("actor", "flow"):
            for ours, theirs in zip(getattr(self.networks, name).parameters(),
                                    getattr(official_networks, name).parameters(), strict=True):
                torch.testing.assert_close(ours.grad, theirs.grad)
        for module in (self.networks.encoder, self.networks.backward_map, self.networks.forward_map):
            self.assertTrue(all(parameter.grad is None for parameter in module.parameters()))
