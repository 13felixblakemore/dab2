"""CPU checks for FB integration without taking optimiser steps."""

import json
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from fb_navigation.agents.td_jepa_fb import FBConfig, TDJEPAFBAgent
from fb_navigation.training.run_td_jepa_fb import RunConfig, load_checkpoint, save_checkpoint, seed_everything


class FBIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.config = FBConfig(
            latent_dim=4, state_dim=5, hidden_dim=8, batch_size=3, flow_steps=2,
        )
        seed_everything(3917)
        self.agent = TDJEPAFBAgent(6, 2, self.config)

    def test_losses_send_gradients_only_to_intended_networks(self):
        obs = torch.randn(3, 6)
        next_obs = torch.randn_like(obs)
        z = torch.randn(3, 4, requires_grad=False)
        action = torch.rand(3, 2) * 2 - 1
        terminated = torch.tensor([[False], [True], [False]])
        noise = torch.randn_like(action)
        loss, _ = self.agent.fb_objective(obs, action, next_obs, terminated, z, noise)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        def has_grad(module):
            return any(parameter.grad is not None and torch.count_nonzero(parameter.grad)
                       for parameter in module.parameters())

        online = self.agent.online
        for module in (online.encoder, online.forward_map, online.backward_map):
            self.assertTrue(has_grad(module))
        for module in (online.actor, online.flow, self.agent.target_encoder,
                       self.agent.target_forward, self.agent.target_backward):
            self.assertFalse(has_grad(module))

        self.agent.zero_grad(set_to_none=True)
        policy_loss, flow_loss, _ = self.agent.actor_objectives(
            obs, action, z, noise, torch.rand(3, 1), torch.randn_like(action),
        )
        policy_loss.backward()
        self.assertTrue(has_grad(online.actor))
        for module in (online.encoder, online.forward_map, online.backward_map, online.flow):
            self.assertFalse(has_grad(module))
        self.agent.zero_grad(set_to_none=True)
        flow_loss.backward()
        self.assertTrue(has_grad(online.flow))
        self.assertFalse(has_grad(online.actor))

    def test_target_ema_and_checkpoint_restore(self):
        agent = self.agent
        for online, target, tau in (
            (agent.online.encoder, agent.target_encoder, self.config.target_tau_f),
            (agent.online.forward_map, agent.target_forward, self.config.target_tau_f),
            (agent.online.backward_map, agent.target_backward, self.config.target_tau_b),
        ):
            source, copy = next(online.parameters()), next(target.parameters())
            torch.testing.assert_close(source, copy, atol=0, rtol=0)
            with torch.no_grad():
                source.add_(1)
            expected = copy.clone() + tau
            if online is agent.online.encoder:
                expected_encoder = expected
            elif online is agent.online.forward_map:
                expected_forward = expected
            else:
                expected_backward = expected
        agent.update_targets()
        for network, expected in (
            (agent.target_encoder, expected_encoder),
            (agent.target_forward, expected_forward),
            (agent.target_backward, expected_backward),
        ):
            torch.testing.assert_close(next(network.parameters()), expected)

        # Populate a representative Adam state without calling an optimiser step.
        for optimizer in agent.optimizers.values():
            params = optimizer.param_groups[0]["params"][0]
            optimizer.state[params].update(
                step=torch.tensor(2.), exp_avg=torch.ones_like(params), exp_avg_sq=torch.full_like(params, 2),
            )
        config = RunConfig(output_dir="synthetic", fb=self.config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "checkpoint.pt"
            dataset_path = root / "synthetic.npz"
            save_checkpoint(path, agent, config, dataset_path, next_step=42)
            expected_rng = random.random(), np.random.rand(), torch.rand(3)
            restored, settings, step, source = load_checkpoint(path, "cpu", resume=True)
            self.assertEqual((settings, step, source), (config, 42, dataset_path.resolve()))
            self.assertEqual(random.random(), expected_rng[0])
            self.assertEqual(np.random.rand(), expected_rng[1])
            torch.testing.assert_close(torch.rand(3), expected_rng[2], atol=0, rtol=0)
            for name, tensor in agent.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[name], tensor, atol=0, rtol=0)
            for name, optimizer in agent.optimizers.items():
                a = next(iter(optimizer.state.values()))
                b = next(iter(restored.optimizers[name].state.values()))
                for key, tensor in a.items():
                    torch.testing.assert_close(b[key], tensor, atol=0, rtol=0)

    def test_published_presets(self):
        presets = Path(__file__).resolve().parents[1] / "experiments/ogbench/td_jepa_fb"
        outputs = set()
        expected = {"a": (1e-4, 100), "b": (1e-4, 1000), "c": (1e-5, 100), "d": (1e-5, 1000)}
        for name, (rate, coefficient) in expected.items():
            with self.subTest(name=name):
                config = RunConfig.from_dict(json.loads((presets / f"antmaze_{name}.json").read_text()))
                self.assertEqual(config.fb, replace(FBConfig(), lr_b=rate, ortho_coef=coefficient))
                self.assertNotIn(config.output_dir, outputs)
                outputs.add(config.output_dir)
                self.assertEqual((config.seed, config.num_train_steps), (3917, 1_000_000))
                self.assertEqual((config.num_eval_episodes, config.num_inference_samples), (10, 10_000))
