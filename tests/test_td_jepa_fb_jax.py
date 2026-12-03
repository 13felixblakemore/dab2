"""Compare the JAX baseline with the verified PyTorch port on CPU tensors."""

from dataclasses import asdict, replace
from functools import partial
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import torch

from fb_navigation.agents.td_jepa_fb import FBConfig, TDJEPAFBAgent
from fb_navigation.agents import td_jepa_fb_jax as jax_agent
from fb_navigation.agents import td_jepa_fb_jax_networks as networks


class TDJEPAFBJAXParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.enterContext(jax.default_device(jax.devices("cpu")[0]))
        self.config = FBConfig(
            latent_dim=3, state_dim=4, hidden_dim=8,
            encoder_layers=2, forward_layers=1, backward_layers=2, actor_layers=1, flow_layers=2,
            batch_size=4, goal_ratio=0.5, ortho_coef=10.0,
            lr_f=0.0002, lr_b=0.00007, lr_actor=0.0001, lr_flow=0.0003,
            target_tau_f=0.03, target_tau_b=0.01, flow_steps=3,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(39)
            self.torch_agent = TDJEPAFBAgent(5, 2, self.config)
        random = np.random.default_rng(8)

        def sample(shape):
            return torch.from_numpy(random.standard_normal(shape, dtype=np.float32))

        self.obs = sample((4, 5))
        self.actions = sample((4, 2)).tanh()
        self.next_obs = sample((4, 5))
        self.terminated = torch.tensor([[True], [False], [False], [True]])
        self.z = torch.nn.functional.normalize(sample((4, 3)), dim=-1) * np.sqrt(3)
        self.z = self.z.float()
        self.next_noise = sample((4, 2))
        self.flow_noise = sample((4, 2))
        self.flow_time = torch.tensor([[0.15], [0.32], [0.61], [0.92]])
        self.actor_noise = sample((4, 2))
        self.batch = (self.obs, self.actions, self.next_obs, self.terminated)
        self.params = networks.from_torch_state_dict(self.torch_agent.online.state_dict())
        self.targets = self.torch_targets()

    def torch_targets(self):
        parts = {
            "encoder": self.torch_agent.target_encoder,
            "forward_map": self.torch_agent.target_forward,
            "backward_map": self.torch_agent.target_backward,
        }
        entries = {
            f"{part}.{name}": value
            for part, module in parts.items()
            for name, value in module.state_dict().items()
        }
        return networks.from_torch_state_dict(entries)

    def assert_tree_close(self, actual, expected, *, atol=2e-6, rtol=3e-5):
        actual_flat, actual_structure = jax.tree_util.tree_flatten_with_path(actual)
        expected_flat, expected_structure = jax.tree_util.tree_flatten_with_path(expected)
        self.assertEqual(actual_structure, expected_structure)
        for (path, actual_value), (_, expected_value) in zip(actual_flat, expected_flat, strict=True):
            np.testing.assert_allclose(
                actual_value, expected_value, atol=atol, rtol=rtol, err_msg=jax.tree_util.keystr(path),
            )

    def torch_gradients(self):
        return networks.from_torch_state_dict({
            name: param.grad if param.grad is not None else torch.zeros_like(param)
            for name, param in self.torch_agent.online.named_parameters()
        })

    def test_networks_with_identical_parameters(self):
        obs, actions, z, actor_noise, time = (
            jnp.asarray(tensor.numpy()) for tensor in (
                self.obs, self.actions, self.z, self.actor_noise, self.flow_time,
            )
        )
        params = self.params
        encoded = networks.encode(params["encoder"], obs)
        model = self.torch_agent.online
        with torch.no_grad():
            expected_encoded = model.encoder(self.obs)
            expected = {
                "encoder": expected_encoded,
                "forward": model.forward_map(expected_encoded, self.z, self.actions),
                "backward": model.backward_map(self.obs),
                "actor": model.actor(self.obs, self.z, self.actor_noise),
                "flow": model.flow(self.obs, self.actions, self.flow_time),
            }
        actual = {
            "encoder": encoded,
            "forward": networks.forward_map(params["forward_map"], encoded, z, actions),
            "backward": networks.backward_map(params["backward_map"], obs),
            "actor": networks.actor(params["actor"], obs, z, actor_noise),
            "flow": networks.flow(params["flow"], obs, actions, time),
        }
        self.assert_tree_close(actual, {name: tensor.numpy() for name, tensor in expected.items()})
        self.assertEqual(actual["forward"].shape, (2, 4, self.config.latent_dim))

    def test_initializer_shapes_and_orthogonal_weights(self):
        config = asdict(self.config)
        sizes = {name: config[name] for name in (
            "latent_dim", "state_dim", "hidden_dim", "encoder_layers",
            "forward_layers", "backward_layers", "actor_layers", "flow_layers",
        )}
        initialized = networks.init_networks(jax.random.PRNGKey(11), 5, 2, **sizes)
        self.assertEqual(jax.tree_util.tree_structure(initialized), jax.tree_util.tree_structure(self.params))
        self.assertEqual(jax.tree.map(np.shape, initialized), jax.tree.map(np.shape, self.params))

        linear_weights_checked = 0
        for path, array in jax.tree_util.tree_flatten_with_path(initialized)[0]:
            parameter = path[-1].key.rsplit(".", 1)[-1]
            if parameter not in ("weight", "bias"):
                continue
            array = np.asarray(array)
            if parameter == "bias":
                np.testing.assert_array_equal(array, np.zeros_like(array))
                continue
            if array.ndim == 1 or (array.ndim == 3 and array.shape[1] == 1):
                np.testing.assert_array_equal(array, np.ones_like(array))
                continue
            gain_squared = 2 if array.ndim == 3 else 1
            left = np.swapaxes(array, -2, -1) if array.shape[-2] > array.shape[-1] else array
            gram = left @ np.swapaxes(left, -2, -1)
            expected = np.broadcast_to(gain_squared * np.eye(gram.shape[-1]), gram.shape)
            np.testing.assert_allclose(gram, expected, atol=2e-6, rtol=2e-6, err_msg=jax.tree_util.keystr(path))
            linear_weights_checked += 1
        self.assertGreater(linear_weights_checked, 0)

    def test_losses_gradients_and_isolation(self):
        agent = self.torch_agent
        args = (*self.batch, self.z, self.next_noise)
        torch_loss, torch_metrics = agent.fb_objective(*args)
        torch_loss.backward()
        expected = self.torch_gradients()

        def objective(params, targets):
            return jax_agent.fb_objective(
                params, targets, *(jnp.asarray(value.numpy()) for value in args), self.config,
            )

        (loss, metrics), (grads, target_grads) = jax.value_and_grad(
            objective, argnums=(0, 1), has_aux=True,
        )(self.params, self.targets)
        np.testing.assert_allclose(loss, torch_loss.detach().numpy(), atol=2e-6)
        for name, tensor in torch_metrics.items():
            np.testing.assert_allclose(metrics[name], tensor.detach().numpy(), atol=2e-6, err_msg=name)
        self.assert_tree_close(grads, expected, atol=1e-5)
        self.assert_tree_close(target_grads, jax.tree.map(jnp.zeros_like, self.targets), atol=0, rtol=0)
        for group in ("actor", "flow"):
            self.assert_tree_close(grads[group], jax.tree.map(jnp.zeros_like, grads[group]), atol=0, rtol=0)

        agent.zero_grad(set_to_none=True)
        actor_args = (self.obs, self.actions, self.z, self.flow_noise, self.flow_time, self.actor_noise)
        expected_policy, expected_behaviour, expected_metrics = agent.actor_objectives(*actor_args)
        (expected_policy + expected_behaviour).backward()
        expected = self.torch_gradients()

        def actor_objective(params):
            policy, behaviour, metrics = jax_agent.actor_objectives(
                params, *(jnp.asarray(value.numpy()) for value in actor_args), self.config,
            )
            return policy + behaviour, (policy, behaviour, metrics)

        (_, (policy, behaviour, metrics)), grads = jax.value_and_grad(
            actor_objective, has_aux=True,
        )(self.params)
        np.testing.assert_allclose(policy, expected_policy.detach().numpy(), atol=2e-6)
        np.testing.assert_allclose(behaviour, expected_behaviour.detach().numpy(), atol=2e-6)
        for name, tensor in expected_metrics.items():
            np.testing.assert_allclose(metrics[name], tensor.detach().numpy(), atol=2e-6, err_msg=name)
        self.assert_tree_close(grads, expected)
        for group in ("encoder", "forward_map", "backward_map"):
            self.assert_tree_close(grads[group], jax.tree.map(jnp.zeros_like, grads[group]), atol=0, rtol=0)

    def test_tasks_mix_permuted_next_state_embeddings_and_spherical_draws(self):
        params = self.params["backward_map"]
        next_obs = jnp.asarray(self.next_obs.numpy())
        next_obs = jnp.concatenate([next_obs + shift / 20 for shift in range(4)])
        config = replace(self.config, batch_size=len(next_obs))
        key = jax.random.PRNGKey(42)
        mixed = jax_agent.sample_tasks(params, next_obs, key, config)
        goals = jax_agent.sample_tasks(params, next_obs, key, replace(config, goal_ratio=1.0))
        random = jax_agent.sample_tasks(params, next_obs, key, replace(config, goal_ratio=0.0))
        true_goals = networks.sphere(networks.backward_map(params, next_obs))

        def sort_rows(values):
            return values[np.argsort(np.asarray(values[:, 0]))]

        np.testing.assert_allclose(sort_rows(goals), sort_rows(true_goals), atol=2e-6)
        np.testing.assert_allclose(np.linalg.norm(mixed, axis=-1), np.sqrt(config.latent_dim), atol=2e-6)
        matches_goal = np.all(np.isclose(mixed, goals), axis=-1)
        matches_random = np.all(np.isclose(mixed, random), axis=-1)
        self.assertTrue(np.all(matches_goal ^ matches_random))
        self.assertTrue(matches_goal.any())
        self.assertTrue(matches_random.any())
        task_grads = jax.grad(lambda p: jax_agent.sample_tasks(p, next_obs, key, config).sum())(params)
        self.assert_tree_close(task_grads, jax.tree.map(jnp.zeros_like, params), atol=0, rtol=0)

    def test_one_compiled_update_matches_pytorch(self):
        with torch.no_grad():
            self.torch_agent.target_backward.net[0].bias.add_(0.13)
        state = jax_agent.make_state(self.params, jax.random.PRNGKey(71))
        state["targets"] = self.torch_targets()
        baseline = "fb_navigation.agents.td_jepa_fb"
        with (
            patch(f"{baseline}.sample_tasks", return_value=self.z),
            patch(f"{baseline}.torch.randn_like", side_effect=[self.next_noise, self.flow_noise, self.actor_noise]),
            patch(f"{baseline}.torch.rand", return_value=self.flow_time),
        ):
            expected_metrics = self.torch_agent.update(self.batch)

        update = jax.jit(partial(jax_agent.update_with_draws, config=self.config))
        updated, metrics = update(
            state, tuple(jnp.asarray(value.numpy()) for value in self.batch),
            *(jnp.asarray(value.numpy()) for value in (
                self.z, self.next_noise, self.flow_noise, self.flow_time, self.actor_noise,
            )),
        )
        expected_params = networks.from_torch_state_dict(self.torch_agent.online.state_dict())
        self.assert_tree_close(updated["params"], expected_params, atol=5e-6)
        self.assert_tree_close(updated["targets"], self.torch_targets(), atol=2e-6)
        for name, tensor in expected_metrics.items():
            np.testing.assert_allclose(metrics[name], tensor.numpy(), atol=4e-6, err_msg=name)

        optimizer_names = {
            "encoder": "forward", "forward_map": "forward", "backward_map": "backward",
            "actor": "actor", "flow": "flow",
        }
        self.assertEqual(updated["optimizers"].keys(), optimizer_names.keys())
        for group, (count, first_moment, second_moment) in updated["optimizers"].items():
            optimizer = self.torch_agent.optimizers[optimizer_names[group]]
            module = getattr(self.torch_agent.online, group)
            torch_state = {
                f"{group}.{name}": optimizer.state[param] for name, param in module.named_parameters()
            }
            self.assertEqual({int(value["step"]) for value in torch_state.values()}, {int(count)})
            expected_first = networks.from_torch_state_dict({
                name: value["exp_avg"] for name, value in torch_state.items()
            })[group]
            expected_second = networks.from_torch_state_dict({
                name: value["exp_avg_sq"] for name, value in torch_state.items()
            })[group]
            self.assert_tree_close(first_moment, expected_first, atol=2e-6)
            self.assert_tree_close(second_moment, expected_second, atol=2e-7)
