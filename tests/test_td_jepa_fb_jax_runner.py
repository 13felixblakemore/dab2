"""CPU-only JAX backend wiring and checkpoint checks."""

import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from fb_navigation.agents.td_jepa_fb_config import FBConfig
from fb_navigation.agents.td_jepa_fb_jax import JAXTDJEPAFBAgent, update_replay
from fb_navigation.training.run_td_jepa_fb import RunConfig, main, run_schedule
from fb_navigation.training.run_td_jepa_fb_jax import load_checkpoint, save_checkpoint


class JaxRunnerTests(unittest.TestCase):
    def test_compiled_replay_block_preserves_update_and_rng_order(self):
        config = FBConfig(
            latent_dim=3, state_dim=4, hidden_dim=8, batch_size=3, flow_steps=2,
            encoder_layers=1, forward_layers=1, backward_layers=1, actor_layers=1, flow_layers=1,
        )
        agent = JAXTDJEPAFBAgent(6, 2, config, seed=3917)
        obs = jnp.arange(30, dtype=jnp.float32).reshape(5, 6) / 10
        actions = obs[:, :2] / 3
        replay = (obs, actions, obs[::-1], jnp.asarray([[False], [False], [True], [False], [False]]))
        run = jax.jit(lambda state, steps: update_replay(state, replay, steps, config))
        combined, metrics = run(agent.state, 2)
        first, _ = run(agent.state, 1)
        split, split_metrics = run(first, 1)
        for a, b in zip(
            jax.tree_util.tree_leaves((combined, metrics)), jax.tree_util.tree_leaves((split, split_metrics)),
            strict=True,
        ):
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a, b)

    def test_checkpoint_restores_model_targets_optimizer_and_rng(self):
        config = RunConfig(
            output_dir="test", fb=FBConfig(hidden_dim=8, latent_dim=3, state_dim=4, batch_size=3),
        )
        agent = JAXTDJEPAFBAgent(6, 2, config.fb, seed=3917)
        obs = np.arange(6, dtype=np.float32)[None]
        task = agent.embed_backward(obs)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pkl"
            dataset_path = Path(directory) / "data.npz"
            save_checkpoint(path, agent, config, dataset_path, 10)
            draws = random.random(), np.random.random(), agent.sample_indices(17, 5), agent.act(obs, task)
            restored, settings, step, replay = load_checkpoint(path, "cpu", resume=True)
            self.assertEqual((settings, step, replay), (config, 10, dataset_path.resolve()))
            self.assertEqual(random.random(), draws[0])
            self.assertEqual(np.random.random(), draws[1])
            np.testing.assert_array_equal(restored.sample_indices(17, 5), draws[2])
            np.testing.assert_array_equal(restored.act(obs, task), draws[3])
            original, original_structure = jax.tree_util.tree_flatten(agent.state)
            loaded, loaded_structure = jax.tree_util.tree_flatten(restored.state)
            self.assertEqual(original_structure, loaded_structure)
            for a, b in zip(original, loaded, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_blocks_stop_at_the_same_log_eval_and_checkpoint_boundaries(self):
        config = RunConfig(
            output_dir="test", num_train_steps=13, checkpoint_every_steps=4, eval_every_steps=5,
            log_every_updates=3,
        )

        def schedule(directory, block, start):
            step = start
            events = []
            calls = []

            def update(count):
                nonlocal step
                calls.append(count)
                step += count
                return {"fb_loss": np.array(1.0), "actor_loss": np.array(2.0)}

            def evaluate():
                events.append(("evaluate", step))
                return {}

            def save(path, next_step):
                events.append((path.name, step, next_step))

            final = directory / "checkpoint_final.pkl"
            with patch("builtins.print") as logs:
                run_schedule(config, directory, final, start, update=update, evaluate=evaluate, save=save,
                             block_updates=block)
            return events, [call.args for call in logs.call_args_list], calls, step

        for start in (0, 4):
            with self.subTest(start=start), tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
                single = schedule(Path(a), False, start)
                batched = schedule(Path(b), True, start)
                self.assertEqual(single[:2], batched[:2])
                self.assertEqual(single[-1], batched[-1])
                self.assertGreater(max(batched[2]), 1)

    def test_cli_selects_jax_and_separates_output_directories(self):
        root = Path(__file__).resolve().parents[1]
        preset = root / "experiments/ogbench/td_jepa_fb/antmaze_a.json"
        with patch("fb_navigation.training.run_td_jepa_fb_jax.train_jax") as train:
            main(["train", "--config", str(preset), "--dataset-path", "maze.npz", "--backend", "jax"])
        config, dataset, device = train.call_args.args
        self.assertEqual((config.seed, dataset, device), (3917, Path("maze.npz"), "cuda"))
        self.assertEqual(train.call_args.kwargs["output_dir"],
                         Path("results/td_jepa_fb/antmaze_a/jax/seed_3917"))
        self.assertTrue(train.call_args.kwargs["compile_updates"])

        with patch("fb_navigation.training.run_td_jepa_fb_jax.evaluate_jax", return_value={}) as evaluate:
            main(["evaluate", "--checkpoint", "checkpoint.pkl", "--dataset-path", "maze.npz", "--backend", "jax"])
        evaluate.assert_called_once_with(Path("checkpoint.pkl"), Path("maze.npz"), "cuda")
