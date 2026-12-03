import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import jax
import numpy as np
import torch

from fb_navigation.evaluation.td_jepa_fb_ogbench import (
    ANTMAZE_TASKS,
    AntMazeReplay,
    evaluate_antmaze,
    load_replay,
    relabel_antmaze_reward,
    reward_inference,
)
from fb_navigation.evaluation.td_jepa_fb_ogbench_jax import JaxAntMazeReplay, evaluate_antmaze_jax


class AntMazeReplayTests(unittest.TestCase):
    def test_raw_and_prepared_archives_align_actions_and_never_cross_boundaries(self):
        positions = np.array([0, 1, 2, 9, 11, 100, 101])
        observations = np.stack((positions, positions * 2), axis=1)
        actions = np.arange(7)[:, None]
        physics = observations * 10
        boundaries = np.array([0, 0, 1, 0, 1, 0, 0])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "raw.npz"
            episodes = root / "buffer"
            episodes.mkdir()
            np.savez(archive, observations=observations, actions=actions, qpos=physics, terminals=boundaries)
            for episode, start, end in [(0, 0, 2), (1, 3, 4)]:
                np.savez(
                    episodes / f"episode_{episode:06d}.npz",
                    observation=observations[start:end + 1],
                    action=np.concatenate((np.zeros((1, 1)), actions[start:end]), axis=0),
                    physics=physics[start:end + 1],
                    discount=np.ones((end + 1 - start, 1)),
                )
            for path in (archive, episodes):
                with self.subTest(path=path):
                    replay = load_replay(path)
                    order = np.argsort(replay.observations[:, 0])
                    np.testing.assert_array_equal(replay.observations[order], observations[[0, 1, 3]])
                    np.testing.assert_array_equal(replay.actions[order], actions[[0, 1, 3]])
                    np.testing.assert_array_equal(replay.next_observations[order], observations[[1, 2, 4]])
                    np.testing.assert_array_equal(replay.next_qpos[order], physics[[1, 2, 4]])
                    self.assertEqual(replay.observations.dtype, np.float32)
                    self.assertEqual(replay.actions.dtype, np.float32)
                    self.assertFalse(replay.terminated.any())
            self.assertEqual(len(load_replay(archive, max_episodes=1)), 2)
            reverse_glob_order = [episodes / f"episode_{i:06d}.npz" for i in (1, 0)]
            with patch.object(Path, "glob", return_value=iter(reverse_glob_order)):
                np.testing.assert_array_equal(
                    load_replay(episodes, max_episodes=1).observations, observations[3:4],
                )

            observed = replay.sample(12, generator=torch.Generator().manual_seed(3))
            indices = torch.randint(3, (12,), generator=torch.Generator().manual_seed(3)).numpy()
            for actual, source in zip(observed, (replay.observations, replay.actions, replay.next_observations,
                                                 replay.terminated), strict=True):
                np.testing.assert_array_equal(actual.numpy(), source[indices])

    def test_prepared_discount_controls_terminal_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            states = np.zeros((3, 2))
            np.savez(Path(directory) / "episode_000000_2.npz", observation=states, action=states,
                     physics=states, discount=np.array([0, 1, 0]))
            np.testing.assert_array_equal(load_replay(directory).terminated, [[False], [True]])

    def test_jax_replay_transfers_only_training_arrays_to_the_selected_device(self):
        frames = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        replay = AntMazeReplay(frames, np.zeros_like(frames), frames[::-1],
                              np.array([[False], [True]]), np.zeros_like(frames, dtype=np.float64))
        device = jax.devices("cpu")[0]
        placed = JaxAntMazeReplay.from_replay(replay, device)
        arrays = (replay.observations, replay.actions, replay.next_observations, replay.terminated)
        for actual, expected in zip(placed.training_arrays, arrays, strict=True):
            self.assertEqual(actual.device, device)
            self.assertEqual(actual.dtype, expected.dtype)
            np.testing.assert_array_equal(actual, expected)
        self.assertIsInstance(replay.next_qpos, np.ndarray)


class AntMazeEvaluationTests(unittest.TestCase):
    def test_shifted_reward_and_weighted_projection(self):
        pos = np.array([[2.0, 2.0, 80.0], [2.3, 2.4, 30.0], [2.0, 2.51, 0.0]])
        rewards = relabel_antmaze_reward(pos, [2.0, 2.0])
        np.testing.assert_array_equal(rewards, [[1.0], [1.0], [0.0]])

        class IdentityBackward:
            def embed_backward(self, obs):
                return obs

        obs = torch.tensor([[1.0, 2.0], [3.0, 1.0], [99.0, 99.0]], requires_grad=True)
        task = reward_inference(IdentityBackward(), obs, torch.from_numpy(rewards))
        expected = np.array([[4.0, 3.0]]) * np.sqrt(2.0) / 5.0
        np.testing.assert_allclose(task.numpy(), expected, rtol=1e-6)
        self.assertFalse(task.requires_grad)
        np.testing.assert_array_equal(
            reward_inference(IdentityBackward(), obs, torch.zeros((3, 1))).numpy(), np.zeros((1, 2)),
        )

    def test_five_fixed_tasks_with_mock_env_resets_and_successes(self):
        class FakeEnv:
            def __init__(self):
                self.unwrapped = self
                self.resets = []
                self.closed = False

            def reset(self, seed=None):
                self.resets.append(seed)
                self.step_count = 0
                return np.array([1, 2]), {}

            def step(self, action):
                self.step_count += 1
                return np.array([1, 2]), -1, False, self.step_count == 2, {"success": self.step_count == 1}

            def get_oracle_rep(self):
                return np.zeros(2)

            def close(self):
                self.closed = True

        class FakeAgent:
            def __init__(self):
                self.noise_calls = 0

            def embed_backward(self, obs):
                return obs

            def act(self, obs, task):
                np.testing.assert_allclose(task.numpy(), [[np.sqrt(2.0), 0.0]], rtol=1e-6)
                self.noise_calls += 1
                return torch.zeros((1, 2))

        class FakeJaxAgent:
            def __init__(self):
                self.noise_calls = 0
                self.inference_calls = 0

            def sample_indices(self, replay_size, count):
                self_test.assertEqual(replay_size, 1)
                return jax.device_put(np.zeros(count, dtype=np.int32))

            def reward_inference(self, next_observations, rewards):
                np.testing.assert_array_equal(next_observations, [[1.0, 0.0]] * 3)
                np.testing.assert_array_equal(rewards, [[1.0]] * 3)
                self.inference_calls += 1
                return jax.device_put(np.array([[np.sqrt(2.0), 0.0]], dtype=np.float32))

            def act(self, obs, task):
                self_test.assertEqual(obs.dtype, np.float32)
                np.testing.assert_array_equal(obs, [[1.0, 2.0]])
                np.testing.assert_allclose(task, [[np.sqrt(2.0), 0.0]], rtol=1e-6)
                self.noise_calls += 1
                return jax.device_put(np.zeros((1, 2), dtype=np.float32))

        self_test = self
        environments = []

        def make_env(name, *, env_only, **kwargs):
            env = FakeEnv()
            environments.append((name, env))
            return env

        utils = ModuleType("ogbench.utils")
        utils.make_env_and_datasets = make_env
        frames = np.array([[1.0, 0.0]], dtype=np.float32)
        replay = AntMazeReplay(np.zeros_like(frames), np.zeros_like(frames), frames,
                              np.zeros((1, 1), dtype=bool), np.zeros_like(frames))
        agent = FakeAgent()
        with patch.dict(sys.modules, {"ogbench": ModuleType("ogbench"), "ogbench.utils": utils}):
            score = evaluate_antmaze(agent, replay, device="cpu", num_episodes=2, num_inference_samples=3)
        self.assertEqual(tuple(score["tasks"]), ANTMAZE_TASKS)
        self.assertEqual(score["success_rate"], 1.0)
        self.assertEqual(score["reward_mean"], -2.0)
        self.assertEqual(agent.noise_calls, 20)
        self.assertEqual([name for name, _ in environments[::2]], list(ANTMAZE_TASKS))
        self.assertEqual([env.resets for _, env in environments[::2]], [[0, None, None]] * 5)
        self.assertEqual([env.resets for _, env in environments[1::2]], [[None]] * 5)
        self.assertTrue(all(env.closed for _, env in environments))

        environments.clear()
        jax_agent = FakeJaxAgent()
        with patch.dict(sys.modules, {"ogbench": ModuleType("ogbench"), "ogbench.utils": utils}):
            jax_score = evaluate_antmaze_jax(jax_agent, replay, num_episodes=2, num_inference_samples=3)
        self.assertEqual(jax_score, score)
        self.assertEqual(jax_agent.noise_calls, 20)
        self.assertEqual(jax_agent.inference_calls, 5)
        self.assertEqual([name for name, _ in environments[::2]], list(ANTMAZE_TASKS))
        self.assertTrue(all(env.closed for _, env in environments))
