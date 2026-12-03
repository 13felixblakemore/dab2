"""JAX adapters for the shared AntMaze replay and benchmark protocol."""

from dataclasses import dataclass

import jax
import numpy as np

from fb_navigation.evaluation.td_jepa_fb_ogbench import (
    EVALUATION_EPISODES,
    INFERENCE_SAMPLES,
    evaluate_antmaze_policy,
)


@dataclass(frozen=True)
class JaxAntMazeReplay:
    training_arrays: tuple[jax.Array, jax.Array, jax.Array, jax.Array]

    @classmethod
    def from_replay(cls, replay, device):
        """Transfer transition arrays once and leave reward relabeling physics on the host."""
        arrays = (replay.observations, replay.actions, replay.next_observations, replay.terminated)
        return cls(jax.device_put(arrays, device))


def evaluate_antmaze_jax(
    agent, replay, *, num_episodes=EVALUATION_EPISODES, num_inference_samples=INFERENCE_SAMPLES, env_seed=0,
):
    """Run the shared protocol with JAX replay sampling, reward inference, and actions."""
    def sample_indices(count):
        return np.asarray(jax.device_get(agent.sample_indices(len(replay), count)))

    def act(observation, task):
        obs = np.asarray(observation, dtype=np.float32)[None, :]
        return np.asarray(jax.device_get(agent.act(obs, task)))[0]

    return evaluate_antmaze_policy(
        replay, sample_indices=sample_indices, infer_task=agent.reward_inference, act=act,
        num_episodes=num_episodes, num_inference_samples=num_inference_samples, env_seed=env_seed,
    )
