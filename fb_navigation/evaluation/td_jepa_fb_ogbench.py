"""AntMaze replay and evaluation protocol for the TD-JEPA FB baseline.

Adapted from Meta Platforms, Inc. and affiliates' TD-JEPA OGBench
data and evaluation code (CC BY-NC 4.0).
https://github.com/facebookresearch/td_jepa/tree/840a745455a124f04a58ae7ee31d7d5054e381f5
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ANTMAZE_DATASET = "antmaze-medium-navigate-v0"
ANTMAZE_TASKS = tuple(f"antmaze-medium-navigate-singletask-task{i}-v0" for i in range(1, 6))
MAX_EPISODES = 1_000
EVALUATION_EPISODES = 10
INFERENCE_SAMPLES = 10_000


@dataclass(frozen=True)
class AntMazeReplay:
    observations: np.ndarray
    actions: np.ndarray
    next_observations: np.ndarray
    terminated: np.ndarray
    next_qpos: np.ndarray

    def __len__(self):
        return len(self.observations)

    def sample_indices(self, batch_size, *, generator=None):
        import torch

        return torch.randint(len(self), (batch_size,), generator=generator, device="cpu").numpy()

    def sample(self, batch_size, *, generator=None, device="cpu"):
        import torch

        indices = self.sample_indices(batch_size, generator=generator)
        return tuple(torch.as_tensor(array[indices], device=device) for array in (
            self.observations, self.actions, self.next_observations, self.terminated,
        ))


def load_replay(path, *, max_episodes=MAX_EPISODES):
    """Read a raw OGBench NPZ or a directory of official prepared episode NPZs."""
    if max_episodes < 1:
        raise ValueError("max_episodes must be positive")
    path = Path(path).expanduser()
    if path.is_dir():
        replay = _read_prepared_episodes(path, max_episodes)
    else:
        replay = _read_raw_archive(path, max_episodes)
    if not len(replay):
        raise ValueError(f"No transitions in the selected AntMaze episodes in {path}")
    return replay


def _read_raw_archive(path, max_episodes):
    with np.load(path, allow_pickle=False) as archive:
        expected = {"observations", "actions", "terminals", "qpos"}
        if missing := expected.difference(archive.files):
            raise ValueError(f"Raw AntMaze archive is missing fields: {', '.join(sorted(missing))}")
        observations = archive["observations"].astype(np.float32, copy=False)
        actions = archive["actions"].astype(np.float32, copy=False)
        qpos = archive["qpos"]
        terminal_rows = archive["terminals"].reshape(-1).astype(bool)
    _check_episode_arrays(observations, actions, qpos, terminal_rows, path)
    ends = np.flatnonzero(terminal_rows)[:max_episodes]
    # Raw terminal rows store only the last state, with a dummy action.
    # TD-JEPA's extraction uses them as boundaries and writes discount=1
    # on every valid transition, including transitions into the last state.
    last_end = ends[-1] if len(ends) else 0
    current_rows = np.flatnonzero(~terminal_rows[:last_end])
    next_rows = current_rows + 1
    return AntMazeReplay(
        observations[current_rows], actions[current_rows], observations[next_rows],
        np.zeros((len(current_rows), 1), dtype=bool), qpos[next_rows],
    )


def _read_prepared_episodes(path, max_episodes):
    files = list(path.glob("*.npz"))[:max_episodes]
    if not files:
        raise ValueError(f"No prepared episode archives in {path}")
    episodes = []
    for episode in files:
        with np.load(episode, allow_pickle=False) as archive:
            observations = archive["observation"].astype(np.float32, copy=False)
            actions = archive["action"].astype(np.float32, copy=False)
            qpos = archive["physics"]
            discount = archive["discount"].reshape(-1)
        _check_episode_arrays(observations, actions, qpos, discount, episode)
        if np.any((discount != 0) & (discount != 1)):
            raise ValueError(f"Prepared AntMaze episode has non-binary discount in {episode}")
        # In the prepared format each action and discount are attached to
        # the destination row. The initial frame's action is a dummy.
        episodes.append((observations[:-1], actions[1:], observations[1:], (discount[1:] == 0)[:, None], qpos[1:]))
    return AntMazeReplay(*(np.concatenate(parts) for parts in zip(*episodes)))


def _check_episode_arrays(observations, actions, qpos, markers, path):
    if (observations.ndim != 2 or actions.ndim != 2 or qpos.ndim != 2 or qpos.shape[1] < 2
            or not len(observations) or not len(observations) == len(actions) == len(qpos) == len(markers)):
        raise ValueError(f"Expected aligned proprioceptive observations, actions, physics and episode markers in {path}")


def relabel_antmaze_reward(next_qpos, goal_xy):
    """Shift the AntMaze sparse reward by +1, as in the proprio FB launcher."""
    distance = np.linalg.norm(next_qpos[:, :2] - np.asarray(goal_xy), axis=-1)
    return (distance <= 0.5).astype(np.float32)[:, None]


def reward_inference(agent, next_obs, reward):
    """Project the reward-weighted sum of next-state B embeddings onto the task sphere."""
    import torch
    from torch.nn.functional import normalize

    with torch.no_grad():
        embeddings = agent.embed_backward(next_obs)
        task = reward.reshape(1, -1) @ embeddings
        return math.sqrt(task.shape[-1]) * normalize(task, dim=-1)


def _goal_position(make_env, task):
    env = make_env(task, env_only=True)
    try:
        env.reset()
        return np.asarray(env.unwrapped.get_oracle_rep()).copy()
    finally:
        env.close()


def _rollout(env, act, task, episodes):
    returns, lengths, successes = [], [], []
    for _ in range(episodes):
        observation, info = env.reset()
        success = bool(info.get("success", False))
        total_reward, steps = 0.0, 0
        terminated = truncated = False
        while not (terminated or truncated):
            observation, reward, terminated, truncated, info = env.step(act(observation, task))
            success |= bool(info.get("success", False))
            total_reward += float(reward)
            steps += 1
        returns.append(total_reward)
        lengths.append(steps)
        successes.append(success)
    return {"reward": returns, "length": lengths, "success": successes}


def evaluate_antmaze(
    agent, replay, *, device, num_episodes=EVALUATION_EPISODES, num_inference_samples=INFERENCE_SAMPLES,
    env_seed=0, generator=None,
):
    """Infer one task for each fixed OGBench goal and score independent episodes."""
    import torch

    def sample_indices(count):
        return replay.sample_indices(count, generator=generator)

    def infer_task(next_observations, rewards):
        return reward_inference(
            agent, torch.as_tensor(next_observations, device=device), torch.as_tensor(rewards, device=device),
        )

    def act(observation, task):
        obs = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        return agent.act(obs, task).cpu().numpy()[0]

    with torch.no_grad():
        return evaluate_antmaze_policy(
            replay, sample_indices=sample_indices, infer_task=infer_task, act=act, num_episodes=num_episodes,
            num_inference_samples=num_inference_samples, env_seed=env_seed,
        )


def evaluate_antmaze_policy(
    replay, *, sample_indices, infer_task, act, num_episodes=EVALUATION_EPISODES,
    num_inference_samples=INFERENCE_SAMPLES, env_seed=0,
):
    """Apply the shared benchmark protocol to replay, inference, and policy callbacks."""
    if num_episodes < 1 or num_inference_samples < 1:
        raise ValueError("Evaluation episode and inference sample counts must be positive")
    from ogbench.utils import make_env_and_datasets

    results = {}
    for task_name in ANTMAZE_TASKS:
        env = make_env_and_datasets(task_name, env_only=True, height=64, width=64)
        try:
            env.reset(seed=env_seed)
            indices = sample_indices(num_inference_samples)
            goal = _goal_position(make_env_and_datasets, task_name)
            rewards = relabel_antmaze_reward(replay.next_qpos[indices], goal)
            task = infer_task(replay.next_observations[indices], rewards)
            metrics = _rollout(env, act, task, num_episodes)
            metrics.update(
                success_rate=float(np.mean(metrics["success"])),
                reward_mean=float(np.mean(metrics["reward"])),
                inference_nonzero_rewards=int(np.count_nonzero(rewards)),
            )
            results[task_name] = metrics
        finally:
            env.close()
    return {
        "dataset": ANTMAZE_DATASET,
        "episodes_per_task": num_episodes,
        "inference_samples_per_task": num_inference_samples,
        "environment_seed": env_seed,
        "success_rate": float(np.mean([item["success_rate"] for item in results.values()])),
        "reward_mean": float(np.mean([item["reward_mean"] for item in results.values()])),
        "tasks": results,
    }
