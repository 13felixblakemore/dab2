"""JAX-specific checkpoint and device handling for the shared FB runner."""

import pickle
import random
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import jax
import numpy as np

from fb_navigation.agents.td_jepa_fb_jax import JAXTDJEPAFBAgent
from fb_navigation.evaluation.td_jepa_fb_ogbench import load_replay
from fb_navigation.evaluation.td_jepa_fb_ogbench_jax import JaxAntMazeReplay, evaluate_antmaze_jax
from fb_navigation.training.run_td_jepa_fb import RunConfig, prepare_output, run_schedule, write_report


CHECKPOINT_FORMAT = "td_jepa_fb_flow_bc_jax_v1"


def save_checkpoint(path, agent, config, dataset_path, next_step):
    payload = {
        "format": CHECKPOINT_FORMAT, "config": asdict(config),
        "dataset_path": str(dataset_path.resolve()), "next_step": next_step,
        "obs_dim": agent.obs_dim, "action_dim": agent.action_dim,
        "state": jax.device_get(agent.state),
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
    }
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path, device, *, resume=False, compile_updates=True):
    """Restore a JAX checkpoint created by this project. Load only trusted files."""
    with path.open("rb") as stream:
        saved = pickle.load(stream)
    if saved.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Expected a {CHECKPOINT_FORMAT} checkpoint")
    config = RunConfig.from_dict(saved["config"])
    agent = JAXTDJEPAFBAgent(
        saved["obs_dim"], saved["action_dim"], config.fb, device=device,
        compile_updates=compile_updates, state=saved["state"],
    )
    if resume:
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
    return agent, config, saved["next_step"], Path(saved["dataset_path"])


def benchmark(agent, replay, config):
    return evaluate_antmaze_jax(
        agent, replay, num_episodes=config.num_eval_episodes,
        num_inference_samples=config.num_inference_samples,
    )


def train_jax(config, dataset_path, device, *, output_dir, resume, compile_updates):
    final, latest = prepare_output(output_dir, ".pkl", resume)
    replay = load_replay(dataset_path, max_episodes=config.max_episodes)
    with jax.default_matmul_precision("high"):
        if resume:
            agent, saved_config, start, saved_dataset = load_checkpoint(
                latest, device, resume=True, compile_updates=compile_updates,
            )
            if asdict(saved_config) != asdict(config) or saved_dataset != dataset_path.resolve():
                raise ValueError("Resume requires the same preset, seed and replay path as the checkpoint")
            if latest == final:
                print(f"Training already complete at {final}")
                return
        else:
            random.seed(config.seed)
            np.random.seed(config.seed)
            agent = JAXTDJEPAFBAgent(
                replay.observations.shape[1], replay.actions.shape[1], config.fb,
                seed=config.seed, device=device, compile_updates=compile_updates,
            )
            start = 0
            write_report(
                output_dir / "config.json",
                asdict(config) | {"dataset_path": str(dataset_path.resolve()), "backend": "jax"},
            )
        device_replay = JaxAntMazeReplay.from_replay(replay, agent.device)
        print(f"JAX device {agent.device}, {len(replay):,} replay transitions", flush=True)
        run_schedule(
            config, output_dir, final, start,
            update=lambda steps: agent.update_replay(device_replay.training_arrays, steps),
            evaluate=lambda: benchmark(agent, replay, config),
            save=lambda path, step: save_checkpoint(path, agent, config, dataset_path, step),
            block_updates=compile_updates,
        )


def evaluate_jax(checkpoint, dataset_path, device):
    agent, config, _, _ = load_checkpoint(checkpoint, device)
    random.seed(config.seed)
    np.random.seed(config.seed)
    agent.reset_rng(config.seed)
    replay = load_replay(dataset_path, max_episodes=config.max_episodes)
    with jax.default_matmul_precision("high"):
        return benchmark(agent, replay, config)
