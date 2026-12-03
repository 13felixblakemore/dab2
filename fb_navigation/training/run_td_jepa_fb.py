"""Train or evaluate the TD-JEPA paper's separate FB-FlowBC AntMaze baseline."""

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from fb_navigation.agents.td_jepa_fb import FBConfig, TDJEPAFBAgent
from fb_navigation.evaluation.td_jepa_fb_ogbench import (
    ANTMAZE_DATASET, EVALUATION_EPISODES, INFERENCE_SAMPLES, MAX_EPISODES, evaluate_antmaze, load_replay,
)


CHECKPOINT_FORMAT = "td_jepa_fb_flow_bc_v1"


@dataclass(frozen=True)
class RunConfig:
    output_dir: str
    dataset: str = ANTMAZE_DATASET
    seed: int = 3917
    num_train_steps: int = 1_000_000
    checkpoint_every_steps: int = 250_000
    eval_every_steps: int = 250_000
    log_every_updates: int = 10_000
    max_episodes: int = MAX_EPISODES
    num_eval_episodes: int = EVALUATION_EPISODES
    num_inference_samples: int = INFERENCE_SAMPLES
    fb: FBConfig = field(default_factory=FBConfig)

    def __post_init__(self):
        if self.dataset != ANTMAZE_DATASET:
            raise ValueError(f"This baseline runner supports {ANTMAZE_DATASET}")
        for name in (
            "num_train_steps", "checkpoint_every_steps", "eval_every_steps", "log_every_updates",
            "max_episodes", "num_eval_episodes", "num_inference_samples",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")

    @classmethod
    def from_dict(cls, values):
        return cls(**(values | {"fb": FBConfig(**values.get("fb", {}))}))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state(device):
    name, keys, pos, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, has_gauss, cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def save_checkpoint(path, agent, config, dataset_path, next_step):
    payload = {
        "format": CHECKPOINT_FORMAT, "config": asdict(config),
        "dataset_path": str(dataset_path.resolve()), "next_step": next_step,
        "obs_dim": agent.obs_dim, "action_dim": agent.action_dim, "model": agent.state_dict(),
        "optimizers": {name: optimizer.state_dict() for name, optimizer in agent.optimizers.items()},
        "rng": rng_state(agent.device),
    }
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path, device, *, resume=False, compile_losses=False):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Expected a {CHECKPOINT_FORMAT} checkpoint")
    config = RunConfig.from_dict(saved["config"])
    agent = TDJEPAFBAgent(
        saved["obs_dim"], saved["action_dim"], config.fb, device=device, compile_losses=compile_losses,
    )
    agent.load_state_dict(saved["model"])
    if resume:
        for name, optimizer in agent.optimizers.items():
            optimizer.load_state_dict(saved["optimizers"][name])
        restore_rng(saved["rng"], agent.device)
    return agent, config, saved["next_step"], Path(saved["dataset_path"])


def benchmark(agent, replay, config):
    return evaluate_antmaze(
        agent, replay, device=agent.device, num_episodes=config.num_eval_episodes,
        num_inference_samples=config.num_inference_samples,
    )


def write_report(path, report):
    # Exclusive creation protects saved evaluations, including on a repeat of a resume point.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def train(config, dataset_path, device, *, output_dir, resume, compile_losses):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment")
    output_dir.mkdir(parents=True, exist_ok=True)
    final = output_dir / "checkpoint_final.pt"
    if resume:
        checkpoints = sorted(output_dir.glob("checkpoint_step_*.pt"))
        if not final.exists() and not checkpoints:
            raise FileNotFoundError(f"No checkpoint to resume in {output_dir}")
    elif any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {output_dir}")

    replay = load_replay(dataset_path, max_episodes=config.max_episodes)
    torch.set_float32_matmul_precision("high")
    if resume:
        latest = final if final.exists() else checkpoints[-1]
        agent, saved_config, start, saved_dataset = load_checkpoint(
            latest, device, resume=True, compile_losses=compile_losses,
        )
        if saved_config != config or saved_dataset != dataset_path.resolve():
            raise ValueError("Resume requires the same preset, seed and replay path as the checkpoint")
        if final.exists():
            print(f"Training already complete at {final}")
            return
    else:
        seed_everything(config.seed)
        agent = TDJEPAFBAgent(
            replay.observations.shape[1], replay.actions.shape[1], config.fb,
            device=device, compile_losses=compile_losses,
        )
        start = 0
        write_report(output_dir / "config.json", asdict(config) | {"dataset_path": str(dataset_path.resolve())})

    # The reference uses inclusive step indices and benchmarks before the update at each milestone.
    for step in range(start, config.num_train_steps + 1):
        if step > start and step % config.checkpoint_every_steps == 0:
            save_checkpoint(output_dir / f"checkpoint_step_{step:07d}.pt", agent, config, dataset_path, step)
        if step % config.eval_every_steps == 0:
            scores = benchmark(agent, replay, config)
            path = output_dir / f"evaluation_step_{step:07d}.json"
            if not path.exists():
                write_report(path, scores)
        metrics = agent.update(replay.sample(config.fb.batch_size, generator=torch.default_generator, device=device))
        if step % config.log_every_updates == 0:
            print(f"step {step:,}  fb={metrics['fb_loss'].item():.6g}  actor={metrics['actor_loss'].item():.6g}",
                  flush=True)
    save_checkpoint(final, agent, config, dataset_path, config.num_train_steps + 1)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--dataset-path", type=Path, required=True, help="Raw NPZ or prepared episode directory")
    training.add_argument("--output-dir", type=Path, help="Defaults to the preset output directory plus the seed")
    training.add_argument("--seed", type=int, help="Override the preset seed")
    training.add_argument("--device", default="cuda")
    training.add_argument("--resume", action="store_true")
    training.add_argument("--eager", action="store_true", help="Disable PyTorch compilation")

    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--dataset-path", type=Path, required=True)
    evaluation.add_argument("--device", default="cuda")
    evaluation.add_argument("--output", type=Path, help="Write the report to a new JSON file")
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    device = torch.device(args.device)
    if args.command == "train":
        values = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if args.seed is not None:
            values["seed"] = args.seed
        config = RunConfig.from_dict(values)
        output_dir = args.output_dir or (Path(config.output_dir) / f"seed_{config.seed}")
        train(
            config, args.dataset_path, device, output_dir=output_dir, resume=args.resume,
            compile_losses=not args.eager,
        )
    else:
        agent, config, _, _ = load_checkpoint(args.checkpoint, device)
        torch.set_float32_matmul_precision("high")
        seed_everything(config.seed)
        replay = load_replay(args.dataset_path, max_episodes=config.max_episodes)
        report = benchmark(agent, replay, config)
        if args.output:
            write_report(args.output, report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
