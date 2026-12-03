"""Shared architecture and learning settings for the TD-JEPA FB baselines."""

from dataclasses import dataclass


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
