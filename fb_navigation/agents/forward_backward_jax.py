"""JAX port of forward_backward.py (requires JAX and NumPy, no Flax/Optax).

The architecture, objectives, detach locations, Adam defaults, and explicit
target-update schedule match the PyTorch implementation. Random draws and
floating-point reductions are not bit-identical across frameworks.

For GPU training use device="cuda", buffer_device="cuda" and
update_networks(40), followed by soft_update_target_networks() at the same
frequency as the original. update_network() still returns a Python float;
update_networks() returns device losses without synchronizing on every step.
Embedding/export helpers also return device arrays; use jax.device_get when
host output is needed. Checkpoints use this module's format, not torch.save.
"""

import pickle
import random
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fb_navigation.environments.continuous_four_rooms_jax import sample_displacements


def _device(device):
    if isinstance(device, jax.Device):
        return device
    name, _, index = str(device).partition(":")
    backend = "gpu" if name in ("cuda", "gpu") else name
    return jax.devices(backend)[int(index or 0)]


def _array(value, device, dtype=jnp.float32):
    # Conversion on the selected device avoids an intermediate default-GPU copy
    # when constructing CPU replay storage.
    with jax.default_device(device):
        return jax.device_put(jnp.asarray(value, dtype=dtype), device)


def mask_action_scores(scores, action_mask):
    """Apply a boolean availability mask before argmax or softmax sampling."""
    return jnp.where(action_mask, scores, -jnp.inf)


class RadialBasisFunction2D:
    def __init__(self, x_bounds, y_bounds, dim, sigma, device="cpu"):
        self.dim, self.sigma, self.device = dim, sigma, device
        self.x_bounds, self.y_bounds = x_bounds, y_bounds
        self.XX, self.YY = np.meshgrid(
            np.linspace(*x_bounds, dim), np.linspace(*y_bounds, dim)
        )
        self.x_mu, self.y_mu = self.XX.ravel(), self.YY.ravel()
        target = _device(device)
        self.XX_t, self.YY_t = _array(self.XX, target), _array(self.YY, target)
        self.x_mu_t, self.y_mu_t = self.XX_t.ravel(), self.YY_t.ravel()

    def transform(self, A):
        # Arrays/tracers stay in JAX; NumPy callers retain the original host API.
        if isinstance(A, (jax.Array, jax.core.Tracer)):
            distance = (A[:, :1] - self.x_mu_t[None]) ** 2 + (
                A[:, 1:2] - self.y_mu_t[None]
            ) ** 2
            weights = jnp.exp(-distance / (2 * self.sigma**2))
            return weights / weights.sum(axis=1, keepdims=True)
        A = np.asarray(A)
        distance = (A[:, :1] - self.x_mu[None]) ** 2 + (
            A[:, 1:2] - self.y_mu[None]
        ) ** 2
        weights = np.exp(-distance / (2 * self.sigma**2))
        return weights / weights.sum(axis=1, keepdims=True)

    def inverse_transform(self, A):
        if isinstance(A, (jax.Array, jax.core.Tracer)):
            i, j = self._1d_index_to_2d_index(jnp.argmax(A, axis=1))
            return jnp.stack((self.XX_t[i, j], self.YY_t[i, j]), axis=1)
        i, j = self._1d_index_to_2d_index(np.argmax(np.asarray(A), axis=1))
        return np.column_stack((self.XX[i, j], self.YY[i, j]))

    def _1d_index_to_2d_index(self, index):
        return index // self.dim, index % self.dim


class IdentityFeaturiser:
    def transform(self, obs):
        return obs

    def inverse_transform(self, obs):
        return obs


@partial(jax.jit, donate_argnums=(0,))
def _insert(storage, index, batch):
    return jax.tree_util.tree_map(lambda a, b: a.at[index].set(b), storage, batch)


@partial(jax.jit, static_argnames=("batch_size",))
def _sample(storage, key, size, batch_size):
    idx = jax.random.randint(key, (batch_size,), 0, size)
    return jax.tree_util.tree_map(lambda a: a[idx], storage)


class ReplayBuffer:
    def __init__(self, size, obs_dim, n_actions, device="cuda", seed=0, *, continuous=False, action_dim=2):
        self.max_size, self.device = size, _device(device)
        self.ptr = self.size = 0
        self._host = self.device.platform == "cpu"
        self._rng = np.random.default_rng(seed)
        self._key = jax.device_put(jax.random.PRNGKey(seed), self.device)
        shapes = {"obs": (size, obs_dim), "action": (size,),
                  "obs_next": (size, obs_dim), "next_actions": (size, n_actions)}
        if continuous:
            shapes["action"] = (size, action_dim)
            del shapes["next_actions"]
        self.storage = {}
        for name, shape in shapes.items():
            dtype = np.int32 if name == "action" and not continuous else np.bool_ if name == "next_actions" else np.float32
            if self._host:
                self.storage[name] = np.zeros(shape, dtype=dtype)
            else:
                with jax.default_device(self.device):
                    self.storage[name] = jnp.zeros(shape, dtype=dtype)

    def __getattr__(self, name):
        if name in self.__dict__.get("storage", {}):
            return self.storage[name]
        raise AttributeError(name)

    def add(self, obs, action, obs_next, next_actions=None):
        batch = {"obs": [obs], "action": [action], "obs_next": [obs_next]}
        if "next_actions" in self.storage:
            batch["next_actions"] = [next_actions]
        self.add_batch(batch)

    def add_batch(self, batch):
        """Insert a batch with one dispatch/transfer rather than one per row."""
        count = len(batch["action"])
        if count == 0:
            return
        # If a batch exceeds capacity, only its last capacity entries survive.
        skip = max(0, count - self.max_size)
        index = (self.ptr + np.arange(skip, count)) % self.max_size
        if self._host:
            for name, value in batch.items():
                self.storage[name][index] = np.asarray(value)[skip:]
        else:
            values = {name: _array(value, self.device, self.storage[name].dtype)[skip:]
                      for name, value in batch.items()}
            self.storage = _insert(self.storage, _array(index, self.device, jnp.int32), values)
        self.ptr = (self.ptr + count) % self.max_size
        self.size = min(self.size + count, self.max_size)

    def sample(self, batch_size):
        if not self.size:
            raise ValueError("Cannot sample an empty replay buffer")
        if self._host:
            idx = self._rng.integers(self.size, size=batch_size)
            return {name: value[idx] for name, value in self.storage.items()}
        self._key, key = jax.random.split(self._key)
        return _sample(self.storage, key, self.size, batch_size)


def _init_mlp(key, sizes):
    # torch.nn.Linear initializes both weight and bias U(-1/sqrt(fan_in), ...).
    keys = jax.random.split(key, 2 * (len(sizes) - 1))
    return tuple({
        "weight": jax.random.uniform(keys[2*i], (din, dout), minval=-din**-0.5, maxval=din**-0.5),
        "bias": jax.random.uniform(keys[2*i+1], (dout,), minval=-din**-0.5, maxval=din**-0.5),
    } for i, (din, dout) in enumerate(zip(sizes[:-1], sizes[1:])))


def _mlp(params, x, activation):
    for layer in params[:-1]:
        x = activation(jnp.matmul(x, layer["weight"], precision=jax.lax.Precision.HIGHEST) + layer["bias"])
    return jnp.matmul(x, params[-1]["weight"], precision=jax.lax.Precision.HIGHEST) + params[-1]["bias"]


class BackwardNet:
    def __init__(self, obs_dim, embed_dim, hidden_dim, num_layers, key=None, *, activation=jax.nn.relu):
        self.activation = activation
        self.params = _init_mlp(jax.random.PRNGKey(0) if key is None else key,
                                [obs_dim] + [hidden_dim] * (num_layers + 1) + [embed_dim])

    def apply(self, params, x):
        return _mlp(params, x, self.activation)

    def __call__(self, x):
        return self.apply(self.params, x)

    forward = __call__


class ForwardNet:
    def __init__(self, obs_dim, n_actions, embed_dim, hidden_dim, num_layers, key=None, *, activation=jax.nn.relu):
        self.embed_dim, self.n_actions = embed_dim, n_actions
        self.activation = activation
        self.params = _init_mlp(jax.random.PRNGKey(0) if key is None else key,
                                [obs_dim + embed_dim] + [hidden_dim] * (num_layers + 1)
                                + [embed_dim * n_actions])

    def apply(self, params, obs, w):
        w = w / jnp.sqrt(1 + jnp.sum(w**2, axis=-1, keepdims=True) / self.embed_dim)
        features = jnp.concatenate((obs, w), axis=1)
        return _mlp(params, features, self.activation).reshape(-1, self.embed_dim, self.n_actions)

    def __call__(self, obs, w):
        return self.apply(self.params, obs, w)

    forward = __call__


class ContinuousForwardNet:
    def __init__(self, obs_dim, embed_dim, hidden_dim, num_layers, action_limit, key, action_dim=2,
                 *, activation=jax.nn.relu):
        self.embed_dim = embed_dim
        self.action_limit = action_limit
        self.action_dim = action_dim
        self.activation = activation
        self.params = _init_mlp(key, [obs_dim + embed_dim + action_dim]
                                + [hidden_dim] * (num_layers + 1) + [embed_dim])

    def apply(self, params, obs, w, action):
        w = w / jnp.sqrt(1 + jnp.sum(w**2, axis=-1, keepdims=True) / self.embed_dim)
        features = jnp.concatenate((obs, w, action / self.action_limit), axis=-1)
        return _mlp(params, features, self.activation)

    def apply_candidates(self, params, obs, w, actions):
        # Compute the state/task part of the first layer once per observation.
        w = w / jnp.sqrt(1 + jnp.sum(w**2, axis=-1, keepdims=True) / self.embed_dim)
        first = params[0]
        state_task = jnp.matmul(jnp.concatenate((obs, w), axis=-1), first["weight"][:-self.action_dim],
                                precision=jax.lax.Precision.HIGHEST)
        movement = jnp.matmul(actions / self.action_limit, first["weight"][-self.action_dim:],
                              precision=jax.lax.Precision.HIGHEST)
        hidden = self.activation(state_task[:, None, :] + movement[None, :, :] + first["bias"])
        return jnp.swapaxes(_mlp(params[1:], hidden, self.activation), -1, -2)


def _cauchy_ball(key, n, embed_dim, eps=1e-10, scale=0.5):
    gaussian_key, cauchy_key = jax.random.split(key)
    gaussian = jax.random.normal(gaussian_key, (n, embed_dim))
    gaussian /= jnp.linalg.norm(gaussian, axis=-1, keepdims=True) + eps
    return jnp.sqrt(float(embed_dim)) * gaussian * (scale * jax.random.cauchy(cauchy_key, (n, 1)))


def _clip(grads, max_norm):
    norm = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)))
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-6))
    return jax.tree_util.tree_map(lambda g: g * scale, grads)


def _adam(params, grads, optim, learning_rate, beta1=0.9, beta2=0.999, eps=1e-8):
    count, m, v = optim
    count += 1
    m = jax.tree_util.tree_map(lambda m, g: beta1*m + (1-beta1)*g, m, grads)
    v = jax.tree_util.tree_map(lambda v, g: beta2*v + (1-beta2)*g**2, v, grads)
    # Epsilon is outside sqrt, matching torch.optim.Adam (not AdamW).
    params = jax.tree_util.tree_map(
        lambda p, m, v: p - learning_rate * (m / (1 - beta1**count))
        / (jnp.sqrt(v / (1 - beta2**count)) + eps), params, m, v)
    return params, (count, m, v)


class FBLearner:
    def __init__(self, obs_dim, n_actions, embed_dim, learning_rate=1e-4,
                 discount_factor=0.99, reg_coef=1.0, temperature=200.0,
                 polyak_coef=0.95, batch_size=128, hidden_dim=128, num_layers=1,
                 buffer_size=1_000_000, device="cuda", buffer_device="cpu",
                 featuriser=None, max_grad_norm=None, zero_z_p=0.0, seed=0,
                 z_sampling="cauchy", goal_terminated=False, goal_threshold=0.1,
                 b_regularization="orthonormal", goal_norm="l2",
                 action_space="discrete", action_limit=0.05, continuous_action_samples=32,
                 *, adam_beta1=0.9, adam_beta2=0.999, adam_eps=1e-8, cauchy_scale=0.5,
                 action_dim=2, continuous_action_box=False, activation="relu",
                 lr_schedule="constant", lr_warmup_steps=0, lr_end_factor=0.1,
                 lr_schedule_steps=None, continuous_policy="sampled", actor_hidden_dim=256,
                 actor_num_layers=2, actor_learning_rate=None, actor_bc_coef=1.0,
                 actor_search_steps=0, actor_search_radius=0.2,
                 forward_hidden_dim=None, forward_num_layers=None,
                 backward_hidden_dim=None, backward_num_layers=None):
        architecture_overrides = {}
        for name, value, minimum in (
            ("forward_hidden_dim", forward_hidden_dim, 1),
            ("forward_num_layers", forward_num_layers, 0),
            ("backward_hidden_dim", backward_hidden_dim, 1),
            ("backward_num_layers", backward_num_layers, 0),
        ):
            if value is not None:
                if type(value) is not int or value < minimum:
                    raise ValueError(f"{name} must be an integer >= {minimum}")
                architecture_overrides[name] = value
        if action_space not in ("discrete", "continuous"):
            raise ValueError("action_space must be 'discrete' or 'continuous'")
        activations = {"relu": jax.nn.relu, "gelu": jax.nn.gelu}
        if activation not in activations:
            raise ValueError("activation must be 'relu' or 'gelu'")
        hidden_activation = activations[activation]
        if lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule must be 'constant' or 'cosine'")
        if type(lr_warmup_steps) is not int or lr_warmup_steps < 0:
            raise ValueError("lr_warmup_steps must be a nonnegative integer")
        if not 0 <= lr_end_factor <= 1:
            raise ValueError("lr_end_factor must be in [0, 1]")
        if lr_schedule == "cosine" and (
            type(lr_schedule_steps) is not int or lr_schedule_steps <= lr_warmup_steps
        ):
            raise ValueError("Cosine decay requires lr_schedule_steps greater than lr_warmup_steps")
        self.continuous = action_space == "continuous"
        if continuous_policy not in ("sampled", "actor"):
            raise ValueError("continuous_policy must be 'sampled' or 'actor'")
        self.use_actor = continuous_policy == "actor"
        if self.use_actor and not (self.continuous and continuous_action_box):
            raise ValueError("The learned actor requires continuous Box actions")
        if type(actor_hidden_dim) is not int or actor_hidden_dim < 1:
            raise ValueError("actor_hidden_dim must be a positive integer")
        if type(actor_num_layers) is not int or actor_num_layers < 1:
            raise ValueError("actor_num_layers must be a positive integer")
        if actor_learning_rate is not None and (not np.isfinite(actor_learning_rate) or actor_learning_rate <= 0):
            raise ValueError("actor_learning_rate must be finite and positive")
        if not np.isfinite(actor_bc_coef) or actor_bc_coef < 0:
            raise ValueError("actor_bc_coef must be finite and nonnegative")
        if type(actor_search_steps) is not int or actor_search_steps < 0:
            raise ValueError("actor_search_steps must be a nonnegative integer")
        if actor_search_steps and not self.use_actor:
            raise ValueError("Actor action search requires continuous_policy='actor'")
        if not 0 < actor_search_radius <= 2:
            raise ValueError("actor_search_radius must be in (0, 2]")
        self.action_dim = action_dim
        self.continuous_action_box = continuous_action_box
        self.action_limit = action_limit
        self.continuous_action_samples = continuous_action_samples
        self.environment_config = None
        if self.continuous:
            if type(action_dim) is not int or action_dim < 1:
                raise ValueError("action_dim must be a positive integer")
            if action_dim != 2 and not self.continuous_action_box:
                raise ValueError("Continuous displacement actions require action_dim=2")
            if not np.isfinite(action_limit) or action_limit <= 0:
                raise ValueError("action_limit must be finite and positive")
            if type(continuous_action_samples) is not int or continuous_action_samples < 2:
                raise ValueError("continuous_action_samples must be an integer >= 2")
            n_actions = None
        if goal_norm not in ("l2", "linf"):
            raise ValueError("goal_norm must be 'l2' or 'linf'")
        self.goal_norm = goal_norm
        if b_regularization not in ("orthonormal", "touati_continuous"):
            raise ValueError("Unknown B regularization mode")
        self.b_regularization = b_regularization
        if z_sampling not in ("cauchy", "replay"):
            raise ValueError("z_sampling must be 'cauchy' or 'replay'")
        self.z_sampling = z_sampling
        if not np.isfinite(goal_threshold) or goal_threshold <= 0:
            raise ValueError("goal_threshold must be finite and positive")
        if goal_terminated and z_sampling == "replay" and obs_dim != 2:
            raise ValueError("Goal termination expects raw (x, y) observations")
        self.goal_terminated = bool(goal_terminated)
        self.goal_threshold = float(goal_threshold)
        self.device = _device(device)
        self.n_actions, self.batch_size, self.embed_dim = n_actions, batch_size, embed_dim
        self.discount_factor, self.reg_coef = discount_factor, reg_coef
        self.temperature, self.polyak_coef = temperature, polyak_coef
        self.max_grad_norm, self.zero_z_p = max_grad_norm, zero_z_p
        self.learning_rate = learning_rate
        self.lr_schedule = lr_schedule
        self.lr_warmup_steps = lr_warmup_steps
        self.lr_end_factor = lr_end_factor
        self.lr_schedule_steps = lr_schedule_steps
        self.actor_learning_rate = learning_rate if actor_learning_rate is None else actor_learning_rate
        self.actor_bc_coef = actor_bc_coef
        self.actor_search_steps = actor_search_steps
        self.actor_search_radius = actor_search_radius
        self._hidden_activation = hidden_activation
        self.adam_beta1, self.adam_beta2, self.adam_eps = adam_beta1, adam_beta2, adam_eps
        self.cauchy_scale = cauchy_scale
        self.config = dict(obs_dim=obs_dim, n_actions=n_actions, embed_dim=embed_dim,
                           learning_rate=learning_rate, discount_factor=discount_factor,
                           reg_coef=reg_coef, temperature=temperature, polyak_coef=polyak_coef,
                           batch_size=batch_size, hidden_dim=hidden_dim, num_layers=num_layers,
                           buffer_size=buffer_size, max_grad_norm=max_grad_norm,
                           zero_z_p=zero_z_p, seed=seed, z_sampling=z_sampling,
                           goal_terminated=self.goal_terminated, goal_threshold=self.goal_threshold,
                           b_regularization=b_regularization, goal_norm=goal_norm,
                           adam_beta1=adam_beta1, adam_beta2=adam_beta2, adam_eps=adam_eps,
                           cauchy_scale=cauchy_scale, activation=activation,
                           lr_schedule=lr_schedule, lr_warmup_steps=lr_warmup_steps,
                           lr_end_factor=lr_end_factor, lr_schedule_steps=lr_schedule_steps,
                           **architecture_overrides)
        if self.continuous:
            self.config.update(action_space=action_space, action_limit=action_limit,
                               continuous_action_samples=continuous_action_samples)
            if action_dim != 2:
                self.config["action_dim"] = action_dim
            if continuous_action_box:
                self.config["continuous_action_box"] = True
            self.config["continuous_policy"] = continuous_policy
            if self.use_actor:
                self.config.update(actor_hidden_dim=actor_hidden_dim, actor_num_layers=actor_num_layers,
                                   actor_learning_rate=actor_learning_rate, actor_bc_coef=actor_bc_coef,
                                   actor_search_steps=actor_search_steps, actor_search_radius=actor_search_radius)
        self._python_rng = random.Random(seed)
        if isinstance(featuriser, RadialBasisFunction2D):
            featuriser = RadialBasisFunction2D(featuriser.x_bounds, featuriser.y_bounds,
                                             featuriser.dim, featuriser.sigma, self.device)
        self.featuriser = featuriser if featuriser is not None else IdentityFeaturiser()
        self.feature_size = obs_dim if featuriser is None else featuriser.dim**2
        forward_dimensions = (
            self.config.get("forward_hidden_dim", hidden_dim),
            self.config.get("forward_num_layers", num_layers),
        )
        backward_dimensions = (
            self.config.get("backward_hidden_dim", hidden_dim),
            self.config.get("backward_num_layers", num_layers),
        )
        with jax.default_device(self.device):
            key, fkey, bkey = jax.random.split(jax.random.PRNGKey(seed), 3)
            if self.continuous:
                self.forward_network = ContinuousForwardNet(
                    self.feature_size, embed_dim, *forward_dimensions, action_limit, fkey, action_dim,
                    activation=hidden_activation)
                self.forward_target_network = ContinuousForwardNet(
                    self.feature_size, embed_dim, *forward_dimensions, action_limit, fkey, action_dim,
                    activation=hidden_activation)
            else:
                self.forward_network = ForwardNet(
                    self.feature_size, n_actions, embed_dim, *forward_dimensions, fkey,
                    activation=hidden_activation)
                self.forward_target_network = ForwardNet(
                    self.feature_size, n_actions, embed_dim, *forward_dimensions, fkey,
                    activation=hidden_activation)
            self.backward_network = BackwardNet(
                self.feature_size, embed_dim, *backward_dimensions, bkey, activation=hidden_activation)
            self.backward_target_network = BackwardNet(
                self.feature_size, embed_dim, *backward_dimensions, bkey, activation=hidden_activation)
            params = dict(f=self.forward_network.params, b=self.backward_network.params)
            zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
            self.state = dict(params=params, target=params,
                              optim=(jnp.asarray(0, jnp.int32), zeros, zeros), key=key)
            if self.use_actor:
                key, actor_key = jax.random.split(key)
                actor_params = _init_mlp(actor_key, [self.feature_size + embed_dim]
                                         + [actor_hidden_dim] * actor_num_layers + [action_dim])
                actor_zeros = jax.tree_util.tree_map(jnp.zeros_like, actor_params)
                self.state.update(key=key, actor=dict(
                    params=actor_params, target=actor_params,
                    optim=(jnp.asarray(0, jnp.int32), actor_zeros, actor_zeros)))
        self.buffer = ReplayBuffer(buffer_size, obs_dim, n_actions, buffer_device, seed,
                                   continuous=self.continuous, action_dim=action_dim)
        # All changing parameters, optimizer state, RNG, and replay are explicit
        # JIT arguments, so compiled functions never capture stale model weights.
        self._train = jax.jit(self._train_impl)
        self._train_many = jax.jit(self._train_many_impl, static_argnums=(3,))
        self._soft_update = jax.jit(lambda target, params: jax.tree_util.tree_map(
            lambda t, p: (1-self.polyak_coef)*p + self.polyak_coef*t, target, params))
        self._embed_b = jax.jit(lambda p, x: self.backward_network.apply(p, self.featuriser.transform(x)))
        self._embed_f = jax.jit(lambda p, x, w, *a: self.forward_network.apply(p, self.featuriser.transform(x), w, *a))
        self._draw_w = jax.jit(
            partial(_cauchy_ball, embed_dim=embed_dim, scale=cauchy_scale), static_argnames=("n",),
        )
        self._act = jax.jit(lambda p, x, w, mask: jnp.argmax(mask_action_scores(jnp.einsum(
            "sda,sd->sa", self.forward_network.apply(p, self.featuriser.transform(x), w), w), mask), axis=1))
        self._export = jax.jit(self._export_impl)
        self._continuous_greedy = jax.jit(
            lambda p, x, w, key: self.select_displacements(p, self.featuriser.transform(x), w, key))
        if self.use_actor:
            self._actor_act = jax.jit(lambda actor, forward, x, w: self.actor_policy_actions(
                actor, forward, self.featuriser.transform(x), w))

    def _sync_networks(self):
        self.forward_network.params, self.backward_network.params = self.state["params"]["f"], self.state["params"]["b"]
        self.forward_target_network.params, self.backward_target_network.params = self.state["target"]["f"], self.state["target"]["b"]

    def update(self, obs, action, next_obs, terminal, next_actions=None):
        # As in the original, terminal is deliberately unused.
        if self.continuous:
            action = np.asarray(action, dtype=np.float32)
            if action.shape != (self.action_dim,) or not np.isfinite(action).all():
                raise ValueError(f"Expected a finite action with shape ({self.action_dim},)")
            magnitude = np.abs(action).max() if self.continuous_action_box else np.linalg.norm(action)
            if magnitude > self.action_limit * (1 + 1e-6):
                raise ValueError("Action exceeds action_limit")
            self.buffer.add(obs, action, next_obs)
        else:
            self.buffer.add(obs, action, next_obs, [a in next_actions for a in range(self.n_actions)])

    def _sample_continuous_actions(self, key, shape=()):
        if self.continuous_action_box:
            return jax.random.uniform(
                key, (*shape, self.action_dim), minval=-self.action_limit, maxval=self.action_limit,
            )
        return sample_displacements(key, self.action_limit, shape)

    def action_candidates(self, key):
        return self._sample_continuous_actions(key, (self.continuous_action_samples,))

    def actor_actions(self, params, features, tasks):
        tasks = jnp.broadcast_to(tasks, (features.shape[0], self.embed_dim))
        tasks = tasks / jnp.sqrt(1 + jnp.sum(tasks**2, axis=-1, keepdims=True) / self.embed_dim)
        inputs = jnp.concatenate((features, tasks), axis=-1)
        return self.action_limit * jnp.tanh(_mlp(params, inputs, self._hidden_activation))

    def actor_policy_actions(self, actor_params, forward_params, features, tasks):
        """Refine the actor's action within a local box using the FB score."""
        actions = self.actor_actions(actor_params, features, tasks)
        if not self.actor_search_steps:
            return actions

        tasks = jnp.broadcast_to(tasks, (features.shape[0], self.embed_dim))
        # A positive per-task scaling preserves each row's action ranking.
        weights = tasks / jnp.maximum(jnp.max(jnp.abs(tasks), axis=-1, keepdims=True), 1)
        radius = self.actor_search_radius * self.action_limit
        lower = jnp.maximum(actions - radius, -self.action_limit)
        upper = jnp.minimum(actions + radius, self.action_limit)

        def score(actions):
            embeddings = self.forward_network.apply(forward_params, features, tasks, actions)
            return jnp.sum(embeddings * weights, axis=-1)

        def objective(actions):
            values = score(actions)
            return values.sum(), values

        value_and_grad = jax.value_and_grad(objective, has_aux=True)

        def step(_, actions):
            (_, current), gradient = value_and_grad(actions)
            norm = jnp.maximum(jnp.max(jnp.abs(gradient), axis=-1, keepdims=True), 1e-8)
            delta = (0.08 * self.action_limit) * gradient / norm
            full = jnp.clip(actions + delta, lower, upper)
            short = jnp.clip(actions + delta / 4, lower, upper)
            options = jnp.stack((actions, full, short), axis=1)
            values = jnp.stack((current, score(full), score(short)), axis=1)
            return options[jnp.arange(len(actions)), values.argmax(axis=1)]

        return jax.lax.fori_loop(0, self.actor_search_steps, step, actions)

    def _actor_loss(self, actor_params, forward_params, transitions, tasks):
        features = self.featuriser.transform(transitions["obs"])
        actions = self.actor_actions(actor_params, features, tasks)
        f = self.forward_network.apply(forward_params, features, tasks, actions)
        q = jnp.sum(f * tasks, axis=-1)
        # Keep the BC weight interpretable as the scale of FB values changes.
        scale = jax.lax.stop_gradient(jnp.maximum(jnp.mean(jnp.abs(q)), 1.0))
        bc = jnp.mean(((actions - transitions["action"]) / self.action_limit)**2)
        return -jnp.mean(q) / scale + self.actor_bc_coef * bc

    def forward_candidates(self, params, features, tasks, actions):
        """Return (batch, embedding, candidates) for shared displacement proposals."""
        return self.forward_network.apply_candidates(params, features, tasks, actions)

    def select_displacements(self, params, features, tasks, key, *, softmax=False, temperature=None):
        proposal_key, policy_key = jax.random.split(key)
        actions = self.action_candidates(proposal_key)
        f = self.forward_candidates(params, features, tasks, actions)
        scores = jnp.einsum("bda,bd->ba", f, tasks)
        temperature = self.temperature if temperature is None else temperature
        indices = (jax.random.categorical(policy_key, scores / temperature)
                   if softmax else jnp.argmax(scores, axis=-1))
        return actions[indices]

    def continuous_policy_embedding(self, params, policy_params, features, tasks, key,
                                    *, temperature=None, proposal_sets=4):
        """Estimate the policy-averaged embedding over independent proposal sets."""
        def average(proposal_key):
            actions = self.action_candidates(proposal_key)
            f = self.forward_candidates(params, features, tasks, actions)
            policy_f = (f if params is policy_params
                        else self.forward_candidates(policy_params, features, tasks, actions))
            scores = jnp.einsum("bda,bd->ba", policy_f, tasks)
            if temperature is None:
                selected = jnp.argmax(scores, axis=-1)
                return jnp.take_along_axis(f, selected[:, None, None], axis=-1).squeeze(-1)
            weights = jax.nn.softmax(scores / temperature, axis=-1)
            return jnp.einsum("bda,ba->bd", f, weights)

        return jax.lax.map(average, jax.random.split(key, proposal_sets)).mean(axis=0)

    def _mask_goal_bootstrap(self, z_next, next_obs, goal_obs, zero):
        """Mask entire rows on next-state entry; zero tasks remain continuing.

        This uses raw coordinates and the configured goal norm, before RBFs. It is
        only a pre-entry stopped-measure equation for starts outside the goal;
        the unchanged immediate term does not implement a zero boundary at g.
        """
        if self.goal_terminated and self.z_sampling == "replay":
            if goal_obs is None:
                raise ValueError("Goal-terminated replay tasks require raw goal coordinates")
            if goal_obs.shape != next_obs.shape or next_obs.shape[-1] != 2:
                raise ValueError("Expected matching (batch, 2) next-state and goal coordinates")
            if self.goal_norm == "linf":
                goal_reached = jnp.all(jnp.abs(next_obs-goal_obs) <= self.goal_threshold, axis=-1)
            else:
                goal_reached = jnp.sum((next_obs-goal_obs)**2, axis=-1) <= self.goal_threshold**2
            goal_reached = goal_reached & (~zero)
            return jnp.where(goal_reached[:, None], 0.0, z_next)
        return z_next

    def _loss(self, params, target, transitions, other, w, zero, goal_obs=None,
              return_components=False, action_key=None, actor_target=None):
        obs = self.featuriser.transform(transitions["obs"])
        obs_next = self.featuriser.transform(transitions["obs_next"])
        obs_other = self.featuriser.transform(other["obs"])
        stop = jax.lax.stop_gradient
        if self.use_actor:
            next_action = stop(self.actor_policy_actions(actor_target, target["f"], obs_next, w))
            f_next = self.forward_network.apply(target["f"], obs_next, w, next_action)
            pi = None
        else:
            if self.continuous:
                actions = self.action_candidates(jax.random.PRNGKey(0) if action_key is None else action_key)
                f_next_all = self.forward_candidates(target["f"], obs_next, w, actions)
            else:
                f_next_all = self.forward_network.apply(target["f"], obs_next, w)
            z_policy = jnp.einsum("sda,sd->sa", f_next_all, w)
            z_policy = jnp.where(zero[:, None], 0.0, z_policy)
            logits = z_policy / self.temperature
            if not self.continuous:
                logits = jnp.where(transitions["next_actions"], logits, -jnp.inf)
            pi = jax.nn.softmax(logits, axis=-1)
            f_next = jnp.einsum("sda,sa->sd", f_next_all, pi)
        b_next = self.backward_network.apply(target["b"], obs_other)
        z_next = stop(jnp.matmul(f_next, b_next.T, precision=jax.lax.Precision.HIGHEST))
        z_next = self._mask_goal_bootstrap(z_next, transitions["obs_next"], goal_obs, zero)
        if self.continuous:
            f = self.forward_network.apply(params["f"], obs, w, transitions["action"])
        else:
            f_all = self.forward_network.apply(params["f"], obs, w)
            f = jnp.take_along_axis(f_all, transitions["action"][:, None, None], axis=-1).squeeze(-1)
        b = self.backward_network.apply(params["b"], obs)
        b_other = self.backward_network.apply(params["b"], obs_other)
        z_diag = jnp.sum(f*b, axis=1)
        z = jnp.matmul(f, b_other.T, precision=jax.lax.Precision.HIGHEST)

        fb_loss = 0.5*jnp.mean((z-self.discount_factor*z_next)**2) - z_diag.mean()
        b_b_other = jnp.matmul(b, b_other.T, precision=jax.lax.Precision.HIGHEST)
        b_b_other_detach = jnp.matmul(b, stop(b_other).T, precision=jax.lax.Precision.HIGHEST)
        b_b_detach = jnp.sum(b*stop(b), axis=1)
        reg_loss = jnp.mean(b_b_other_detach*stop(b_b_other)) - b_b_detach.mean()
        if self.b_regularization == "touati_continuous":
            # Exact released continuous_world_modules/fb_agent.py expression.
            # (batch,) broadcasts over COLUMNS of (batch, batch).
            reg_loss = jnp.mean(b_b_detach*stop(b_b_other)) - b_b_other_detach.mean()
        total = fb_loss + self.reg_coef*reg_loss
        if return_components:
            entropy = (jnp.zeros_like(total) if pi is None
                       else -jnp.mean(jnp.sum(jax.scipy.special.xlogy(pi, pi), axis=-1)))
            return dict(total=total, fb=fb_loss, regularization=reg_loss,
                        td=0.5*jnp.mean((z-self.discount_factor*z_next)**2),
                        immediate=-z_diag.mean(),
                        entropy=entropy,
                        b_norm=jnp.mean(jnp.linalg.norm(b, axis=-1)),
                        f_norm=jnp.mean(jnp.linalg.norm(f, axis=-1)))
        return total

    def _training_tasks(self, params, key, goal_obs=None):
        if self.z_sampling == "replay":
            if goal_obs is None:
                raise ValueError("Replay task sampling requires independent goal observations")
            return jax.lax.stop_gradient(self.backward_network.apply(
                params["b"], self.featuriser.transform(goal_obs)))
        return _cauchy_ball(key, self.batch_size, self.embed_dim, scale=self.cauchy_scale)

    def _learning_rate_at(self, step, base_rate=None):
        """Return the rate for the next Adam update given the completed update count."""
        rate = self.learning_rate if base_rate is None else base_rate
        if self.lr_schedule == "cosine":
            start = max(0, self.lr_warmup_steps - 1)
            span = max(1, self.lr_schedule_steps - 1 - start)
            progress = jnp.clip((step - start) / span, 0.0, 1.0)
            cosine = 0.5 * (1.0 + jnp.cos(np.pi * progress))
            rate *= self.lr_end_factor + (1.0 - self.lr_end_factor) * cosine
        if self.lr_warmup_steps:
            warmup = jnp.minimum((step + 1) / self.lr_warmup_steps, 1.0)
            rate *= warmup
        return rate

    def _train_impl(self, state, transitions, other, goal_obs=None):
        action_key = None
        if self.continuous and not self.use_actor:
            key, wkey, zkey, action_key = jax.random.split(state["key"], 4)
        else:
            key, wkey, zkey = jax.random.split(state["key"], 3)
        w = self._training_tasks(state["params"], wkey, goal_obs)
        zero = jax.random.uniform(zkey, (self.batch_size,)) > (1-self.zero_z_p)
        w = jnp.where(zero[:, None], 0.0, w)
        loss, grads = jax.value_and_grad(self._loss)(
            state["params"], state["target"], transitions, other, w, zero, goal_obs, action_key=action_key,
            actor_target=state["actor"]["target"] if self.use_actor else None)
        if self.max_grad_norm is not None:
            grads = {name: _clip(value, self.max_grad_norm) for name, value in grads.items()}
        params, optim = _adam(
            state["params"], grads, state["optim"], self._learning_rate_at(state["optim"][0]),
            self.adam_beta1, self.adam_beta2, self.adam_eps,
        )
        next_state = dict(state, params=params, optim=optim, key=key)
        if self.use_actor:
            actor = state["actor"]
            actor_loss, actor_grads = jax.value_and_grad(self._actor_loss)(
                actor["params"], params["f"], transitions, w)
            if self.max_grad_norm is not None:
                actor_grads = _clip(actor_grads, self.max_grad_norm)
            rate = self._learning_rate_at(actor["optim"][0], self.actor_learning_rate)
            actor_params, actor_optim = _adam(actor["params"], actor_grads, actor["optim"], rate,
                                            self.adam_beta1, self.adam_beta2, self.adam_eps)
            next_state["actor"] = dict(actor, params=actor_params, optim=actor_optim)
            loss = jnp.where(jnp.isfinite(actor_loss), loss, jnp.nan)
        return next_state, loss

    def update_network(self, return_device_loss=False):
        transitions = {k: _array(v, self.device, v.dtype) for k, v in self.buffer.sample(self.batch_size).items()}
        other = self.buffer.sample(self.batch_size)
        other = {"obs": _array(other["obs"], self.device)}
        goal_obs = (_array(self.buffer.sample(self.batch_size)["obs"], self.device)
                    if self.z_sampling == "replay" else None)
        self.state, loss = self._train(self.state, transitions, other, goal_obs)
        self._sync_networks()
        return loss if return_device_loss else float(loss)

    def _train_many_impl(self, state, storage, size, num_updates):
        def body(state, _):
            if self.z_sampling == "replay":
                key, k1, k2, kg = jax.random.split(state["key"], 4)
                goal_obs = storage["obs"][jax.random.randint(kg, (self.batch_size,), 0, size)]
            else:
                key, k1, k2 = jax.random.split(state["key"], 3)
                goal_obs = None
            idx = jax.random.randint(k1, (self.batch_size,), 0, size)
            other_idx = jax.random.randint(k2, (self.batch_size,), 0, size)
            transitions = jax.tree_util.tree_map(lambda a: a[idx], storage)
            other = {"obs": storage["obs"][other_idx]}
            return self._train_impl(dict(state, key=key), transitions, other, goal_obs)
        return jax.lax.scan(body, state, None, length=num_updates)

    def update_networks(self, num_updates):
        """Run consecutive updates without changing the target-update schedule.

        GPU replay is sampled inside a single compiled scan. CPU replay keeps
        sampling on the host and transfers only minibatches (never the full
        buffer). Returned losses remain on the learner device.
        """
        if num_updates < 1:
            raise ValueError("num_updates must be positive")
        if not self.buffer.size:
            raise ValueError("Cannot sample an empty replay buffer")
        if self.buffer.device == self.device and not self.buffer._host:
            self.state, losses = self._train_many(self.state, self.buffer.storage, self.buffer.size, num_updates)
            self._sync_networks()
            return losses
        return jnp.stack([self.update_network(return_device_loss=True) for _ in range(num_updates)])

    def soft_update_target_networks(self):
        self.state = dict(self.state, target=self._soft_update(self.state["target"], self.state["params"]))
        if self.use_actor:
            actor = self.state["actor"]
            self.state["actor"] = dict(actor, target=self._soft_update(actor["target"], actor["params"]))
        self._sync_networks()

    def sample_cauchy_ball(self, n, eps=1e-10):
        key, draw_key = jax.random.split(self.state["key"])
        self.state = dict(self.state, key=key)
        return self._draw_w(draw_key, n=n, eps=eps)

    def sample_task_vectors(self, n):
        """Draw from the configured task distribution; replay mode needs data.

        No renormalisation is applied. zero_z_p is applied separately in training.
        """
        if self.z_sampling == "cauchy":
            return self.sample_cauchy_ball(n)
        obs = _array(self.buffer.sample(n)["obs"], self.device)
        return jax.lax.stop_gradient(self._embed_b(self.state["params"]["b"], obs))

    def embed_B(self, obs):
        return self._embed_b(self.state["params"]["b"], _array(obs, self.device))

    def embed_F(self, obs, z=None, action=None):
        obs = jnp.atleast_2d(_array(obs, self.device))
        z = _array(np.zeros((obs.shape[0], self.embed_dim)), self.device) if z is None else _array(z, self.device)
        if self.continuous:
            if action is None:
                raise ValueError("Continuous embed_F requires one action per observation")
            action = jnp.atleast_2d(_array(action, self.device))
            if action.shape != (obs.shape[0], self.action_dim):
                raise ValueError(f"Expected actions of shape (batch, {self.action_dim})")
            return self._embed_f(self.state["params"]["f"], obs, z, action)
        f = self._embed_f(self.state["params"]["f"], obs, z)
        if action is None:
            return f
        action = jnp.atleast_1d(_array(action, self.device, jnp.int32))
        return f[jnp.arange(len(action)), :, action]

    def _export_impl(self, params, observations, available_actions, actor_target=None):
        obs = self.featuriser.transform(observations)
        tasks = jnp.zeros((obs.shape[0], self.embed_dim))
        if self.use_actor:
            actions = self.actor_actions(actor_target, obs, tasks)
            f_mean = self.forward_network.apply(params["f"], obs, tasks, actions)
        elif self.continuous:
            actions = self.action_candidates(jax.random.PRNGKey(0))
            f_mean = self.forward_candidates(params["f"], obs, tasks, actions).mean(axis=-1)
        else:
            f = self.forward_network.apply(params["f"], obs, tasks)
            f_mean = (f*available_actions[:, None, :]).sum(axis=2) / jnp.maximum(available_actions.sum(axis=1, keepdims=True), 1)
        b = self.backward_network.apply(params["b"], obs)
        return jnp.maximum(jnp.matmul(f_mean, b.T, precision=jax.lax.Precision.HIGHEST), 0.0)

    def export_sr(self, observations, available_actions=None):
        observations = _array(observations, self.device)
        assert observations.ndim == 2, "export_sr is batch-only: expects (n, obs_dim) with n >= 2"
        mask = None if self.continuous else _array(available_actions, self.device, jnp.bool_)
        actor_target = self.state["actor"]["target"] if self.use_actor else None
        return self._export(self.state["params"], observations, mask, actor_target)

    def act(self, obs, w, target_network=False, available_actions=None, action_mask=None, *, key=None):
        """Masked greedy actions; absent a mask, all actions are available.

        available_actions is a shared list of action IDs. action_mask accepts
        boolean (n_actions,) or (batch, n_actions) masks. Supply only one.
        """
        if available_actions is not None and action_mask is not None:
            raise ValueError("Supply available_actions or action_mask, not both")
        obs = jnp.atleast_2d(_array(obs, self.device))
        if self.continuous:
            if available_actions is not None or action_mask is not None:
                raise ValueError("Continuous actions do not use discrete action masks")
            tasks = jnp.atleast_2d(_array(w, self.device))
            if self.use_actor:
                actor = self.state["actor"]
                source = "target" if target_network else "params"
                return self._actor_act(actor[source], self.state[source]["f"], obs, tasks)
            if key is None:
                key = jax.random.PRNGKey(self._python_rng.getrandbits(32))
            params = self.state["target" if target_network else "params"]["f"]
            return self._continuous_greedy(params, obs, tasks, jax.device_put(key, self.device))
        if available_actions is not None:
            ids = np.asarray(available_actions)
            if ids.size == 0 or ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= self.n_actions)):
                raise ValueError("available_actions must contain valid action IDs")
            action_mask = np.zeros(self.n_actions, dtype=bool)
            action_mask[ids] = True
        if action_mask is None:
            action_mask = np.ones(self.n_actions, dtype=bool)
        mask = np.asarray(action_mask, dtype=bool)
        if mask.shape not in ((self.n_actions,), (obs.shape[0], self.n_actions)) or not np.all(mask.any(axis=-1)):
            raise ValueError("Each observation needs at least one available action in a correctly shaped mask")
        params = self.state["target" if target_network else "params"]["f"]
        return self._act(params, obs, _array(w, self.device), _array(mask, self.device, jnp.bool_))

    def act_e_greedy(self, obs, g, available_actions=None, epsilon=0.2, target_network=False):
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must lie in [0, 1]")
        if self.continuous:
            if available_actions is not None:
                raise ValueError("Continuous actions do not use discrete action masks")
            if not self.use_actor and self._python_rng.random() < epsilon:
                key = jax.random.PRNGKey(self._python_rng.getrandbits(32))
                return self._sample_continuous_actions(key)
            return self.act(obs, g, target_network=target_network)[0]
        if available_actions is not None:
            ids = np.asarray(available_actions)
            if ids.size == 0 or ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= self.n_actions)):
                raise ValueError("available_actions must contain valid action IDs")
        if self._python_rng.random() < epsilon:
            return self._python_rng.choice(range(self.n_actions) if available_actions is None else available_actions)
        return int(self.act(obs, g, target_network=target_network, available_actions=available_actions).item())

    def save(self, path):
        """Save parameters, targets, Adam moments, config and RNG (not replay).

        As with the original checkpoint loader, load only trusted files.
        """
        feature = None
        if isinstance(self.featuriser, RadialBasisFunction2D):
            feature = dict(x_bounds=self.featuriser.x_bounds, y_bounds=self.featuriser.y_bounds,
                           dim=self.featuriser.dim, sigma=self.featuriser.sigma)
        elif not isinstance(self.featuriser, IdentityFeaturiser):
            raise TypeError("Checkpointing supports IdentityFeaturiser and RadialBasisFunction2D")
        checkpoint = dict(format="forward_backward_jax_v1", config=self.config, featuriser=feature,
                          state=jax.device_get(self.state), python_rng=self._python_rng.getstate())
        if self.environment_config is not None:
            checkpoint["environment"] = self.environment_config
        with Path(path).open("wb") as stream:
            pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def from_checkpoint(cls, path, device="cpu", buffer_device="cpu"):
        with Path(path).open("rb") as stream:
            checkpoint = pickle.load(stream)
        if checkpoint["format"] != "forward_backward_jax_v1":
            raise ValueError("Expected a forward_backward_jax checkpoint")
        feature = checkpoint["featuriser"]
        learner = cls(**checkpoint["config"], device=device, buffer_device=buffer_device,
                      featuriser=None if feature is None else RadialBasisFunction2D(**feature, device=device))
        learner.state = jax.device_put(checkpoint["state"], learner.device)
        learner.environment_config = checkpoint.get("environment")
        learner._python_rng.setstate(checkpoint["python_rng"])
        learner._sync_networks()
        return learner
