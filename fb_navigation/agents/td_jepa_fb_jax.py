"""JAX FB-FlowBC port of the pinned TD-JEPA AntMaze baseline.

Adapted from Meta Platforms, Inc. and affiliates' TD-JEPA FB agent at
https://github.com/facebookresearch/td_jepa/tree/840a745455a124f04a58ae7ee31d7d5054e381f5
under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
"""

import math
from functools import partial

import jax
import jax.numpy as jnp

from .forward_backward_jax import _device
from .td_jepa_fb_jax_networks import actor, backward_map, encode, flow, forward_map, init_networks, sphere


TARGET_NAMES = ("encoder", "forward_map", "backward_map")


def sample_tasks(params, next_obs, key, config):
    normal_key, permutation_key, mask_key = jax.random.split(key, 3)
    size = len(next_obs)
    noise = jax.random.normal(normal_key, (size, config.latent_dim), dtype=jnp.float32)
    permuted = jax.random.permutation(permutation_key, size)
    goals = sphere(backward_map(params, next_obs[permuted]))
    choose_goal = jax.random.bernoulli(mask_key, config.goal_ratio, (size, 1))
    return jax.lax.stop_gradient(jnp.where(choose_goal, goals, sphere(noise)))


def fb_objective(params, targets, obs, action, next_obs, terminated, z, next_noise, config):
    z = jax.lax.stop_gradient(z)
    next_action = actor(params["actor"], next_obs, z, next_noise)
    next_forward = forward_map(targets["forward_map"], encode(targets["encoder"], next_obs), z, next_action)
    next_backward = backward_map(targets["backward_map"], next_obs)
    target_measure = jax.lax.stop_gradient((next_forward @ next_backward.T).mean(axis=0))

    forward = forward_map(params["forward_map"], encode(params["encoder"], obs), z, action)
    backward = backward_map(params["backward_map"], next_obs)
    count = len(obs)
    off_diagonal = 1 - jnp.eye(count, dtype=backward.dtype)
    discount = config.discount * jnp.logical_not(terminated).reshape(count, 1)
    residual = forward @ backward.T - discount * target_measure
    fb_offdiag = jnp.square(residual * off_diagonal).sum() / (2 * count * (count - 1))
    fb_diag = -jnp.diagonal(residual, axis1=-2, axis2=-1).mean() * forward.shape[0]
    gram = backward @ backward.T
    orth_offdiag = jnp.square(gram * off_diagonal).sum() / (2 * count * (count - 1))
    orth_diag = -jnp.diag(gram).mean()
    orth_loss = orth_diag + orth_offdiag
    loss = fb_diag + fb_offdiag + config.ortho_coef * orth_loss
    return loss, dict(
        fb_loss=loss, fb_diag=fb_diag, fb_offdiag=fb_offdiag, orth_loss=orth_loss,
        orth_loss_diag=orth_diag, orth_loss_offdiag=orth_offdiag,
    )


def integrate_flow(params, obs, noise, steps):
    def euler(index, actions):
        time = jnp.full((len(obs), 1), index / steps, dtype=jnp.float32)
        return actions + flow(params, obs, actions, time) / steps

    result = jax.lax.fori_loop(0, steps, euler, noise)
    return jnp.clip(result, -1, 1)


def actor_objectives(params, obs, action, z, flow_noise, flow_time, actor_noise, config):
    z = jax.lax.stop_gradient(z)
    interpolated = (1 - flow_time) * flow_noise + flow_time * action
    velocity = action - flow_noise
    behaviour_loss = jnp.square(flow(params["flow"], obs, interpolated, flow_time) - velocity).mean()
    predicted = actor(params["actor"], obs, z, actor_noise)
    features = jax.lax.stop_gradient(encode(params["encoder"], obs))
    critic = jax.lax.stop_gradient(params["forward_map"])
    forward = forward_map(critic, features, z, predicted)
    q_values = (forward * z).sum(axis=-1)
    q_mean = q_values.mean(axis=0).mean()
    bc_error = jnp.zeros((), dtype=predicted.dtype)
    policy_loss = -q_mean
    if config.bc_coef > 0:
        labels = jax.lax.stop_gradient(integrate_flow(params["flow"], obs, actor_noise, config.flow_steps))
        bc_error = jnp.square(predicted - labels).mean()
        policy_loss = policy_loss / jax.lax.stop_gradient(jnp.abs(q_values).mean()) + config.bc_coef * bc_error
    return policy_loss, behaviour_loss, dict(q=q_mean, bc_error=bc_error)


def make_state(params, key):
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return dict(
        params=params, targets={name: params[name] for name in TARGET_NAMES},
        optimizers={name: (jnp.asarray(0, jnp.int32), zeros[name], zeros[name]) for name in params},
        key=key,
    )


def _adam(params, grads, optimizer, rate):
    count, first, second = optimizer
    count = count + 1
    first = jax.tree_util.tree_map(lambda m, g: 0.9 * m + 0.1 * g, first, grads)
    second = jax.tree_util.tree_map(lambda v, g: 0.999 * v + 0.001 * jnp.square(g), second, grads)
    # expm1 avoids cancellation in the float32 bias corrections at early steps.
    correction1 = -jnp.expm1(math.log(0.9) * count)
    correction2 = -jnp.expm1(math.log(0.999) * count)
    params = jax.tree_util.tree_map(
        lambda p, m, v: p - (rate / correction1) * m / (jnp.sqrt(v) / jnp.sqrt(correction2) + 1e-8),
        params, first, second,
    )
    return params, (count, first, second)


def update_with_draws(state, batch, z, next_noise, flow_noise, flow_time, actor_noise, config):
    """Perform FB Adam, actor/flow Adam, then the target EMA, using supplied draws."""
    obs, action, next_obs, terminated = batch
    params = dict(state["params"])
    optimizers = dict(state["optimizers"])
    (_, metrics), grads = jax.value_and_grad(fb_objective, has_aux=True)(
        params, state["targets"], obs, action, next_obs, terminated, z, next_noise, config,
    )
    for group, rate in (
        ("encoder", config.lr_f), ("forward_map", config.lr_f), ("backward_map", config.lr_b),
    ):
        params[group], optimizers[group] = _adam(params[group], grads[group], optimizers[group], rate)

    def policy_objective(online):
        policy_loss, behaviour_loss, actor_metrics = actor_objectives(
            online, obs, action, z, flow_noise, flow_time, actor_noise, config,
        )
        total = policy_loss + behaviour_loss
        return total, dict(actor_metrics, actor_loss=total, bc_flow_loss=behaviour_loss)

    (_, policy_metrics), grads = jax.value_and_grad(policy_objective, has_aux=True)(params)
    for group, rate in (("actor", config.lr_actor), ("flow", config.lr_flow)):
        params[group], optimizers[group] = _adam(params[group], grads[group], optimizers[group], rate)

    targets = {}
    for group in TARGET_NAMES:
        tau = config.target_tau_b if group == "backward_map" else config.target_tau_f
        targets[group] = jax.tree_util.tree_map(
            lambda t, p: (1 - tau) * t + tau * p, state["targets"][group], params[group],
        )
    return dict(params=params, targets=targets, optimizers=optimizers, key=state["key"]), metrics | policy_metrics


def update_batch(state, batch, config):
    key, task_key, next_key, flow_key, time_key, actor_key = jax.random.split(state["key"], 6)
    _, action, next_obs, _ = batch
    z = sample_tasks(state["params"]["backward_map"], next_obs, task_key, config)
    next_noise = jax.random.normal(next_key, action.shape, dtype=action.dtype)
    flow_noise = jax.random.normal(flow_key, action.shape, dtype=action.dtype)
    flow_time = jax.random.uniform(time_key, (len(action), 1), dtype=action.dtype)
    actor_noise = jax.random.normal(actor_key, action.shape, dtype=action.dtype)
    return update_with_draws(
        dict(state, key=key), batch, z, next_noise, flow_noise, flow_time, actor_noise, config,
    )


def update_replay(state, replay, steps, config):
    """Run a dynamic number of compiled updates on device-resident replay."""
    initial_metrics = {name: jnp.zeros((), dtype=replay[0].dtype) for name in ("fb_loss", "actor_loss")}

    def step(_, carry):
        state, _ = carry
        key, replay_key = jax.random.split(state["key"])
        rows = jax.random.randint(replay_key, (config.batch_size,), 0, len(replay[0]))
        state, metrics = update_batch(dict(state, key=key), tuple(array[rows] for array in replay), config)
        return state, {name: metrics[name] for name in initial_metrics}

    return jax.lax.fori_loop(0, steps, step, (state, initial_metrics))


@partial(jax.jit, static_argnames=("action_dim",))
def _policy(params, obs, z, key, action_dim):
    key, noise_key = jax.random.split(key)
    noise = jax.random.normal(noise_key, (len(obs), action_dim), dtype=z.dtype)
    return key, actor(params, obs, z, noise)


@jax.jit
def _inference(params, next_obs, rewards):
    return sphere(rewards.reshape(1, -1) @ backward_map(params, next_obs))


class JAXTDJEPAFBAgent:
    def __init__(self, obs_dim, action_dim, config, *, seed=0, device="cpu", compile_updates=True, state=None):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = _device(device)
        self.config = config
        if state is None:
            with jax.default_device(self.device):
                init_key, key = jax.random.split(jax.random.PRNGKey(seed))
                params = init_networks(
                    init_key, obs_dim, action_dim, latent_dim=config.latent_dim, state_dim=config.state_dim,
                    hidden_dim=config.hidden_dim, encoder_layers=config.encoder_layers,
                    forward_layers=config.forward_layers, backward_layers=config.backward_layers,
                    actor_layers=config.actor_layers, flow_layers=config.flow_layers,
                )
                self.state = make_state(params, key)
        else:
            self.state = jax.device_put(state, self.device)
        self._update = partial(update_batch, config=config)
        self._update_replay = partial(update_replay, config=config)
        self.compile_updates = compile_updates
        if compile_updates:
            self._update = jax.jit(self._update)
            self._update_replay = jax.jit(self._update_replay)

    def update(self, batch):
        self.state, metrics = self._update(self.state, jax.device_put(batch, self.device))
        return metrics

    def update_replay(self, replay, steps):
        with jax.disable_jit(not self.compile_updates):
            self.state, metrics = self._update_replay(self.state, replay, steps)
        return metrics

    def _next_key(self):
        key, draw_key = jax.random.split(self.state["key"])
        self.state = dict(self.state, key=key)
        return draw_key

    def reset_rng(self, seed):
        key = jax.device_put(jax.random.PRNGKey(seed), self.device)
        self.state = dict(self.state, key=key)

    def sample_indices(self, replay_size, count):
        return jax.device_get(jax.random.randint(self._next_key(), (count,), 0, replay_size))

    def reward_inference(self, next_obs, rewards):
        next_obs, rewards = jax.device_put((next_obs, rewards), self.device)
        return _inference(self.state["params"]["backward_map"], next_obs, rewards)

    def act(self, obs, z, *, mean=True):
        obs, z = jax.device_put((obs, z), self.device)
        key, action = _policy(self.state["params"]["actor"], obs, z, self.state["key"], self.action_dim)
        self.state = dict(self.state, key=key)
        return action

    def embed_backward(self, obs):
        return backward_map(self.state["params"]["backward_map"], jax.device_put(obs, self.device))

    def embed_forward(self, obs, z, action):
        obs, z, action = jax.device_put((obs, z, action), self.device)
        params = self.state["params"]
        return forward_map(params["forward_map"], encode(params["encoder"], obs), z, action)
