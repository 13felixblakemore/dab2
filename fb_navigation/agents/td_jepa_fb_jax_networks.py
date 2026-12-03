"""JAX networks for the proprioceptive TD-JEPA paper's FB + FlowBC baseline.

Reference: Bagatella et al., TD-JEPA (2025), facebookresearch/td_jepa
at 840a745455a124f04a58ae7ee31d7d5054e381f5. Reference code is copyright
Meta Platforms, Inc. and affiliates, licensed under CC BY-NC 4.0.
https://github.com/facebookresearch/td_jepa
"""

import math

import jax
import jax.numpy as jnp


def _init_linear(key, in_features, out_features, twin):
    if twin:
        init = jax.nn.initializers.orthogonal(math.sqrt(2))
        weights = jax.vmap(lambda k: init(k, (in_features, out_features), jnp.float32))(
            jax.random.split(key, 2)
        )
        bias = jnp.zeros((2, 1, out_features), dtype=jnp.float32)
    else:
        init = jax.nn.initializers.orthogonal()
        weights = init(key, (out_features, in_features), jnp.float32)
        bias = jnp.zeros(out_features, dtype=jnp.float32)
    return {"weight": weights, "bias": bias}


def _init_norm(width, twin):
    shape = (2, 1, width) if twin else (width,)
    return {"weight": jnp.ones(shape, jnp.float32), "bias": jnp.zeros(shape, jnp.float32)}


def _init_head(key, widths, *, twin=False, offset=0):
    sizes = tuple(zip(widths, widths[1:]))
    return {
        str(offset + 2 * i): _init_linear(layer_key, input_dim, output_dim, twin)
        for i, (layer_key, (input_dim, output_dim)) in enumerate(zip(jax.random.split(key, len(sizes)), sizes))
    }


def _init_spherical(key, obs_dim, out_dim, width, depth):
    if depth == 0:
        return {"net": _init_head(key, (obs_dim, out_dim))}
    in_key, head_key = jax.random.split(key)
    return {"net": {
        "0": _init_linear(in_key, obs_dim, width, False),
        "1": _init_norm(width, False),
        **_init_head(head_key, (width,) * depth + (out_dim,), offset=3),
    }}


def _init_embedding(key, in_dim, width, twin):
    first, second = jax.random.split(key)
    return {
        "0": _init_linear(first, in_dim, width, twin),
        "1": _init_norm(width, twin),
        "3": _init_linear(second, width, width // 2, twin),
    }


def init_networks(
    key, obs_dim, action_dim, *, latent_dim=50, state_dim=50, hidden_dim=512,
    encoder_layers=4, forward_layers=2, backward_layers=4, actor_layers=2, flow_layers=4,
):
    """Initialize the five online modules using reference gains and layer shapes."""
    (encoder_key, backward_key, forward_task_key, forward_action_key, forward_head_key,
     actor_task_key, actor_state_key, actor_head_key, flow_key) = jax.random.split(key, 9)
    return {
        "encoder": _init_spherical(encoder_key, obs_dim, state_dim, hidden_dim, encoder_layers),
        "backward_map": _init_spherical(backward_key, obs_dim, latent_dim, hidden_dim, backward_layers),
        "forward_map": {
            "embed_z": _init_embedding(forward_task_key, state_dim + latent_dim, hidden_dim, True),
            "embed_sa": _init_embedding(forward_action_key, state_dim + action_dim, hidden_dim, True),
            "Fs": _init_head(forward_head_key, (hidden_dim,) * (forward_layers + 1) + (latent_dim,), twin=True),
        },
        "actor": {
            "embed_z": _init_embedding(actor_task_key, obs_dim + latent_dim + action_dim, hidden_dim, False),
            "embed_s": _init_embedding(actor_state_key, obs_dim + action_dim, hidden_dim, False),
            "policy": _init_head(actor_head_key, (hidden_dim,) * (actor_layers + 1) + (action_dim,)),
        },
        "flow": {
            "net": _init_head(flow_key, (obs_dim + action_dim + 1,) + (hidden_dim,) * flow_layers + (action_dim,))
        },
    }


def _linear(params, inputs):
    weights = params["weight"]
    matrix = weights if weights.ndim == 3 else weights.T
    return inputs @ matrix + params["bias"]


def _layer_norm(params, inputs):
    centered = inputs - inputs.mean(axis=-1, keepdims=True)
    variance = jnp.mean(jnp.square(centered), axis=-1, keepdims=True)
    normalized = centered * jax.lax.rsqrt(variance + 1e-5)
    return normalized * params["weight"] + params["bias"]


def sphere(vectors):
    """Project each vector onto the sphere of radius sqrt(d)."""
    squared_norm = jnp.sum(jnp.square(vectors), axis=-1, keepdims=True)
    norm = jnp.sqrt(jnp.maximum(squared_norm, 1e-24))
    return math.sqrt(vectors.shape[-1]) * (vectors / norm)


def _head(params, inputs, activation, offset=0):
    for i in range(offset, offset + 2 * (len(params) - 1), 2):
        inputs = activation(_linear(params[str(i)], inputs))
    last_index = offset + 2 * (len(params) - 1)
    return _linear(params[str(last_index)], inputs)


def _spherical(params, obs):
    layers = params["net"]
    if "1" not in layers:
        return sphere(_linear(layers["0"], obs))
    first_hidden = jnp.tanh(_layer_norm(layers["1"], _linear(layers["0"], obs)))
    remaining = {k: v for k, v in layers.items() if k not in ("0", "1")}
    return sphere(_head(remaining, first_hidden, jax.nn.relu, offset=3))


def encode(params, obs):
    """Apply the left encoder to raw state observations."""
    return _spherical(params, obs)


def backward_map(params, obs):
    """Apply B to raw state observations."""
    return _spherical(params, obs)


def _embed(params, inputs):
    hidden = jnp.tanh(_layer_norm(params["1"], _linear(params["0"], inputs)))
    return jax.nn.relu(_linear(params["3"], hidden))


def forward_map(params, encoded_obs, tasks, actions):
    """Apply the two forward ensemble members to encoded observations."""
    task_inputs = jnp.concatenate((encoded_obs, tasks), axis=-1)
    action_inputs = jnp.concatenate((encoded_obs, actions), axis=-1)
    state_action = _embed(params["embed_sa"], action_inputs)
    state_task = _embed(params["embed_z"], task_inputs)
    return _head(params["Fs"], jnp.concatenate((state_action, state_task), axis=-1), jax.nn.relu)


def actor(params, obs, tasks, noise):
    """Apply the one-step stochastic actor to raw observations."""
    state = _embed(params["embed_s"], jnp.concatenate((obs, noise), axis=-1))
    task = _embed(params["embed_z"], jnp.concatenate((obs, tasks, noise), axis=-1))
    features = jnp.concatenate((state, task), axis=-1)
    return jnp.tanh(_head(params["policy"], features, jax.nn.relu))


def flow(params, obs, actions, time):
    """Evaluate the behavior flow's velocity field at time t."""
    inputs = jnp.concatenate((obs, actions, time), axis=-1)
    return _head(params["net"], inputs, lambda value: jax.nn.gelu(value, approximate=False))


def from_torch_state_dict(state_dict):
    """Translate identical PyTorch weights for cross-backend numerical checks."""
    params = {}
    for path, value in state_dict.items():
        *parents, leaf = path.split(".")
        branch = params
        for part in parents:
            branch = branch.setdefault(part, {})
        branch[leaf] = jnp.asarray(value.detach().cpu().numpy().copy())
    return params
