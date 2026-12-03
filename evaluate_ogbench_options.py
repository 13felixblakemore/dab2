"""Evaluate the DAB peaks of a state-based OGBench maze in MuJoCo."""

import csv

import jax
import jax.numpy as jnp
import numpy as np

from evaluate_options import add_option_policy_arguments, option_policy_settings


def add_option_arguments(parser):
    parser.add_argument("--option-starts", type=int, default=256,
                        help="Maximum shared DAB starts per option (default: 256, 0 skips evaluation)")
    parser.add_argument("--option-step-limit", type=int, default=500,
                        help="Simulator steps allowed per option rollout")
    parser.add_argument("--option-epsilon", type=float, default=0.02,
                        help="Uniform random action probability for epsilon-greedy options")
    add_option_policy_arguments(parser, include_both=True)


def option_targets(archive, observations, start_count):
    peaks = archive["maxima"]
    rows, cols = peaks.T
    goals = np.column_stack((archive["X"][rows, cols], archive["Y"][rows, cols]))
    free = archive["valid_mask"].reshape(archive["X"].shape)
    scores = np.full(free.shape, np.nan)
    scores[free] = archive["mean_clipped"]
    if observations is None:
        return archive["starts"][:start_count], goals, goals, scores[rows, cols]

    candidates, cells = archive["candidate_indices"], archive["candidate_cells"]
    goal_indices = []
    for goal, cell in zip(goals, np.ravel_multi_index((rows, cols), free.shape)):
        indices = candidates[cells == cell]
        goal_indices.append(indices[np.argmin(np.linalg.norm(observations[indices, :2] - goal, axis=1))])
    starts = observations[archive["start_indices"][:start_count]]
    return starts, goals, observations[np.asarray(goal_indices, dtype=np.intp)], scores[rows, cols]


def make_policy(learner, proposal_sets, seed, policy, temperature, epsilon):
    if getattr(learner, "use_actor", False):
        actor_target = learner.state["actor"]["target"]
        forward_target = learner.state["target"]["f"]

        @jax.jit
        def actor_action(observations, task, key):
            return learner.actor_policy_actions(
                actor_target, forward_target, learner.featuriser.transform(observations), task)

        return actor_action

    keys = jax.random.split(jax.random.PRNGKey(seed), proposal_sets)
    proposals = jax.vmap(learner.action_candidates)(keys)
    params = learner.state["target"]["f"]

    @jax.jit
    def action(observations, task, key):
        features = learner.featuriser.transform(observations)
        set_key, choose_key, random_key = jax.random.split(key, 3)
        candidates = proposals[jax.random.randint(set_key, (len(features),), 0, proposal_sets)]

        def scores(state, actions):
            embeddings = learner.forward_candidates(params, state[None], task[None], actions)[0]
            return task @ embeddings

        logits = jax.vmap(scores)(features, candidates)
        if policy == "boltzmann":
            chosen = jax.random.categorical(choose_key, logits / temperature)
            return candidates[jnp.arange(len(features)), chosen]
        greedy = candidates[jnp.arange(len(features)), jnp.argmax(logits, axis=1)]
        explore = jax.random.bernoulli(choose_key, epsilon, (len(features), 1))
        random_actions = jax.random.uniform(
            random_key, greedy.shape, minval=-learner.action_limit, maxval=learner.action_limit,
        )
        return jnp.where(explore, random_actions, greedy)

    return action


def rollout_options(args, learner, starts, goals, goal_states, normalize, policy, temperature):
    import mujoco
    import ogbench

    env = ogbench.make_env_and_datasets(args.dataset, env_only=True, render_mode=None)
    maze = env.unwrapped
    original_data = maze.data
    random_state = np.random.get_state()
    try:
        np.random.seed(args.seed)
        env.action_space.seed(args.seed)
        env.reset(seed=args.seed)
        model = maze.model
        tolerance = float(maze._goal_tol)
        outside = np.linalg.norm(starts[None, :, :2] - goals[:, None], axis=-1) > tolerance
        hit_steps = np.where(outside, -1, 0).astype(np.int32)
        if not len(goals):
            return outside, hit_steps, tolerance

        action = make_policy(learner, args.dab_proposal_sets, args.seed, policy, temperature, args.option_epsilon)
        tasks = learner.embed_B(normalize(goal_states))
        trials = [mujoco.MjData(model) for _ in starts]
        for index, (goal, task) in enumerate(zip(goals, tasks)):
            maze.data = original_data
            maze.set_goal(goal_xy=goal)
            states = starts.copy()
            for data, state in zip(trials, starts):
                mujoco.mj_resetData(model, data)
                data.qpos[:] = state[:model.nq]
                if len(state) > model.nq:
                    data.qvel[:] = state[model.nq:]
                mujoco.mj_forward(model, data)
            key = jax.random.fold_in(jax.random.PRNGKey(args.seed), index)
            for step in range(1, args.option_step_limit + 1):
                active = np.flatnonzero(hit_steps[index] < 0)
                if not len(active):
                    break
                key, action_key = jax.random.split(key)
                actions = np.asarray(action(normalize(states), task, action_key))
                for trial in active:
                    maze.data = trials[trial]
                    _, _, _, _, info = maze.step(actions[trial])
                    # OGBench reports success and observation before any teleport.
                    states[trial] = maze.get_ob()
                    if info["success"] or maze.compute_success():
                        hit_steps[index, trial] = step
            print(f"Evaluated option {index + 1}/{len(goals)}", flush=True)
        return outside, hit_steps, tolerance
    finally:
        maze.data = original_data
        env.close()
        np.random.set_state(random_state)


def evaluate_options(args, learner, observations, normalize, *, dab_results=None):
    if dab_results is None:
        with np.load(args.output_dir / "first_hitting_results.npz") as archive:
            starts, goals, goal_states, scores = option_targets(archive, observations, args.option_starts)
    else:
        starts, goals, goal_states, scores = option_targets(dab_results, observations, args.option_starts)
    requested_policy = ("actor" if getattr(learner, "use_actor", False)
                        else getattr(args, "option_policy", "epsilon-greedy"))
    if requested_policy == "actor" and learner.actor_search_steps:
        requested_policy = "actor-search"
    policies = ("epsilon-greedy", "boltzmann") if requested_policy == "both" else (requested_policy,)
    for policy in policies:
        _, temperature = option_policy_settings(args, learner, policy=policy)
        suffix = "_boltzmann" if requested_policy == "both" and policy == "boltzmann" else ""
        path = args.output_dir / f"option_success_k{args.k}{suffix}"
        evaluate_policy(args, learner, starts, goals, goal_states, scores, normalize, policy, temperature, path)


def evaluate_policy(args, learner, starts, goals, goal_states, scores, normalize, policy, temperature, path):
    print(f"Evaluating {len(goals)} options from up to {len(starts)} shared starts ({policy})", flush=True)
    outside, hit_steps, tolerance = rollout_options(
        args, learner, starts, goals, goal_states, normalize, policy, temperature,
    )
    successes = hit_steps > 0
    eligible = outside.sum(axis=1)
    passed = successes.sum(axis=1)
    rates = np.divide(passed, eligible, out=np.full(len(goals), np.nan), where=eligible > 0)
    with path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("option", "x", "y", "dab", "starts_outside_goal", "successes", "success_rate"))
        for rank, (goal, score, count, hits, rate) in enumerate(zip(goals, scores, eligible, passed, rates), start=1):
            writer.writerow((rank, *goal, score, count, hits, rate if count else ""))
            print(f"Option {rank} ({goal[0]:.2f}, {goal[1]:.2f}): "
                  + (f"{hits}/{count} ({rate:.1%})" if count else "no starts outside goal tolerance"), flush=True)
    np.savez_compressed(
        path.with_suffix(".npz"), starts=starts, goals=goals, goal_states=goal_states, dab_scores=scores,
        outside_goal=outside, successes=successes, first_hit_step=hit_steps, success_rate_by_option=rates,
        threshold=tolerance, step_limit=args.option_step_limit, seed=args.seed,
        option_policy=policy, epsilon=args.option_epsilon if policy == "epsilon-greedy" else np.nan,
        option_temperature=temperature if temperature is not None else np.nan,
    )
