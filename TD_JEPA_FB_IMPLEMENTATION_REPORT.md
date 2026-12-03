# TD-JEPA paper FB baseline on AntMaze

This variant implements the paper’s deep-encoder Forward-Backward baseline for the state dataset `antmaze-medium-navigate-v0`. Table 1 reports 73.00% ± 2.72 percentage points for FB. Table 2 gives 45.20%, 49.00%, and 73.00% for the implicit, shallow, and deep encoder variants. These are the authors’ results. [TD-JEPA paper, Tables 1 and 2](https://arxiv.org/pdf/2510.00739)

## Pinned reference

The official Meta Platforms, Inc. and affiliates TD-JEPA repository was cloned into `reference/td_jepa` at commit `840a745455a124f04a58ae7ee31d7d5054e381f5`. Its code is distributed under Creative Commons Attribution-NonCommercial 4.0 International. The reproduction adapts the state-only FBFlowBC architecture, objectives, and OGBench protocol to this project’s runner and checkpoint interface. The upstream dependency lock specifies OGBench 1.2.0, MuJoCo 3.3.7, and PyTorch 2.9.0. [Official source](https://github.com/facebookresearch/td_jepa/tree/840a745455a124f04a58ae7ee31d7d5054e381f5) · [License](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/LICENSE) · [Dependency lock](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/uv.lock)

## Implementation audit

| Component | Original project | Pinned FB baseline |
| --- | --- | --- |
| F, B, and state encoding | `FBLearner` in `fb_navigation/agents/forward_backward_jax.py` uses one F network and a plain B MLP. AntMaze uses scaled XY and standardised proprioception. | Raw state input. An explicit left encoder feeds twin F heads. B sees raw states. Two embedding branches per F head separately embed `(left, action)` and `(left, z)`. |
| FB loss | `FBLearner._loss` uses a separate batch of reference observations for the quadratic TD term and an immediate term on current-state B embeddings. | The current minibatch’s next states supply B for both columns and the immediate diagonal. Twin TD residuals are squared off the diagonal, with a separate linear diagonal term. Targets average the twin successor predictions. |
| B regularisation | `FBLearner._loss` has optional cross-batch formulations with stopped products and a separate current-state norm term. | Full-gradient batch Gram loss on B of the next states, with a quadratic off-diagonal term and a linear diagonal term. B outputs are on the radius-`sqrt(50)` sphere. |
| Task sampling | `FBLearner._training_tasks` selects Cauchy or independently sampled replay goals, with optional zero tasks. | Detached per-row choice between a Gaussian direction projected to radius `sqrt(50)` and a projected B embedding of a permuted next observation from the same batch. Goal probability is 0.5. |
| Actor | `FBLearner._actor_loss` uses deterministic actions, one F critic, a floored Q scale, and replay-action MSE. The sampled policy uses action proposals. | A noise-conditioned one-step actor and learned behaviour vector field. The actor uses mean twin Q, a detached batch mean of the absolute individual Qs, and MSE against actions integrated from its own noise. |
| Targets and optimiser | `run_ogbench_fb_pipeline.train` uses periodic target updates, optional clipping and learning rate scheduling, and the project’s JAX Adam. It can use a target actor. | Separate Adam optimisers for F plus left encoder, B, actor, and flow. Target F, B, and left encoder start from online copies. Each update runs FB, then actor and flow, then EMA. The online actor generates bootstrap actions. |
| Replay | `run_ogbench_fb_pipeline` uses the OGBench loader and may retain a bounded tail of transitions. | The official extractor pairs adjacent rows within complete episodes and uses each starting row’s action. It retains the final observation as a destination and excludes the dummy action. It trains reward-free with all-one continuation and uniform transition sampling with replacement. |
| Inference and evaluation | The existing DAB option workflow embeds its chosen goal states and tests options from DAB starts. | Benchmark-specific reward inference uses replay and independently evaluates OGBench’s five fixed AntMaze tasks. |

[Official launcher](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/scripts/train/proprio/launch_fb_ogbench.py) · [FB agent and optimizer](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/agents/fb/agent.py) · [Network definitions](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/nn_models.py) · [Flow actor and loss](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/agents/fb/flow_bc/agent.py)

### Architecture and loss details

- The deep left encoder has **50 outputs** in the pinned launcher. The 256-output setting is in the shallow branch. The left encoder and B each have four width-512 hidden layers, with LayerNorm and tanh after the first affine, ReLU for the remaining hidden layers, and radius-`sqrt(50)` output normalisation.
- F and the one-step actor have two width-512 hidden layers **after** concatenating their two input embeddings. Each input branch is affine to 512, LayerNorm, tanh, affine to 256, and ReLU. F has independent parameters and LayerNorm affine parameters for each head. F projects linearly to 50 per head. The actor’s branches embed `(state, noise)` and `(state, z, noise)`, with tanh on its final action. The vector field uses four width-512 GELU layers and a linear output on `(state, action, time)`. Ordinary affine weights are orthogonal with unit gain and each ensemble weight has orthogonal gain `sqrt(2)`. Biases start at zero.
- For batch size `n`, head `e`, row `i`, and column `j`, define `M[e,i,j] = F[e](s[i], a[i], z[i]) · B(s_next[j])` and `D = M - discount[i] * mean_e(M_target)`. The objective uses `0.5 * sum(e,i!=j,D²)/(n*(n-1)) - sum(e,mean_i D[e,i,i])`. The target predicts from `s_next[i]` and also embeds `s_next[j]` on B’s side. Task vectors and targets have no gradient. The orthonormality term for `G = B_next @ B_next.T` is `0.5 * sum(i!=j,G²)/(n*(n-1)) - mean(diag(G))`. Both B factors take gradients. There is no division by embedding dimension or ensemble size in the online loss.
- The immediate term gives the successor measure **next-state occupancy**. Conditional on the supplied first action, the first contribution is the destination `s_1` with weight one, then `s_2` with weight `gamma`, and so on. The learned density is represented by each F head dotted with B of a destination. The existing DAB implementation uses its own convention and is separate.
- The behaviour loss fits velocity `a - noise` at `(1-t)*noise + t*a`, with standard Gaussian noise and uniform `t` per row. Behaviour targets use ten explicit Euler steps starting from the actor’s noise at times `0, 0.1, …, 0.9` and clip the integrated actions to `[-1,1]` once at the end. Actor loss is `-mean(Q)/stopgrad(mean(abs(Q_heads))) + 0.3 * mean((actor_action - flow_action)²)`. The scale is on the Q term, has no added floor, and uses individual heads. The detached flow target and F parameters keep actor updates isolated while the Q term differentiates through the action. The left encoder receives the FB gradient. The reference has zero pessimism and zero auxiliary Q loss for this sweep.
- Adam uses `betas=(0.9,0.999)`, `eps=1e-8`, and zero weight decay. F and the actor use `1e-4`, the vector field uses **`3e-4`**, and B uses the swept rate. The targets update after each step with `target = 0.995*target + 0.005*online`. Other defaults are 256 transitions, discount 0.99, and 1,000,000 updates. Gaussian actor smoothing, clipping gradients, and learning-rate schedules are inactive in this flow variant.

[Table 4 and Appendix E.3–E.6](https://arxiv.org/pdf/2510.00739#page=30) · [FB target and loss code](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/agents/fb/agent.py#L234) · [Flow architecture](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/agents/td3/nn_models.py#L115)

Appendix E.6 describes normalisation in terms of the behaviour penalty. The executable FB launcher uses the FlowBC implementation, which divides the Q objective by detached mean absolute head Q and then adds the weighted behaviour penalty. The reproduction follows that code. [Appendix E.6](https://arxiv.org/pdf/2510.00739#page=32) · [FlowBC actor update](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/agents/fb/flow_bc/agent.py#L77)

### Replay and benchmark details

The official extractor splits at the raw terminal markers and inserts an unused initial action in each episode file. Its transition loader recovers the original action indexing and treats every retained AntMaze navigation transition as continuing, including the last transition before the boundary. It takes up to 1,000 episode files. It keeps unnormalised state inputs and actions and uses the next row’s `qpos` for reward relabelling. There is no separate training-validation split in the launch recipe. [Extractor](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/scripts/data_processing/ogbench/extract_all.py) · [OGBench data config](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/data_loading/ogbench.py) · [Transition loader](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/data_loading/base.py)

For each of the five default tasks, draw 10,000 replay transitions. A next-state ant position at most 0.5 units from the task goal receives a relabelled reward of zero and other states receive minus one. The launch shifts this by one, so the weights are binary successes. Compute `sum(reward * B(next_observation))` and project to radius `sqrt(50)`. The released FB inference uses the orthonormality assumption directly and performs no covariance solve or ridge regularisation. [Task reward and goal setup](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/envs/ogbench.py#L55) · [Inference sampling](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/evaluations/ogbench.py#L90) · [FB reward inference](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/agents/fb/model.py#L134)

Evaluation uses the five fixed single-task environments, ten scored resets per task after an initial seeded reset, the registered 1,000-step horizon, and a fresh Gaussian actor input every step even with `mean=True` in the official rollout. The goal for relabelling is read after resetting a separate environment. OGBench registers these tasks without goal noise and reports success using the pre-action state. An episode succeeds if any step reports `info["success"]` before termination or truncation. Aggregate success is the mean over the 50 episodes. [Official evaluator](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/evaluations/ogbench.py) · [Official flow evaluation policy](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/metamotivo/agents/fb/flow_bc/model.py#L54) · [OGBench 1.2.0 registration](https://github.com/seohongpark/ogbench/blob/v1.2.0/ogbench/locomaze/__init__.py#L294)

## Configurations and commands

The four presets under `experiments/ogbench/td_jepa_fb/` implement the launcher’s AntMaze grid. The default seed is 3917. The published sweep uses seeds 3917, 3502, 8948, 9460, 4729, 2226, 1744, 7742, 4501, and 6341. Set `--seed` to select another seed. Outputs are organised by configuration and seed. [Official AntMaze sweep](https://github.com/facebookresearch/td_jepa/blob/840a745455a124f04a58ae7ee31d7d5054e381f5/scripts/train/proprio/launch_fb_ogbench.py#L80) · [Paper Table 5](https://arxiv.org/pdf/2510.00739#page=32)

| Preset | B learning rate | Orthonormal coefficient |
| --- | ---: | ---: |
| `antmaze_a.json` | 0.0001 | 100 |
| `antmaze_b.json` | 0.0001 | 1,000 |
| `antmaze_c.json` | 0.00001 | 100 |
| `antmaze_d.json` | 0.00001 | 1,000 |

Run from the project root with the project’s Python and a CUDA-enabled PyTorch installation. The simulator packages are optional for the CPU unit tests. To match the reference simulator environment, install the pinned versions and point the commands to either the local raw OGBench training archive with `qpos` or the reference’s prepared `buffer` directory.

```powershell
python -m pip install "ogbench==1.2.0" "mujoco==3.3.7" "gymnasium==1.2.1"
$replay = "C:/path/to/antmaze-medium-navigate-v0.npz"
python -m fb_navigation.training.run_td_jepa_fb train --config experiments/ogbench/td_jepa_fb/antmaze_a.json --dataset-path $replay --device cuda
python -m fb_navigation.training.run_td_jepa_fb train --config experiments/ogbench/td_jepa_fb/antmaze_b.json --dataset-path $replay --device cuda
python -m fb_navigation.training.run_td_jepa_fb train --config experiments/ogbench/td_jepa_fb/antmaze_c.json --dataset-path $replay --device cuda
python -m fb_navigation.training.run_td_jepa_fb train --config experiments/ogbench/td_jepa_fb/antmaze_d.json --dataset-path $replay --device cuda
```

The runner can use the raw archive directly. To prepare only the AntMaze dataset in the official episode format, set `$rawDir` to the directory containing `antmaze-medium-navigate-v0.npz` and `$prepared` to a new output directory.

```powershell
python -m pip install "tyro==0.9.35" "tqdm==4.67.1"
$rawDir = "C:/path/to/raw-ogbench"
$prepared = "C:/path/to/prepared-ogbench"
Push-Location reference/td_jepa
python -c "import sys; from scripts.data_processing.ogbench.extract_all import extract; extract('antmaze-medium-navigate-v0', sys.argv[1], sys.argv[2])" $prepared $rawDir
Pop-Location
$replay = Join-Path $prepared "antmaze-medium-navigate-v0/buffer"
```

To resume an interrupted preset, use its original config, replay path, and seed. To evaluate a trained checkpoint separately, point to the saved checkpoint file and the corresponding replay.

```powershell
python -m fb_navigation.training.run_td_jepa_fb train --config experiments/ogbench/td_jepa_fb/antmaze_a.json --dataset-path $replay --device cuda --resume
$checkpoint = "results/td_jepa_fb/antmaze_a/seed_3917/checkpoint_final.pt"
python -m fb_navigation.training.run_td_jepa_fb evaluate --checkpoint $checkpoint --dataset-path $replay --device cuda --output antmaze_eval.json
```

## Local files and departures

| File | Role |
| --- | --- |
| [td_jepa_fb.py](fb_navigation/agents/td_jepa_fb.py) | Separate PyTorch agent, optimisers, targets, and checkpoints |
| [td_jepa_fb_networks.py](fb_navigation/agents/td_jepa_fb_networks.py) | Networks and objective functions |
| [td_jepa_fb_ogbench.py](fb_navigation/evaluation/td_jepa_fb_ogbench.py) | Replay ingestion, reward inference, and AntMaze benchmark evaluation |
| [run_td_jepa_fb.py](fb_navigation/training/run_td_jepa_fb.py) | Training, resumption, and evaluation commands |
| [AntMaze presets](experiments/ogbench/td_jepa_fb) | Four verified hyperparameter combinations |
| [Reference comparisons](tests/test_td_jepa_fb_reference.py) | Identical-parameter forward passes and numerical objective and gradient checks |
| [OGBench tests](tests/test_td_jepa_fb_ogbench.py) | Synthetic dataset and evaluation checks |
| [Agent and runner tests](tests/test_td_jepa_fb_agent.py) | Targets, checkpoint restoration, and preset loading |
| [.gitignore](.gitignore) | Keeps the local upstream clone out of project commits |

- The isolated runner can read the raw archive directly, taking episodes in archive order. The prepared-episode loader uses filesystem glob order, as in the reference. With more than 1,000 episodes these orders can select different subsets. Use the prepared directory for the reference’s selection rule. Local replay stays on the host and selected observations and actions are moved to the model’s device. Upstream places its replay buffer on the model device by default.
- The direct PyTorch port uses the same initialisation distributions. A seed identifies a reproducible local run, with no claim that initialization or random draw order is bitwise identical to upstream.
- The launch recipe retains the upstream inclusive loop over steps 0 through 1,000,000 and its pre-update evaluations at step 0 and every 250,000 steps. It writes a final checkpoint after the last update and offers `--eager` when CUDA compilation is unavailable. Checkpoints include all four optimisers, target networks, and RNG state. Standalone evaluation resets RNGs to the checkpoint’s configured training seed. Scheduled evaluation uses the live training RNG, so evaluation draws can differ between the two entry points.
- The variant covers proprioceptive AntMaze. DAB, existing agents and presets, and prior datasets, checkpoints, and results are outside its entry point.

## CPU verification

The dedicated CPU suite passed all 13 tests with zero skips on Python 3.13.1 and PyTorch 2.15.0+cpu.

```powershell
python -m unittest discover -s tests -p 'test_td_jepa_fb*.py' -v
```

The reference comparisons use synthetic data and the pinned upstream function bodies. Optional upstream imports were stubbed and its optimisers replaced with no-op stubs for the loss comparisons.

- With identical parameters and inputs, the left encoder, B, twin F, actor, and flow vector field gave exactly equal outputs.
- The FB and orthonormality loss components and online gradients matched the reference. The checks include pairwise shape and row-discount broadcasting, diagonal masking, and target gradient isolation.
- Flow-matching and actor losses, Euler actions, and actor and flow gradients matched the reference. Additional checks cover final-only clipping and the task sphere and permutation.
- Four OGBench unit tests passed for raw and prepared replay ingestion, sampling, reward inference, and mocked benchmark episodes. Separate comparisons using the extracted upstream functions produced equal replay arrays, shifted reward labels, and inferred tasks for synthetic data.
- The agent and runner checks cover gradient isolation, target EMA, all four preset settings, and checkpoint round-trips for parameters, targets, synthetic Adam state, and Python, NumPy, and PyTorch RNGs.
- The train and evaluate help commands and a forward pass with the published network sizes and AntMaze observation and action dimensions also passed.

The pinned source and launch settings were inspected statically. The comparisons establish parity for the exercised synthetic tensors. Live MuJoCo evaluation, the CUDA compiled path, and benchmark performance remain unverified. No optimization-based training experiments were launched.

## JAX backend

The same four presets work with either backend. PyTorch remains the default. On a Linux GPU with CUDA-enabled JAX, run the JAX variant with the same AntMaze replay file or prepared episode directory:

```bash
python -m fb_navigation.training.run_td_jepa_fb train \
  --backend jax --device cuda --seed 3917 \
  --config experiments/ogbench/td_jepa_fb/antmaze_a.json \
  --dataset-path "$REPLAY"
```

Add `--resume` to resume in place. JAX has its own output directory and checkpoint format. The checkpoint includes online weights, targets, Adam state and replay/policy RNG state. Use the matching backend to evaluate a trusted checkpoint:

```bash
python -m fb_navigation.training.run_td_jepa_fb evaluate \
  --backend jax --device cuda \
  --checkpoint results/td_jepa_fb/antmaze_a/jax/seed_3917/checkpoint_final.pkl \
  --dataset-path "$REPLAY"
```

The JAX path places the training replay arrays on the selected device and compiles replay sampling, FB Adam, actor and flow Adam, and target EMA into one update loop. It can run blocks of updates between log, checkpoint, and evaluation boundaries. The benchmark shares task resets, reward relabeling, rollout, and scoring code between the backends. Architecture, losses, and update order are the same. The same seed does not generate identical initial parameters, replay rows, or Gaussian draws across the different random number generators. Floating-point kernels can also differ.

CPU comparisons exercise identical weights and supplied stochastic draws for all five model outputs, loss and gradient terms, and a complete compiled Adam and target update. Separate tests check JIT replay block ordering, checkpoint restore, and the two adapters' results on the same mocked AntMaze episodes. GPU compilation, end-to-end simulator evaluation, throughput, and benchmark success have yet to be measured with JAX.

## Reference measure for AntMaze DAB

The FB dot product estimates a successor **density** relative to the empirical next-observation replay marginal. For a grid cell C, the dataset-weighted diagnostic integrates that density by multiplying the cell's mean B embedding by the fraction of all replay next observations in C. The full replay count stays in the denominator, including states outside the scored grid. The previous AntMaze TD-JEPA DAB maps already used this weighting.

The diagnostic runs separately from training and the original DAB pipeline. It converts the learned next-state occupancy to current-inclusive mass before using the existing first-hitting formula. Different full states can enter the same spatial cell with different poses, so the map remains a representative-state approximation. Start–goal sampling and destination reference weighting are separate choices.

```bash
python -m fb_navigation.diagnostics.td_jepa_fb_dab \
  --checkpoint "$RUN/checkpoint_final.pkl" --dataset-path "$REPLAY" \
  --output-dir "$RUN/dab_grid50_k10_reference" \
  --grid-size 50 --k 10 --reference-measure dataset
```

Add `--sampling-archive "$RUN/dab_final_grid50_k10/first_hitting_results.npz"` to reuse the exact replay rows from the earlier map. The archive's summary must identify the same raw replay file by SHA-256. Repeat the flag as `--reference-measure uniform-cells` to also render an equal-cell control from the same model queries. This control deliberately leaves F and B fixed and redistributes destination weights across replay-supported cells. Preserving the original successor measure under a change of reference would require changing the density by the corresponding importance ratio. The outputs record the actual cell weights and a mask that separates measured cells from zero-filled cells.

To change the endpoint distribution alone, use `--pair-sampling uniform-cells --reference-measure dataset`. This draws distinct start and goal cells uniformly from cells with replay origins and next-state support, then draws a full replay pose uniformly within each selected cell. With `--sampling-archive`, the candidate poses and destination embedding samples are reused and only the start–goal pairs are redrawn.
