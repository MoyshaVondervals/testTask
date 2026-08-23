# Planning sequences of intentions on top of frozen FB representations

A high-level controller that reasons about a **sequence** of intentions instead of a single
one, built on frozen forward-backward representations. Baseline: the single-intention
controller `modules_high_actor` shipped with the checkpoints
([FB π-Switch](https://github.com/stestoKTH/switching-successor-measures)).

Nothing is trained. The method reads the frozen `F`, `B`, `pi_l` and the offline dataset,
and adds a graph search over intentions on top.

## Results

<!--RESULTS-->

## Method

The offline dataset supplies states; `B(s)` turns a state into the intention that drives
`pi_l` towards it. Three pieces:

**1. A distance in steps.** `M(s, z_g) = <F(s, z_g), B(g)>` is a discounted visitation
density, so its scale depends on the goal and on the data density around it. It is
normalised by a high quantile of `M(., z_g)` over reference states, and the normalised
value is mapped to a number of steps by a monotone curve fitted on `(s_t, s_{t+dt})` pairs
from the offline data, where `dt` is known. The textbook mapping `log(ratio)/log(gamma)` is
off by up to 40% and, since edge weights are added along a path, that error compounds.

**2. An intention graph.** Nodes are ~300 states picked by k-means over `B(s)`; the node's
intention is the cluster mean. An edge survives only if the measure says the pair is
reachable in *both* directions above a threshold — one-way shortcuts are exactly where the
measure hallucinates paths through walls. Edge weight is the calibrated step count.

**3. Planning.** For a new task, `z_task` is inferred zero-shot from rewards on offline
states (same procedure as the baseline). The goal is added as one extra node — connected
only to nodes that actually reach it — and one Dijkstra pass gives, for every node, the
cost to the goal and the next node on the route. At run time the agent localises itself
against every node, enters the route where `steps(state -> node) + cost(node -> goal)` is
smallest, and executes one intention at a time; when a subgoal is reached the plan hands
over the next one. Running `z_task` directly stays a candidate and wins when cheaper, so
on short horizons the controller degrades to flat FB behaviour.

Constraints of the task are respected: no generative model of states or trajectories, no
extra environment interaction, no retraining or fine-tuning of `F`, `B`, `pi_l`.

## Install

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements.txt
bash scripts/download_checkpoints.sh                    # -> checkpoints/fb-test/*
```
The OGBench dataset downloads itself on first use into `~/.ogbench/data` (~250 MB for
`antmaze-medium-navigate-v0`).

## Run

```bash
# main comparison: ours vs the single-intention baseline
python scripts/evaluate.py --policies plan,single,direct --episodes 50 --seeds 10,11,12 \
    --out results/main_medium.json

# is the FB distance any good? (validated against true maze distances)
python scripts/diagnose_distance.py

# figures: the graph, rollouts with subgoals, cost-to-goal maps
python scripts/visualise.py

# hyper-parameter sweep (tuning seed only)
python scripts/sweep.py --episodes 20 --seed 0

# forward pass matches the reference Flax implementation
python tests/test_modules.py
```

Harder mazes use the matching checkpoint:

```bash
python scripts/evaluate.py --env antmaze-large-navigate-v0 \
    --checkpoint checkpoints/fb-test/large --policies plan,single --episodes 50 --seeds 10,11,12
```

Graphs and calibrations are cached under `results/cache`, keyed by checkpoint, seed and
graph settings; delete that directory to force a rebuild.

## Layout

```
fbplan/modules.py      forward pass of the frozen FB networks, in plain JAX
fbplan/fb.py           successor measures, low-level policy, frozen high-level controller
fbplan/distance.py     measure -> steps: normalisation + calibration on offline pairs
fbplan/graph.py        intention graph and shortest paths to the goal
fbplan/policies.py     baseline, direct-latent ablation, and the planner
fbplan/data.py         env/dataset loading, reward relabelling, zero-shot task latents
fbplan/evaluation.py   rollouts and aggregation
scripts/               evaluate, sweep, diagnose, visualise, download checkpoints
tests/test_modules.py  equivalence check against the reference Flax modules
```

Evaluation detail: OGBench perturbs the start state with the *global* numpy RNG and ignores
the seed given to `reset()`. `fbplan/evaluation.py` pins it, so every policy is evaluated
from identical start states and the comparison is paired.
