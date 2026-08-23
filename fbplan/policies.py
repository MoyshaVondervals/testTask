"""High-level controllers on top of a frozen FB checkpoint."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from fbplan.distance import MeasureDistance
from fbplan.graph import IntentionGraph, cost_to_goal

NO_PATH = -9999


class SingleIntentionPolicy:
    """Baseline: the frozen high-level controller picks one intention per step."""

    name = "single-intention"

    def __init__(self, fb, z_task: np.ndarray):
        self.fb = fb
        self.z_task = jnp.asarray(z_task)

    def reset(self):
        pass

    def act(self, observation: np.ndarray):
        obs = jnp.asarray(observation)[None, :]
        z = self.fb.high_intention(obs, self.z_task[None, :])
        return np.asarray(self.fb.low_action(obs, z))[0], {}


class DirectLatentPolicy:
    """Ablation: no high level at all, pi_l runs the task latent itself."""

    name = "direct-latent"

    def __init__(self, fb, z_task: np.ndarray):
        self.fb = fb
        self.z_task = jnp.asarray(z_task)

    def reset(self):
        pass

    def act(self, observation: np.ndarray):
        obs = jnp.asarray(observation)[None, :]
        return np.asarray(self.fb.low_action(obs, self.z_task[None, :]))[0], {}


@dataclass
class PlannerConfig:
    commit_steps: float = 60.0  # a subgoal must be at most this far to enter the plan
    reached_steps: float = 20.0  # below this the current subgoal counts as reached
    hold_steps: int = 60  # give up on a subgoal after this many steps
    min_ratio: float = 0.5  # measure below this is treated as "not reachable from here"
    executor: str = "low"  # "low": pi_l runs the intention; "high": pi_h refines it first
    use_graph: bool = True  # False: no composition, subgoals are scored by the direct measure
    direct_margin: float = 0.0  # >0 biases towards running z_task directly
    plan_below_ratio: float = 0.0  # below this measure to the goal, always go via a subgoal
    hop_penalty: float = 0.0  # cost charged per intention switch when planning


class PlanningPolicy:
    """Ours: follow a planned sequence of intentions.

    The graph gives, for every node, the cost of the cheapest route to the task
    goal and the next node on that route. The agent localises itself, enters the
    route at the node minimising steps(state -> node) + cost(node -> goal), and
    then walks the route: one intention is executed until it is reached, then the
    plan hands over the next one. A full re-plan happens only when a subgoal is not
    reached within `hold_steps` or drops out of reach, so the controller commits to
    a sequence instead of re-deciding greedily every step.

    Running z_task directly stays a candidate and wins when it is cheaper, so on
    short horizons the controller falls back to flat FB behaviour.
    """

    def __init__(self, fb, distance: MeasureDistance, graph: IntentionGraph,
                 z_task: np.ndarray, config: PlannerConfig = PlannerConfig()):
        self.name = ("plan" if config.executor == "low" else "plan-high")
        if not config.use_graph:
            self.name += "-nograph"
        self.fb = fb
        self.distance = distance
        self.graph = graph
        self.config = config
        self.z_task = np.asarray(z_task)

        self.goal_normaliser = distance.normalisers(self.z_task[None, :])
        terminal_ratios = distance.ratios(graph.states, self.z_task[None, :],
                                          self.goal_normaliser)[:, 0]
        self.terminal_steps = distance.calibration.steps(terminal_ratios)
        if config.use_graph:
            self.node_costs, self.next_node = cost_to_goal(
                graph, self.terminal_steps, terminal_ratios >= config.min_ratio,
                config.hop_penalty
            )
        else:
            # Ablation: keep subgoals, drop the composition. A node is scored by the raw
            # measure to the goal, and after reaching it the agent runs z_task.
            self.node_costs = np.where(terminal_ratios >= config.min_ratio,
                                       self.terminal_steps, np.inf)
            self.next_node = np.full(graph.num_nodes, graph.num_nodes)
        self.reset()

    def reset(self):
        self._z = None
        self._subgoal = None
        self._held = 0

    def _ratios_to_nodes(self, observation: np.ndarray) -> np.ndarray:
        return self.distance.ratios(observation[None, :], self.graph.intentions,
                                    self.graph.normalisers)[0]

    def _ratio_to(self, observation: np.ndarray, node: int) -> float:
        return float(self.distance.ratios(observation[None, :],
                                          self.graph.intentions[node][None, :],
                                          self.graph.normalisers[node:node + 1])[0, 0])

    def _ratio_to_goal(self, observation: np.ndarray) -> float:
        return float(self.distance.ratios(observation[None, :], self.z_task[None, :],
                                          self.goal_normaliser)[0, 0])

    def _steps(self, ratio):
        return self.distance.calibration.steps(np.atleast_1d(ratio))

    def act(self, observation: np.ndarray):
        info = {}
        if self._z is None:
            self._replan(observation)
            info["replanned"] = True
        elif self._subgoal is not None:
            ratio = self._ratio_to(observation, self._subgoal)
            if float(self._steps(ratio)[0]) <= self.config.reached_steps:
                info["reached"] = True
                self._advance(observation)
            elif self._held >= self.config.hold_steps or ratio < self.config.min_ratio:
                info["timed_out"] = True
                self._replan(observation)
                info["replanned"] = True

        self._held += 1
        obs = jnp.asarray(observation)[None, :]
        z = jnp.asarray(self._z)[None, :]
        if self.config.executor == "high":
            # Hand the subgoal to the frozen single-intention controller, which was
            # trained to pick the intention that makes progress towards a given latent.
            z = self.fb.high_intention(obs, z)
        action = np.asarray(self.fb.low_action(obs, z))[0]
        info["subgoal"] = self._subgoal
        return action, info

    def _advance(self, observation: np.ndarray):
        """Hand over to the next intention of the current plan."""
        nxt = int(self.next_node[self._subgoal])
        self._held = 0
        if nxt == NO_PATH or nxt >= self.graph.num_nodes:
            self._set_direct()
        else:
            self._set_subgoal(nxt)

    def _set_subgoal(self, node: int):
        self._subgoal = int(node)
        self._z = self.graph.intentions[node]

    def _set_direct(self):
        self._subgoal = None
        self._z = self.z_task

    def _replan(self, observation: np.ndarray):
        """Pick where to enter the route to the goal."""
        self._held = 0
        node_ratios = self._ratios_to_nodes(observation)
        to_nodes = np.where(node_ratios >= self.config.min_ratio,
                            self._steps(node_ratios), np.inf)
        total = to_nodes + self.node_costs

        goal_ratio = self._ratio_to_goal(observation)
        to_goal = (float(self._steps(goal_ratio)[0])
                   if goal_ratio >= self.config.min_ratio else np.inf)

        eligible = (to_nodes <= self.config.commit_steps) & np.isfinite(total)
        if not eligible.any():
            eligible = np.isfinite(total)
        if not eligible.any():
            self._set_direct()
            return

        candidates = np.flatnonzero(eligible)
        best = candidates[int(np.argmin(total[candidates]))]

        # Below `plan_below_ratio` the measure to the goal is saturated: it reports the
        # same "very far" value for everything, so comparing it against the route cost
        # is meaningless and the route is taken unconditionally.
        saturated = goal_ratio < self.config.plan_below_ratio
        go_direct = (not saturated and np.isfinite(to_goal)
                     and to_goal - self.config.direct_margin <= total[best])
        if go_direct:
            self._set_direct()
        else:
            self._set_subgoal(best)
