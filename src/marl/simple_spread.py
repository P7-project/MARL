"""Gymnasium adapter for the cooperative MPE2 Simple Spread task."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from mpe2 import simple_spread_v3

# MPE2's local term is only the collision penalty. The shared reward is turned into
# per-agent marginal contributions here, so the collision penalty stays disabled.
SIMPLE_SPREAD_LOCAL_RATIO: float = 0.0
DEFAULT_SIMPLE_SPREAD_TEAM_WEIGHT: float = 1.0
SIMPLE_SPREAD_MAX_CYCLES: int = 25  # MPE2 default episode length


def simple_spread_contribution_rewards(
    agent_positions: np.ndarray, landmark_positions: np.ndarray
) -> tuple[float, ...]:
    """Each agent's marginal contribution to the shared landmark-coverage reward.

    The shared reward is G = -sum over landmarks of the closest agent's distance.
    Agent i's contribution is G(all agents) - G(all agents except i), the amount of
    coverage that would be lost without it. An agent that is not closest to any
    landmark contributes 0.
    """
    distances = np.linalg.norm(
        agent_positions[:, None, :] - landmark_positions[None, :, :], axis=-1
    )
    global_reward = -float(distances.min(axis=0).sum())
    contributions: list[float] = []
    for agent in range(distances.shape[0]):
        others = np.delete(distances, agent, axis=0)
        reward_without_agent = (
            0.0 if others.size == 0 else -float(others.min(axis=0).sum())
        )
        contributions.append(global_reward - reward_without_agent)
    return tuple(contributions)


def simple_spread_obs_dim(n_agents: int) -> int:
    """Features kept per agent: own velocity and position, landmarks, other agents.

    MPE2 appends the other agents' communication state (2 per other agent). Simple
    Spread agents are silent, so it is always zero and is dropped: a policy could never
    learn from it, but an attack could still push on it.
    """
    return 2 + 2 + 2 * n_agents + 2 * (n_agents - 1)


TeamObs = tuple[np.ndarray, ...]  # one (obs_dim,) array per agent, in agent order
TeamAction = tuple[int, ...]  # one discrete action per agent, in agent order


class SimpleSpreadEnv(gym.Env[TeamObs, TeamAction]):
    """MPE2 simple_spread_v3 as a team Gymnasium env.

    Observations and actions are tuples in the fixed order agent_0 ... agent_{N-1}.
    Observations leave out MPE2's always-zero communication features.
    The reward is one value per agent, in agent order. team_weight mixes the shared
    landmark-coverage reward (1) with each agent's marginal contribution to it (0).
    Termination and truncation stay separate, so time limits can be bootstrapped.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        n_agents: int,
        render_mode: str | None = None,
        max_cycles: int = SIMPLE_SPREAD_MAX_CYCLES,
        team_weight: float = DEFAULT_SIMPLE_SPREAD_TEAM_WEIGHT,
    ) -> None:
        if not 0.0 <= team_weight <= 1.0:
            raise ValueError(f"team_weight must be in [0, 1], got {team_weight}")
        self.render_mode = render_mode
        self.config: dict[str, float] = {"team_reward_weight": team_weight}
        self._env = simple_spread_v3.parallel_env(
            N=n_agents,
            local_ratio=SIMPLE_SPREAD_LOCAL_RATIO,
            max_cycles=max_cycles,
            continuous_actions=False,
            render_mode=render_mode,
        )
        self._agent_names: list[str] = list(self._env.possible_agents)
        self._obs_dim: int = simple_spread_obs_dim(n_agents)
        self.observation_space = spaces.Tuple(
            [self._kept_space(self._env.observation_space(name)) for name in self._agent_names]
        )
        self.action_space = spaces.Tuple(
            [self._env.action_space(name) for name in self._agent_names]
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[TeamObs, dict[str, object]]:
        """Start an episode. A seed reseeds MPE2; later unseeded resets continue its RNG."""
        super().reset(seed=seed)
        observations, _infos = self._env.reset(seed=seed, options=options)
        return self._ordered_obs(observations), {}

    def step(
        self, action: TeamAction
    ) -> tuple[TeamObs, tuple[float, ...], bool, bool, dict[str, object]]:
        """Apply one action per agent and return the team transition with one reward per agent."""
        actions = {
            name: int(agent_action)
            for name, agent_action in zip(self._agent_names, action, strict=True)
        }
        observations, rewards, terminations, truncations, _infos = self._env.step(actions)
        # local_ratio=0 gives every agent the same global reward, so count it once.
        global_reward = float(rewards[self._agent_names[0]])
        agent_rewards = self._agent_rewards(global_reward)
        terminated = any(terminations[name] for name in self._agent_names)
        truncated = any(truncations[name] for name in self._agent_names)
        return self._ordered_obs(observations), agent_rewards, terminated, truncated, {}

    # gymnasium declares render() with an unbound RenderFrame TypeVar, so no concrete
    # return type can match it.
    def render(self) -> np.ndarray | None:  # type: ignore[override]
        """Return an RGB frame in rgb_array mode. Human mode already draws inside step."""
        if self.render_mode != "rgb_array":
            return None
        return self._env.render()

    def close(self) -> None:
        """Close the MPE2 env and its window."""
        self._env.close()

    def _agent_rewards(self, global_reward: float) -> tuple[float, ...]:
        """Blend the shared reward with each agent's marginal coverage contribution."""
        weight: float = self.config["team_reward_weight"]
        if weight == 1.0:
            return (global_reward,) * len(self._agent_names)
        world = self._env.unwrapped.world
        positions_by_name = {agent.name: agent.state.p_pos for agent in world.agents}
        agent_positions = np.asarray(
            [positions_by_name[name] for name in self._agent_names]
        )
        landmark_positions = np.asarray(
            [landmark.state.p_pos for landmark in world.landmarks]
        )
        contributions = simple_spread_contribution_rewards(
            agent_positions, landmark_positions
        )
        return tuple(
            weight * global_reward + (1.0 - weight) * contribution
            for contribution in contributions
        )

    def _kept_space(self, space: spaces.Space) -> spaces.Box:
        assert isinstance(space, spaces.Box)
        return spaces.Box(
            low=space.low[: self._obs_dim],
            high=space.high[: self._obs_dim],
            dtype=space.dtype,  # type: ignore[arg-type]
        )

    def _ordered_obs(self, observations: dict[str, np.ndarray]) -> TeamObs:
        # MPE2's parallel step observes before dropping truncated agents, so the final
        # observation is present; a missing agent raises KeyError instead of being skipped.
        return tuple(observations[name][: self._obs_dim] for name in self._agent_names)
