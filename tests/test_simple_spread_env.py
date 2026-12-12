import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces
from mpe2 import simple_spread_v3
from pettingzoo import ParallelEnv
from rich.console import Console

from src.marl.env import (
    ENV_NAMES,
    ENV_SPECS,
    any_vehicle_crashed,
    build_actor_obs,
    checkpoint_env_name,
    flatten_obs,
    make_env,
)
from src.marl.models import Actor
from src.marl.rendering import PolicyPlayer, StepResult
from src.marl.simple_spread import (
    DEFAULT_SIMPLE_SPREAD_TEAM_WEIGHT,
    SIMPLE_SPREAD_MAX_CYCLES,
    SimpleSpreadEnv,
    simple_spread_individual_rewards,
    simple_spread_obs_dim,
)
from src.marl.training import evaluator, trainer
from src.marl.woca_r_rl import dqn

# scripts.train imports the package as `marl`, a second copy of `src.marl` that
# re-registers the team envs. Restore the registrations so every test module keeps
# building the `src.marl` classes.
_registered_envs = dict(gym.registry)
# scripts/train.py imports config_argument_parser as a top-level module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scripts.train import build_parser  # noqa: E402

gym.registry.update(_registered_envs)

N_AGENTS: int = 4
N_ACTIONS: int = 5  # no_action, left, right, down, up
SEED: int = 3
OBS_DIM: int = simple_spread_obs_dim(N_AGENTS)  # MPE2's obs without the communication features


def _reference_env(n_agents: int) -> ParallelEnv[str, np.ndarray, int]:
    return simple_spread_v3.parallel_env(
        N=n_agents,
        local_ratio=0.0,
        max_cycles=SIMPLE_SPREAD_MAX_CYCLES,
        continuous_actions=False,
    )


def _actions(step: int, n_agents: int) -> tuple[int, ...]:
    return tuple((step + agent) % N_ACTIONS for agent in range(n_agents))


def _positions(env: SimpleSpreadEnv) -> tuple[np.ndarray, np.ndarray]:
    """The current agent and landmark positions from the underlying MPE2 world."""
    world = env.unwrapped._env.unwrapped.world
    positions_by_name = {agent.name: agent.state.p_pos for agent in world.agents}
    agent_positions = np.asarray(
        [positions_by_name[f"agent_{index}"] for index in range(N_AGENTS)]
    )
    landmark_positions = np.asarray(
        [landmark.state.p_pos for landmark in world.landmarks]
    )
    return agent_positions, landmark_positions


def test_make_env_builds_simple_spread_with_one_space_per_agent() -> None:
    env = make_env(N_AGENTS, name="simple_spread")
    try:
        assert isinstance(env, SimpleSpreadEnv)
        assert isinstance(env.observation_space, spaces.Tuple)
        assert isinstance(env.action_space, spaces.Tuple)
        assert len(env.observation_space.spaces) == N_AGENTS
        assert all(space == spaces.Discrete(N_ACTIONS) for space in env.action_space.spaces)

        obs, _info = env.reset(seed=SEED)
        assert len(obs) == N_AGENTS
        for agent_obs, space in zip(obs, env.observation_space.spaces):
            assert space.shape == (OBS_DIM,)
            assert agent_obs.shape == space.shape
        assert any_vehicle_crashed(env) is None
    finally:
        env.close()


def test_step_returns_the_shared_reward_in_agent_order_by_default() -> None:
    env = SimpleSpreadEnv(N_AGENTS)
    reference = _reference_env(N_AGENTS)
    try:
        obs, _ = env.reset(seed=SEED)
        reference_obs, _ = reference.reset(seed=SEED)
        names = [f"agent_{index}" for index in range(N_AGENTS)]
        for agent_obs, name in zip(obs, names):
            np.testing.assert_array_equal(agent_obs, reference_obs[name][:OBS_DIM])

        for step in range(3):
            actions = _actions(step, N_AGENTS)
            obs, rewards, terminated, truncated, _ = env.step(actions)
            reference_obs, reference_rewards, _, _, _ = reference.step(
                dict(zip(names, actions))
            )

            for agent_obs, name in zip(obs, names):
                np.testing.assert_array_equal(agent_obs, reference_obs[name][:OBS_DIM])
            # The default weight is 1, so everyone gets MPE2's shared reward.
            assert rewards == pytest.approx([reference_rewards[name] for name in names])
            assert len(set(rewards)) == 1
            assert rewards[0] < 0.0
            assert not terminated
            assert not truncated
    finally:
        env.close()
        reference.close()


def test_individual_rewards_are_each_agents_nearest_landmark_distance() -> None:
    agents = np.asarray([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
    landmarks = np.asarray([[0.0, 0.0], [2.0, 0.0], [20.0, 0.0]])

    # Agent 0 sits on a landmark (0), agent 1 is one unit from the nearest (2, 0) and
    # agent 2 is eight units from it: the far agent gets the lowest reward.
    assert simple_spread_individual_rewards(agents, landmarks) == pytest.approx(
        (0.0, -1.0, -8.0)
    )


@pytest.mark.parametrize("team_weight", [0.0, 0.25, 0.5, 1.0])
def test_make_env_blends_the_shared_reward_with_individual_rewards(
    team_weight: float,
) -> None:
    env = make_env(N_AGENTS, name="simple_spread", team_weight=team_weight)
    reference = _reference_env(N_AGENTS)
    try:
        assert isinstance(env, SimpleSpreadEnv)
        assert env.unwrapped.config["team_reward_weight"] == pytest.approx(team_weight)
        assert env.unwrapped._env.unwrapped.local_ratio == pytest.approx(0.0)
        env.reset(seed=SEED)
        reference.reset(seed=SEED)
        names = [f"agent_{index}" for index in range(N_AGENTS)]
        for step in range(3):
            actions = _actions(step, N_AGENTS)
            _, rewards, _, _, _ = env.step(actions)
            _, reference_rewards, _, _, _ = reference.step(dict(zip(names, actions)))
            shared_reward = reference_rewards["agent_0"]
            individual_rewards = simple_spread_individual_rewards(*_positions(env))
            expected = tuple(
                team_weight * shared_reward + (1.0 - team_weight) * individual_reward
                for individual_reward in individual_rewards
            )
            assert rewards == pytest.approx(expected)
    finally:
        env.close()
        reference.close()


@pytest.mark.parametrize("team_weight", [-0.1, 1.5])
def test_simple_spread_rejects_team_weight_outside_unit_interval(
    team_weight: float,
) -> None:
    with pytest.raises(ValueError, match=r"team_weight must be in \[0, 1\]"):
        SimpleSpreadEnv(N_AGENTS, team_weight=team_weight)


def test_make_env_defaults_simple_spread_to_the_shared_reward() -> None:
    env = make_env(N_AGENTS, name="simple_spread")
    try:
        assert isinstance(env, SimpleSpreadEnv)
        assert env.unwrapped.config["team_reward_weight"] == pytest.approx(
            DEFAULT_SIMPLE_SPREAD_TEAM_WEIGHT
        )
    finally:
        env.close()


def test_the_dropped_communication_features_are_always_zero_in_mpe2() -> None:
    reference = _reference_env(N_AGENTS)
    try:
        names = [f"agent_{index}" for index in range(N_AGENTS)]
        reference_obs, _ = reference.reset(seed=SEED)
        dropped: list[np.ndarray] = [reference_obs[name][OBS_DIM:] for name in names]
        for step in range(SIMPLE_SPREAD_MAX_CYCLES):
            reference_obs, _, _, _, _ = reference.step(dict(zip(names, _actions(step, N_AGENTS))))
            dropped.extend(reference_obs[name][OBS_DIM:] for name in names)
        assert all(tail.shape == (2 * (N_AGENTS - 1),) for tail in dropped)
        assert not np.any(np.concatenate(dropped))
    finally:
        reference.close()


@pytest.mark.parametrize("team_weight", [0.0, 1.0])
def test_time_limit_truncates_without_terminating_and_keeps_the_final_obs(
    team_weight: float,
) -> None:
    env = SimpleSpreadEnv(N_AGENTS, team_weight=team_weight)
    reference = _reference_env(N_AGENTS)
    try:
        env.reset(seed=SEED)
        reference.reset(seed=SEED)
        names = [f"agent_{index}" for index in range(N_AGENTS)]
        for step in range(SIMPLE_SPREAD_MAX_CYCLES):
            actions = _actions(step, N_AGENTS)
            obs, _, terminated, truncated, _ = env.step(actions)
            reference_obs, _, _, _, _ = reference.step(dict(zip(names, actions)))
            assert not terminated
            assert truncated == (step == SIMPLE_SPREAD_MAX_CYCLES - 1)

        assert len(obs) == N_AGENTS
        for agent_obs, name in zip(obs, names):
            np.testing.assert_array_equal(agent_obs, reference_obs[name][:OBS_DIM])
    finally:
        env.close()
        reference.close()


def test_train_cli_defaults_to_highway_and_keeps_the_old_env_flag() -> None:
    parser = build_parser()
    assert parser.parse([]).env == "highway"
    assert parser.parse(["--env", "simple_spread"]).env == "simple_spread"
    assert parser.parse(["--env", "highway"]).env == "highway"
    assert parser.parse(["--dqn-env", "intersection"]).env == "intersection"


def test_train_main_finishes_after_mappo_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.train as train_script

    trained: list[Namespace] = []
    monkeypatch.setattr(train_script, "train", trained.append)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--update-function", "mappo",
            "--logdir", str(tmp_path / "runs"),
            "--save", str(tmp_path / "mappo.pt"),
        ],
    )
    train_script.main()  # used to raise NotImplementedError after training
    assert len(trained) == 1


def test_config_files_still_accept_the_old_dqn_env_key(tmp_path: Path) -> None:
    config = tmp_path / "old.json"
    config.write_text('{"update_function": "wocar_dqn", "dqn_env": "intersection"}')
    assert build_parser().parse(["--config", str(config)]).env == "intersection"


def test_config_files_reject_both_env_keys(tmp_path: Path) -> None:
    config = tmp_path / "both.json"
    config.write_text('{"dqn_env": "intersection", "env": "highway"}')
    with pytest.raises(SystemExit):
        build_parser().parse(["--config", str(config)])


def test_mappo_rejects_the_dqn_only_intersection_env() -> None:
    args = build_parser().parse(["--env", "intersection"])
    with pytest.raises(ValueError, match="MAPPO supports"):
        trainer.train(args)


def test_mappo_rejects_the_per_car_episode_ending() -> None:
    args = build_parser().parse(["--update-function", "mappo", "--episode-ending", "per_car"])
    with pytest.raises(ValueError, match="episode_ending per_car is not supported"):
        trainer.train(args)


@pytest.mark.parametrize("episode_ending", ["fleet", "per_car"])
def test_simple_spread_rejects_any_episode_ending(episode_ending: str) -> None:
    with pytest.raises(ValueError, match="simple_spread has no cars"):
        make_env(N_AGENTS, name="simple_spread", episode_ending=episode_ending)


def test_dqn_still_accepts_the_legacy_namespace_field(monkeypatch: pytest.MonkeyPatch) -> None:
    args = build_parser().parse([])
    del args.env
    args.dqn_env = "intersection"
    make_legacy_env = Mock(side_effect=RuntimeError("environment selected"))
    monkeypatch.setattr(dqn, "make_env", make_legacy_env)

    with pytest.raises(RuntimeError, match="environment selected"):
        dqn.train_dqn(args, Console(quiet=True))

    make_legacy_env.assert_called_once_with(
        args.agents,
        name="intersection",
        reward_function=args.reward,
        team_weight=args.team_weight,
        episode_ending=None,
    )


def _record_env_names(monkeypatch: pytest.MonkeyPatch, module: object) -> list[str]:
    """Replace module.make_env with a headless one that records the requested env."""
    names: list[str] = []

    def fake_make_env(
        n_agents: int,
        render_mode: str | None = None,
        name: str = "highway",
        reward_function: str = "team",
        team_weight: float | None = None,
        render_agents: int | None = None,
        episode_ending: str | None = None,
    ) -> gym.Env:
        names.append(name)
        return make_env(n_agents, name=name)

    monkeypatch.setattr(module, "make_env", fake_make_env)
    return names


def test_checkpoints_without_env_metadata_still_play_highway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mappo_names = _record_env_names(monkeypatch, trainer)
    dqn_names = _record_env_names(monkeypatch, dqn)
    obs_dim, n_actions, hidden = 25, 5, 8
    mappo_checkpoint = {
        "actor": Actor(obs_dim + 1, n_actions).state_dict(),
        "n_agents": 1,
        "obs_dim": obs_dim,
        "n_actions": n_actions,
    }
    dqn_checkpoint = {
        "robust_q": dqn._build_robust_q(
            obs_dim + 1, n_actions, hidden, torch.device("cpu")
        ).state_dict(),
        "n_agents": 1,
        "obs_dim": obs_dim,
        "n_actions": n_actions,
        "hidden": hidden,
    }

    trainer.build_mappo_player(mappo_checkpoint).close()
    dqn.build_dqn_player(dqn_checkpoint).close()

    assert mappo_names == ["highway"]
    assert dqn_names == ["highway"]


def _play_one_episode(player: PolicyPlayer) -> tuple[int, StepResult]:
    player.start_episode()
    steps = 0
    result = StepResult(finished=False, reward=0.0)
    while not result.finished:
        result = player.step()
        steps += 1
    player.close()
    return steps, result


@pytest.mark.parametrize(
    ("update_function", "extra_args"),
    [
        ("mappo", ["--rollout", "25", "--epochs", "1", "--minibatch", "25"]),
        ("wocar_dqn", ["--warmup", "20", "--batch-size", "8", "--explore-steps", "25"]),
    ],
)
def test_simple_spread_checkpoint_trains_and_plays_back(
    update_function: str,
    extra_args: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEO_DRIVER", "dummy")  # human rendering without a window
    checkpoint_path = tmp_path / f"{update_function}.pt"
    args: Namespace = build_parser().parse(
        [
            "--update-function", update_function,
            "--env", "simple_spread",
            "--agents", str(N_AGENTS),
            "--total-steps", "50",
            "--save", str(checkpoint_path),
            "--logdir", str(tmp_path / "runs"),
            "--run-name", update_function,
            *extra_args,
        ]
    )

    if update_function == "mappo":
        trainer.train(args)
    else:
        build_trainer = dqn._build_trainer
        trained: list[dqn.WocaRDQNTrainer] = []

        def record_trainer(
            obs_dim: int,
            n_agents: int,
            n_actions: int,
            args: Namespace,
            device: torch.device,
            observation_bounds: tuple[float, float],
        ) -> dqn.WocaRDQNTrainer:
            instance = build_trainer(obs_dim, n_agents, n_actions, args, device, observation_bounds)
            trained.append(instance)
            return instance

        monkeypatch.setattr(dqn, "_build_trainer", record_trainer)
        dqn.train_dqn(args, Console(quiet=True))
        _assert_zero_radius_bounds(trained[0])

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    assert checkpoint["env"] == "simple_spread"
    if update_function != "mappo":
        assert checkpoint["dqn_env"] == "simple_spread"
        assert checkpoint["reward_function"] is None  # Simple Spread has no reward options
        assert checkpoint["team_weight"] == pytest.approx(1.0)
        assert checkpoint["episode_ending"] is None  # Simple Spread has no cars
    steps, result = _play_one_episode(evaluator._build_player(str(checkpoint_path)))
    assert steps == SIMPLE_SPREAD_MAX_CYCLES
    assert result.crashed is None


def test_dqn_checkpoints_save_the_env_and_reward_function(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "highway.pt"
    args: Namespace = build_parser().parse(
        [
            "--update-function", "wocar_dqn",
            "--env", "highway",
            "--agents", "2",
            "--reward", "mean",
            "--total-steps", "30",
            "--warmup", "20",
            "--batch-size", "8",
            "--save", str(checkpoint_path),
            "--logdir", str(tmp_path / "runs"),
            "--run-name", "highway",
        ]
    )
    dqn.train_dqn(args, Console(quiet=True))

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    assert checkpoint["env"] == "highway"
    assert checkpoint["dqn_env"] == "highway"
    assert checkpoint["reward_function"] == "mean"


@pytest.mark.parametrize(
    ("checkpoint", "expected"),
    [
        ({"env": "simple_spread"}, "simple_spread"),
        ({"dqn_env": "intersection"}, "intersection"),  # saved before the rename
        ({"env": "simple_spread", "dqn_env": "intersection"}, "simple_spread"),
        ({}, "highway"),  # saved before the env was recorded
    ],
)
def test_checkpoint_env_name_reads_new_and_old_keys(checkpoint: dict, expected: str) -> None:
    assert checkpoint_env_name(checkpoint) == expected


def test_old_dqn_env_checkpoint_plays_its_env(monkeypatch: pytest.MonkeyPatch) -> None:
    names = _record_env_names(monkeypatch, dqn)
    checkpoint = {
        "robust_q": dqn._build_robust_q(
            OBS_DIM + N_AGENTS, N_ACTIONS, 8, torch.device("cpu")
        ).state_dict(),
        "n_agents": N_AGENTS,
        "obs_dim": OBS_DIM,
        "n_actions": N_ACTIONS,
        "hidden": 8,
        "dqn_env": "simple_spread",
        "reward_function": "team",
    }
    dqn.build_dqn_player(checkpoint, render=False).close()
    assert names == ["simple_spread"]


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_observation_bounds_come_from_the_env_table(env_name: str) -> None:
    assert dqn._observation_bounds(env_name) == ENV_SPECS[env_name].observation_bounds


def test_env_table_bounds() -> None:
    assert ENV_SPECS["highway"].observation_bounds == (-1.0, 1.0)
    assert ENV_SPECS["intersection"].observation_bounds == (-1.0, 1.0)
    assert ENV_SPECS["simple_spread"].observation_bounds == (-np.inf, np.inf)


def test_observation_bounds_reject_an_unknown_env() -> None:
    with pytest.raises(ValueError, match="Unknown environment"):
        dqn._observation_bounds("racetrack")


def _assert_zero_radius_bounds(training: dqn.WocaRDQNTrainer) -> None:
    env = SimpleSpreadEnv(N_AGENTS)
    try:
        obs, _ = env.reset(seed=SEED)
        device = next(training._robust_q.parameters()).device
        states = torch.as_tensor(build_actor_obs(flatten_obs(obs), N_AGENTS), device=device)
        assert states.abs().max().item() > 1.0  # this state would be clipped by the driving bounds
        with torch.no_grad():
            clean_q = training._robust_q(states)
            bounds = training._bounder.bounds(states, epsilon=0.0)
        torch.testing.assert_close(bounds.lower, clean_q)
        torch.testing.assert_close(bounds.upper, clean_q)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("env_name", "requested", "expected"),
    [("simple_spread", None, 0.1), ("highway", None, 1.0), ("simple_spread", 0.5, 0.5)],
)
def test_reward_scale_defaults_per_env(env_name: str, requested: float | None, expected: float) -> None:
    assert dqn._reward_scale(env_name, requested) == expected


@pytest.mark.parametrize("requested", [0.0, -0.1])
def test_reward_scale_must_be_positive(requested: float) -> None:
    with pytest.raises(ValueError, match="--reward-scale"):
        dqn._reward_scale("simple_spread", requested)


@pytest.mark.parametrize("update_function", ["wocar_dqn", "dqn"])
def test_dqn_modes_learn_from_scaled_simple_spread_rewards(
    update_function: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored: list[float] = []
    add = dqn.ReplayBuffer.add

    def record(self, obs, action, reward, next_obs, done) -> None:
        stored.append(reward)
        add(self, obs, action, reward, next_obs, done)

    env_rewards: list[float] = []
    step = SimpleSpreadEnv.step

    def record_step(self, action):
        transition = step(self, action)
        env_rewards.append(transition[1][0])  # at the default weight every agent's reward is the same
        return transition

    monkeypatch.setattr(dqn.ReplayBuffer, "add", record)
    monkeypatch.setattr(SimpleSpreadEnv, "step", record_step)
    checkpoint_path = tmp_path / "model.pt"
    args: Namespace = build_parser().parse(
        [
            "--update-function", update_function,
            "--env", "simple_spread",
            "--agents", str(N_AGENTS),
            "--total-steps", "30",
            "--warmup", "20",
            "--batch-size", "8",
            "--save", str(checkpoint_path),
            "--logdir", str(tmp_path / "runs"),
            "--run-name", update_function,
        ]
    )
    dqn.train_dqn(args, Console(quiet=True))

    expected = [0.1 * reward for reward in env_rewards for _agent in range(N_AGENTS)]
    assert stored == pytest.approx(expected)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    assert checkpoint["args"]["reward_scale"] == 0.1
    assert checkpoint["obs_dim"] == OBS_DIM

