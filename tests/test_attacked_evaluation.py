import json
import subprocess
import sys
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import highway_env.envs.common.abstract as highway_abstract
import numpy as np
import pytest
import torch

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from scripts.evaluate import build_parser
from src.marl.attacks.registry import ATTACK_BUILDERS, ObservationAttack, build_attack
from src.marl.training import attack_logging
from src.marl.training.evaluator import (
    EpisodeResult,
    _summarize,
    attacked_cars_per_episode,
    evaluate_attacked,
)
from src.marl.woca_r_rl.dqn import DqnPlayer, _build_robust_q, build_dqn_player

N_AGENTS: int = 5
HIDDEN: int = 16
EPISODES: int = 2
ENV_SIZES: dict[str, tuple[int, int]] = {
    "highway": (25, 5),
    "intersection": (105, 3),
    "simple_spread": (22, 5),  # 5 agents: 4 + 2 * 5 landmarks + 2 * (5 - 1) other agents
}
SCRIPT: Path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"


@pytest.fixture(autouse=True)
def no_window(monkeypatch) -> None:
    """Creating a viewer makes any of these tests fail."""

    def fail(*args, **kwargs) -> None:
        raise AssertionError("a window was created")

    monkeypatch.setattr(highway_abstract, "EnvViewer", fail)


@pytest.fixture(params=["highway", "intersection"])
def checkpoint(request) -> dict:
    return _checkpoint(request.param)


def _checkpoint(env_name: str) -> dict:
    """An untrained policy for the given environment."""
    obs_dim, n_actions = ENV_SIZES[env_name]
    torch.manual_seed(0)
    network = _build_robust_q(obs_dim + N_AGENTS, n_actions, HIDDEN, torch.device("cpu"))
    return {
        "algorithm": "wocar_dqn",
        "robust_q": network.state_dict(),
        "n_agents": N_AGENTS,
        "obs_dim": obs_dim,
        "n_actions": n_actions,
        "hidden": HIDDEN,
        "dqn_env": env_name,
    }


def _fake_attack(
    q_network: torch.nn.Module,
    actor_obs: torch.Tensor,
    epsilon: float,
    attacked_mask: torch.Tensor,
    obs_dim: int,
    *,
    observation_bounds: tuple[float, float] = (-1.0, 1.0),
) -> torch.Tensor:
    """Replace the observations of the masked cars by epsilon."""
    perturbed: torch.Tensor = actor_obs.clone()
    perturbed[attacked_mask, :obs_dim] = epsilon
    return perturbed


class _FakeAttack:
    """An attack with its own state, such as a loaded network."""

    def __init__(self, scale: float) -> None:
        self._scale: float = scale

    def __call__(
        self,
        q_network: torch.nn.Module,
        actor_obs: torch.Tensor,
        epsilon: float,
        attacked_mask: torch.Tensor,
        obs_dim: int,
        *,
        observation_bounds: tuple[float, float] = (-1.0, 1.0),
    ) -> torch.Tensor:
        return _fake_attack(q_network, actor_obs, self._scale * epsilon, attacked_mask, obs_dim)


def _args(checkpoint: dict, tmp_path: Path, **overrides) -> Namespace:
    path: Path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, path)
    values: dict = {
        "eval": str(path),
        "attack": "minbest",
        "logdir": str(tmp_path / "runs"),
        "run_name": None,
        "attack_eps": [0.0, 0.3],
        "attacked_agents": 1,
        "eval_episodes": EPISODES,
        "seed": 0,
        "out": None,
        "render": False,
        "render_agents": None,
    }
    return Namespace(**{**values, **overrides})


def _natural_episodes(checkpoint: dict) -> tuple[list[float], list[bool]]:
    """Episodes of the greedy policy without any attack set."""
    player: DqnPlayer = build_dqn_player(checkpoint, render=False)
    returns: list[float] = []
    crashes: list[bool] = []
    for episode in range(EPISODES):
        player.start_episode(seed=episode)
        results = [player.step()]
        while not results[-1].finished:
            results.append(player.step())
        returns.append(sum(result.reward for result in results))
        crashes.append(any(bool(result.crashed) for result in results))
    player.close()
    return returns, crashes


def _actions_under_attack(
    player: DqnPlayer, attack: ObservationAttack, epsilon: float, cars: list[int]
) -> list[int]:
    mask: torch.Tensor = torch.zeros(N_AGENTS, dtype=torch.bool)
    mask[cars] = True
    player.set_attack(attack, epsilon, mask)
    assert player._obs is not None
    return player._greedy_actions(player._obs)


@pytest.mark.parametrize(
    "old, new, values",
    [
        ("--eval", "--checkpoint", ["other.pt"]),
        ("--eval-episodes", "--episodes", ["7"]),
        ("--attack-eps", "--epsilon", ["0.05", "0.15"]),
    ],
)
def test_alias_equals_its_old_name(old, new, values) -> None:
    required: list[str] = ["--eval", "unused.pt"]
    parsed: Namespace = build_parser().parse_args(required + [new] + values)
    assert parsed == build_parser().parse_args(required + [old] + values)
    assert parsed != build_parser().parse_args(required)


def test_checkpoint_alone_satisfies_the_required_option() -> None:
    parsed: Namespace = build_parser().parse_args(["--checkpoint", "some.pt"])
    assert parsed.eval == "some.pt"
    assert (parsed.eval_episodes, parsed.attack_eps) == (None, None)


def test_attacked_cars_are_reproducible_and_nested() -> None:
    by_count: dict[int, list[list[int]]] = {
        count: attacked_cars_per_episode(N_AGENTS, count, 50, seed=3) for count in (0, 1, 3, 5)
    }
    for count, per_episode in by_count.items():
        assert per_episode == attacked_cars_per_episode(N_AGENTS, count, 50, seed=3)
        assert all(len(set(cars)) == count for cars in per_episode)
    for one, three in zip(by_count[1], by_count[3]):
        assert set(one) <= set(three)
    assert {cars[0] for cars in by_count[1]} == set(range(N_AGENTS))
    assert by_count[1] != attacked_cars_per_episode(N_AGENTS, 1, 50, seed=4)


def test_short_run_is_reproducible_and_saved(checkpoint, tmp_path) -> None:
    out: Path = tmp_path / "results.json"
    report: dict = evaluate_attacked(_args(checkpoint, tmp_path, out=str(out), run_name="run"))
    assert json.loads(out.read_text()) == report
    assert json.loads((tmp_path / "runs" / "attack_evaluation" / "run" / "results.json").read_text()) == report
    assert evaluate_attacked(_args(checkpoint, tmp_path)) == report
    assert report["settings"] == {
        "checkpoint": str(tmp_path / "checkpoint.pt"),
        "algorithm": "wocar_dqn",
        "env": checkpoint["dqn_env"],
        "n_agents": N_AGENTS,
        "attack": "minbest",
        "attacked_agents": 1,
        "epsilons": [0.0, 0.3],
        "episodes": EPISODES,
        "seed": 0,
        "episode_ending": None,
    }
    zero, attacked = report["results"]
    assert zero["episode_attacked_cars"] == attacked["episode_attacked_cars"]
    assert zero["changed_action_rate"] == 0.0
    for result in report["results"]:
        assert len(result["episode_returns"]) == EPISODES
        assert np.isfinite(result["episode_returns"]).all()
        assert result["return_mean"] == pytest.approx(np.mean(result["episode_returns"]))
        assert result["return_std"] == pytest.approx(np.std(result["episode_returns"]))
        assert result["crash_rate"] == np.mean(result["episode_crashes"])
        assert len(result["episode_crashed_fractions"]) == EPISODES
        assert all(0.0 <= fraction <= 1.0 for fraction in result["episode_crashed_fractions"])
        assert result["crashed_fraction"] == pytest.approx(np.mean(result["episode_crashed_fractions"]))
        assert 0.0 <= result["changed_action_rate"] <= 1.0


def _logged_scalars(run: Path) -> dict[str, list[float]]:
    events: EventAccumulator = EventAccumulator(str(run))
    events.Reload()
    return {tag: [event.value for event in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


def test_results_are_logged_to_tensorboard(tmp_path) -> None:
    args: Namespace = _args(_checkpoint("highway"), tmp_path, run_name="run")
    report: dict = evaluate_attacked(args)
    logged = _logged_scalars(tmp_path / "runs" / "attack_evaluation" / "run")
    for result in report["results"]:
        tag: str = f"minbest/attacked_1/epsilon_{result['epsilon']:g}"
        assert logged[f"{tag}/episode_reward"] == pytest.approx(result["episode_returns"])
        assert logged[f"{tag}/episode_crashed"] == result["episode_crashes"]
        assert logged[f"{tag}/reward_mean"] == pytest.approx([result["return_mean"]])
        assert logged[f"{tag}/reward_std"] == pytest.approx([result["return_std"]])
        assert logged[f"{tag}/crash_rate"] == pytest.approx([result["crash_rate"]])
        assert logged[f"{tag}/episode_crashed_fraction"] == pytest.approx(result["episode_crashed_fractions"])
        assert logged[f"{tag}/crashed_fraction"] == pytest.approx([result["crashed_fraction"]])
        assert logged[f"{tag}/changed_action_rate"] == pytest.approx([result["changed_action_rate"]])


def test_each_run_gets_its_own_folder_with_results(tmp_path, monkeypatch) -> None:
    class _FixedTime(datetime):
        @classmethod
        def now(cls, tz=None) -> datetime:
            return datetime(2026, 11, 25, 22, 10, 5)

    monkeypatch.setattr(attack_logging, "datetime", _FixedTime)
    checkpoint: dict = _checkpoint("highway")
    reports: list[dict] = [evaluate_attacked(_args(checkpoint, tmp_path)) for _ in range(2)]
    root: Path = tmp_path / "runs" / "attack_evaluation"
    folders: list[str] = sorted(path.name for path in root.iterdir())
    assert folders == ["minbest_1of5_25_22-10-05", "minbest_1of5_25_22-10-05_2"]
    for name, report in zip(folders, reports):
        assert json.loads((root / name / "results.json").read_text()) == report
        assert _logged_scalars(root / name)


def test_explicit_run_name_is_not_reused(tmp_path) -> None:
    checkpoint: dict = _checkpoint("highway")
    for _ in range(2):
        evaluate_attacked(_args(checkpoint, tmp_path, run_name="run"))
    root: Path = tmp_path / "runs" / "attack_evaluation"
    assert sorted(path.name for path in root.iterdir()) == ["run", "run_2"]
    assert (root / "run_2" / "results.json").is_file()


def test_no_attacked_cars_are_logged_as_clean(tmp_path) -> None:
    evaluate_attacked(_args(_checkpoint("highway"), tmp_path, attacked_agents=0, run_name="run"))
    logged = _logged_scalars(tmp_path / "runs" / "attack_evaluation" / "run")
    assert set(logged) == {
        f"clean/{name}"
        for name in (
            "episode_reward",
            "episode_crashed",
            "episode_crashed_fraction",
            "reward_mean",
            "reward_std",
            "crash_rate",
            "crashed_fraction",
        )
    }


def test_env_seeds_are_the_same_for_every_epsilon_and_count(
    checkpoint, tmp_path, monkeypatch
) -> None:
    starts: list[tuple[int | None, np.ndarray]] = []
    start_episode = DqnPlayer.start_episode

    def record(self: DqnPlayer, seed: int | None = None) -> None:
        start_episode(self, seed)
        starts.append((seed, self._obs))

    monkeypatch.setattr(DqnPlayer, "start_episode", record)
    for count in (1, "all"):
        evaluate_attacked(_args(checkpoint, tmp_path, attacked_agents=count, seed=7))
    assert [seed for seed, _ in starts] == [7, 8] * 4
    for index, (_, obs) in enumerate(starts):
        np.testing.assert_array_equal(obs, starts[index % EPISODES][1])
    assert not np.array_equal(starts[0][1], starts[1][1])


def test_zero_cars_and_zero_epsilon_match_natural_policy(checkpoint, tmp_path) -> None:
    returns, crashes = _natural_episodes(checkpoint)
    no_cars: dict = evaluate_attacked(
        _args(checkpoint, tmp_path, attacked_agents=0, attack_eps=[0.1, 0.3])
    )
    no_eps: dict = evaluate_attacked(
        _args(checkpoint, tmp_path, attacked_agents=0, attack_eps=None)
    )
    zero_eps: dict = evaluate_attacked(
        _args(checkpoint, tmp_path, attacked_agents="all", attack_eps=[0.0])
    )
    assert no_cars["results"] == no_eps["results"]
    for report in (no_cars, zero_eps):
        assert len(report["results"]) == 1
        assert report["results"][0]["episode_returns"] == returns
        assert report["results"][0]["episode_crashes"] == crashes
    assert no_cars["results"][0]["changed_action_rate"] is None
    assert no_cars["results"][0]["episode_attacked_cars"] == [[]] * EPISODES


def test_epsilons_ignore_the_checkpoint_eps_final(checkpoint, tmp_path) -> None:
    checkpoint["eps_final"] = 0.05
    report: dict = evaluate_attacked(_args(checkpoint, tmp_path, attack_eps=[0.02]))
    assert report["settings"]["epsilons"] == [0.02]
    assert [result["epsilon"] for result in report["results"]] == [0.02]


def test_missing_epsilon_is_rejected_before_creating_the_player(
    checkpoint, tmp_path, monkeypatch
) -> None:
    def fail(*args, **kwargs) -> None:
        raise AssertionError("a player was created")

    checkpoint["eps_final"] = 0.05
    monkeypatch.setattr(DqnPlayer, "__init__", fail)
    with pytest.raises(ValueError, match="--attack-eps is required"):
        evaluate_attacked(_args(checkpoint, tmp_path, attack_eps=None))
    assert not (tmp_path / "runs" / "attack_evaluation").exists()


def test_zero_cars_need_no_epsilon(checkpoint, tmp_path) -> None:
    report: dict = evaluate_attacked(
        _args(checkpoint, tmp_path, attacked_agents=0, attack_eps=None)
    )
    assert report["settings"]["epsilons"] == [0.0]
    assert [result["epsilon"] for result in report["results"]] == [0.0]


def test_attack_changes_only_the_attacked_cars(checkpoint) -> None:
    player: DqnPlayer = build_dqn_player(checkpoint, render=False)
    player.start_episode(seed=0)
    assert player._obs is not None
    clean: list[int] = player._greedy_actions(player._obs)
    assert player.attack_counts == (0, 0)
    attack: ObservationAttack = build_attack("minbest", 0)
    everyone: list[int] = _actions_under_attack(player, attack, 1.0, list(range(N_AGENTS)))
    changed: list[int] = [car for car in range(N_AGENTS) if everyone[car] != clean[car]]
    assert changed
    assert player.attack_counts == (N_AGENTS, len(changed))

    expected: list[int] = list(clean)
    expected[changed[0]] = everyone[changed[0]]
    assert _actions_under_attack(player, attack, 1.0, [changed[0]]) == expected
    assert player.attack_counts == (N_AGENTS + 1, len(changed) + 1)
    player.close()


@pytest.mark.parametrize(
    "attack, constant", [(_fake_attack, 0.5), (_FakeAttack(scale=-2.0), -1.0)]
)
def test_player_uses_the_attack_it_is_given(checkpoint, monkeypatch, attack, constant) -> None:
    player: DqnPlayer = build_dqn_player(checkpoint, render=False)
    player.start_episode(seed=0)
    assert player._obs is not None
    seen: list[torch.Tensor] = []
    forward = player._policy.forward

    def record(actor_obs: torch.Tensor) -> torch.Tensor:
        seen.append(actor_obs)
        return forward(actor_obs)

    monkeypatch.setattr(player._policy, "forward", record)
    cars: list[int] = [0, 2]
    actions: list[int] = _actions_under_attack(player, attack, 0.5, cars)

    clean, perturbed = seen
    expected: torch.Tensor = clean.clone()
    expected[cars, : checkpoint["obs_dim"]] = constant
    assert torch.equal(perturbed, expected)
    with torch.no_grad():
        assert actions == forward(expected).argmax(dim=1).tolist()
    player.close()


def test_unknown_attack_is_rejected_before_creating_the_player(
    checkpoint, tmp_path, monkeypatch
) -> None:
    def fail(*args, **kwargs) -> None:
        raise AssertionError("a player was created")

    monkeypatch.setattr(DqnPlayer, "__init__", fail)
    with pytest.raises(ValueError, match="Unknown attack: 'unknown'. Available: minbest, pgd, random"):
        evaluate_attacked(_args(checkpoint, tmp_path, attack="unknown"))


def test_registry_lists_every_attack() -> None:
    assert sorted(ATTACK_BUILDERS) == ["minbest", "pgd", "random"]
    for name in ATTACK_BUILDERS:
        assert callable(build_attack(name, 0))


@pytest.mark.parametrize("name", ["minbest", "pgd", "random"])
def test_every_attack_at_zero_epsilon_matches_natural_policy(name, tmp_path) -> None:
    checkpoint: dict = _checkpoint("highway")
    returns, crashes = _natural_episodes(checkpoint)
    report: dict = evaluate_attacked(
        _args(checkpoint, tmp_path, attack=name, attacked_agents="all", attack_eps=[0.0])
    )
    assert report["results"][0]["episode_returns"] == returns
    assert report["results"][0]["episode_crashes"] == crashes
    assert report["results"][0]["changed_action_rate"] == 0.0


@pytest.mark.parametrize("name", ["pgd", "random"])
def test_seeded_attacks_are_reproducible(name, tmp_path) -> None:
    checkpoint: dict = _checkpoint("highway")
    reports: list[dict] = [
        evaluate_attacked(_args(checkpoint, tmp_path, attack=name, attack_eps=[0.3], seed=seed))
        for seed in (0, 0)
    ]
    assert reports[0]["results"] == reports[1]["results"]


@pytest.mark.parametrize("count", [0, N_AGENTS + 1])
def test_invalid_render_agents_are_rejected(checkpoint, tmp_path, count) -> None:
    with pytest.raises(ValueError, match="--render-agents must be between 1 and 5"):
        evaluate_attacked(_args(checkpoint, tmp_path, render_agents=count))


def test_render_marks_the_attacked_cars_at_episode_start(monkeypatch) -> None:
    checkpoint: dict = _checkpoint("highway")
    player: DqnPlayer = build_dqn_player(checkpoint, render=False)
    player._render = True  # marks the cars without opening a window
    mask: torch.Tensor = torch.zeros(N_AGENTS, dtype=torch.bool)
    mask[[1, 3]] = True
    player.set_attack(build_attack("minbest", 0), 0.1, mask)
    player.start_episode(seed=0)
    vehicles = player._env.unwrapped.controlled_vehicles
    assert [bool(getattr(vehicle, "attacked", False)) for vehicle in vehicles] == mask.tolist()
    player.close()


def test_headless_player_creates_no_window(checkpoint) -> None:
    player: DqnPlayer = build_dqn_player(checkpoint, render=False)
    player.start_episode(seed=0)
    player.step()
    assert player._env.unwrapped.render_mode is None
    assert player._env.unwrapped.viewer is None
    player.close()


@pytest.mark.parametrize("algorithm", ["mappo", "wocar_ppo", None])
def test_wrong_algorithm_is_rejected(tmp_path, algorithm) -> None:
    checkpoint: dict = {} if algorithm is None else {"algorithm": algorithm}
    with pytest.raises(ValueError, match="only supports wocar_dqn"):
        evaluate_attacked(_args(checkpoint, tmp_path))


@pytest.mark.parametrize("count", [-1, N_AGENTS + 1])
def test_invalid_car_count_is_rejected(tmp_path, count) -> None:
    checkpoint: dict = {"algorithm": "wocar_dqn", "n_agents": N_AGENTS}
    with pytest.raises(ValueError, match="--attacked-agents must be between 0 and 5"):
        evaluate_attacked(_args(checkpoint, tmp_path, attacked_agents=count))


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--attack-eps=-0.1"], "must be a finite number >= 0"),
        (["--attack-eps", "nan"], "must be a finite number >= 0"),
        (["--attack-eps", "0.1", "--attacked-agents=-1"], "must be a count >= 0 or 'all'"),
        ([], "--attack-eps (or --epsilon) is required with --attack"),
        (["--attacked-agents", "0"], "--attack-eps (or --epsilon) is required with --attack"),
    ],
)
def test_script_rejects_invalid_flags(flags, message) -> None:
    command: list[str] = [sys.executable, str(SCRIPT), "--eval", "unused.pt", "--attack", "minbest"]
    result = subprocess.run(command + flags, capture_output=True, text=True)
    assert result.returncode == 2
    assert message in result.stderr


def _clean_and_attacked_obs(
    checkpoint: dict, monkeypatch, attack_name: str, epsilon: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Observations the policy sees in one decision: clean, then with every car attacked."""
    player: DqnPlayer = build_dqn_player(checkpoint, render=False)
    player.start_episode(seed=0)
    for _ in range(5):  # let the agents move, so positions and velocities are not trivial
        player.step()
    seen: list[torch.Tensor] = []
    forward = player._policy.forward

    def record(actor_obs: torch.Tensor) -> torch.Tensor:
        seen.append(actor_obs.detach().clone())
        return forward(actor_obs)

    monkeypatch.setattr(player._policy, "forward", record)
    _actions_under_attack(player, build_attack(attack_name, seed=0), epsilon, list(range(N_AGENTS)))
    player.close()
    return seen[0], seen[-1]  # gradient attacks call the policy in between


@pytest.mark.parametrize("attack_name", sorted(ATTACK_BUILDERS))
def test_attacks_do_not_clip_unbounded_simple_spread_observations(monkeypatch, attack_name) -> None:
    epsilon: float = 1e-3
    obs_dim: int = ENV_SIZES["simple_spread"][0]
    clean, attacked = _clean_and_attacked_obs(
        _checkpoint("simple_spread"), monkeypatch, attack_name, epsilon
    )
    assert (clean[:, :obs_dim].abs() > 1.0).any()  # a [-1, 1] clamp would move these features
    assert (attacked - clean).abs().max() <= epsilon + 1e-6
    assert torch.equal(attacked[:, obs_dim:], clean[:, obs_dim:])  # agent IDs unchanged


@pytest.mark.parametrize("attack_name", sorted(ATTACK_BUILDERS))
def test_attacks_still_clip_highway_observations_to_the_unit_range(monkeypatch, attack_name) -> None:
    obs_dim: int = ENV_SIZES["highway"][0]
    clean, attacked = _clean_and_attacked_obs(_checkpoint("highway"), monkeypatch, attack_name, 5.0)
    assert attacked[:, :obs_dim].abs().max() <= 1.0
    assert not torch.equal(attacked, clean)


def test_simple_spread_attacked_evaluation_has_no_crash_rate(tmp_path, capsys) -> None:
    args: Namespace = _args(_checkpoint("simple_spread"), tmp_path, run_name="run")
    report: dict = evaluate_attacked(args)
    assert report["settings"]["env"] == "simple_spread"
    for result in report["results"]:
        assert result["crash_rate"] is None
        assert result["episode_crashes"] == [None] * EPISODES
        assert np.isfinite(result["episode_returns"]).all()
    assert "crash_rate=n/a" in capsys.readouterr().out
    logged = _logged_scalars(tmp_path / "runs" / "attack_evaluation" / "run")
    assert logged and not any("crash" in tag for tag in logged)


def test_simple_spread_attacked_evaluation_has_no_crashed_fraction(tmp_path, capsys) -> None:
    args: Namespace = _args(_checkpoint("simple_spread"), tmp_path, run_name="run")
    report: dict = evaluate_attacked(args)
    for result in report["results"]:
        assert result["crashed_fraction"] is None
        assert result["episode_crashed_fractions"] == [None] * EPISODES
    assert "crashed_fraction=n/a" in capsys.readouterr().out
    logged = _logged_scalars(tmp_path / "runs" / "attack_evaluation" / "run")
    assert not any("crashed_fraction" in tag for tag in logged)


# Attacked cars and teammates


def _episode(
    attacked_cars: list[int], agent_returns: list[float] | None, agent_crashed: list[bool] | None
) -> EpisodeResult:
    """An episode with only the per-car values that matter for the split."""
    team_return: float = float(np.mean(agent_returns)) if agent_returns is not None else 0.0
    return EpisodeResult(
        team_return, None, None, attacked_cars, 0, 0,
        agent_returns=agent_returns, agent_crashed=agent_crashed,
    )


def test_summary_splits_attacked_car_and_teammates() -> None:
    episodes: list[EpisodeResult] = [
        _episode([1], [1.0, 4.0, 3.0], [False, True, True]),
        _episode([1], [5.0, 0.0, 7.0], [False, False, False]),
    ]
    result: dict = _summarize(0.1, episodes)
    assert result["attacked_return_mean"] == pytest.approx(2.0)  # 4 and 0
    assert result["attacked_return_std"] == pytest.approx(2.0)
    assert result["teammate_return_mean"] == pytest.approx(4.0)  # (1 + 3) / 2 and (5 + 7) / 2
    assert result["teammate_return_std"] == pytest.approx(2.0)
    assert result["teammate_crash_rate"] == pytest.approx(0.25)  # 1 of 2, then 0 of 2
    assert result["episode_agent_returns"] == [[1.0, 4.0, 3.0], [5.0, 0.0, 7.0]]
    assert result["episode_agent_crashed"] == [[False, True, True], [False, False, False]]
    assert result["return_mean"] == pytest.approx(np.mean([8 / 3, 4.0]))  # team keys unchanged


def test_summary_without_attacked_cars_has_only_teammates() -> None:
    result: dict = _summarize(0.0, [_episode([], [1.0, 2.0, 3.0], [True, False, False])])
    assert result["attacked_return_mean"] is None
    assert result["attacked_return_std"] is None
    assert result["teammate_return_mean"] == pytest.approx(2.0)
    assert result["teammate_crash_rate"] == pytest.approx(1 / 3)


def test_summary_with_every_car_attacked_has_no_teammates() -> None:
    result: dict = _summarize(0.1, [_episode([0, 1, 2], [1.0, 2.0, 3.0], [True, False, False])])
    assert result["attacked_return_mean"] == pytest.approx(2.0)
    assert result["teammate_return_mean"] is None
    assert result["teammate_return_std"] is None
    assert result["teammate_crash_rate"] is None


def test_summary_without_crashes_has_no_teammate_crash_rate() -> None:
    result: dict = _summarize(0.1, [_episode([1], [1.0, 2.0, 3.0], None)])
    assert result["teammate_return_mean"] == pytest.approx(2.0)
    assert result["teammate_crash_rate"] is None
    assert result["episode_agent_crashed"] == [None]


def test_summary_without_per_car_values_has_none() -> None:
    result: dict = _summarize(0.1, [_episode([1], None, None)])
    for key in (
        "attacked_return_mean", "attacked_return_std", "teammate_return_mean",
        "teammate_return_std", "teammate_crash_rate",
    ):
        assert result[key] is None
    assert result["episode_agent_returns"] == [None]


class _ScriptedEnv:
    """Returns fixed per-car rewards and terminations, one entry per step."""

    def __init__(self, obs_dim: int, rewards: list[list[float]], terminated: list[list[bool]]) -> None:
        self._obs = np.zeros((N_AGENTS, obs_dim), dtype=np.float32)
        self._rewards = rewards
        self._terminated = terminated
        self._step = 0
        self.unwrapped = self

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        self._step = 0
        return self._obs, {}

    def step(self, actions: tuple[int, ...]) -> tuple:
        rewards, terminated = self._rewards[self._step], self._terminated[self._step]
        self._step += 1
        return self._obs, rewards, terminated, False, {}

    def close(self) -> None:
        pass


def test_player_masks_each_cars_return_after_it_terminates() -> None:
    checkpoint: dict = _checkpoint("highway")
    player: DqnPlayer = build_dqn_player(checkpoint, render=False)
    player._env.close()
    rewards: list[list[float]] = [[1.0] * N_AGENTS, [2.0] * N_AGENTS, [4.0] * N_AGENTS]
    car_0_ends: list[bool] = [True] + [False] * (N_AGENTS - 1)
    terminated: list[list[bool]] = [[False] * N_AGENTS, car_0_ends, [True] * N_AGENTS]
    player._env = _ScriptedEnv(checkpoint["obs_dim"], rewards, terminated)
    player.start_episode(seed=0)
    results = [player.step() for _ in range(3)]
    assert results[-1].finished
    # car 0 keeps its own reward of the step it terminates in, then adds 0
    assert results[-1].agent_returns == [3.0] + [7.0] * (N_AGENTS - 1)
    assert sum(result.reward for result in results) == pytest.approx(np.mean(results[-1].agent_returns))
    assert results[-1].agent_crashed is None  # no vehicles
    player.start_episode(seed=0)
    assert player.step().agent_returns == [1.0] * N_AGENTS  # reset per episode
