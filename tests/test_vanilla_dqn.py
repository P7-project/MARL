from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from rich.console import Console
from torch import Tensor, nn

import src.marl.woca_r_rl.dqn as dqn_module
from src.marl.vanilla_dqn import VanillaDQNConfig, VanillaDQNTrainer
from src.marl.woca_r_rl.dqn import (
    Batch,
    ReplayBuffer,
    WocaRDQNTrainer,
    _add_alive_transitions,
    _build_robust_q,
    _build_trainer,
    build_dqn_player,
    train_dqn,
)

STATE_DIM: int = 4
NUM_ACTIONS: int = 3
HIDDEN: int = 16
BATCH_SIZE: int = 8
TAU: float = 0.1
DEVICE: torch.device = torch.device("cpu")
PARITY_OBS_DIM: int = 3
PARITY_AGENTS: int = 1  # input = obs + one-hot ID = STATE_DIM
PARITY_UPDATES: int = 20


# --------------------------------------------------------------------------- #
# VanillaDQNTrainer
# --------------------------------------------------------------------------- #


def test_target_starts_equal_to_the_online_network() -> None:
    trainer = _make_trainer()

    assert _distance(trainer._target_q, trainer._q) == 0.0


def test_update_on_a_random_batch_gives_a_finite_loss() -> None:
    trainer = _make_trainer()

    metrics = trainer.update(_random_batch(), step=0)

    assert torch.isfinite(torch.tensor(metrics.td_loss))
    for parameter in trainer._q.parameters():
        assert torch.isfinite(parameter).all()


def test_soft_update_moves_the_target_by_tau_toward_the_online_network() -> None:
    trainer = _make_trainer()
    old_target: list[Tensor] = _snapshot(trainer._target_q)

    trainer.update(_random_batch(), step=0)

    assert _distance(trainer._target_q, trainer._q) > 0.0
    for old, target, online in zip(old_target, trainer._target_q.parameters(), trainer._q.parameters()):
        assert torch.allclose(target, old + TAU * (online - old), atol=1e-6)
        assert torch.linalg.norm(target - online) <= torch.linalg.norm(old - online)


def test_target_network_is_not_trained_by_the_optimizer() -> None:
    trainer = _make_trainer()

    trainer.update(_random_batch(), step=0)

    for parameter in trainer._target_q.parameters():
        assert not parameter.requires_grad
        assert parameter.grad is None


def test_terminal_transitions_use_only_the_reward() -> None:
    trainer = _make_trainer()
    batch = _random_batch()._replace(terminated=torch.ones(BATCH_SIZE))

    assert torch.allclose(trainer._targets(batch), batch.rewards)


@pytest.mark.parametrize("use_double_dqn", [False, True])
def test_targets_match_the_dqn_formula(use_double_dqn: bool) -> None:
    trainer = _make_trainer(use_double_dqn=use_double_dqn)
    trainer.update(_random_batch(seed=5), step=0)  # makes Q and Q' differ
    batch = _random_batch()

    with torch.no_grad():
        target_values = trainer._target_q(batch.next_states)
        if use_double_dqn:
            best = trainer._q(batch.next_states).argmax(dim=1, keepdim=True)
            next_values = target_values.gather(1, best).squeeze(1)
        else:
            next_values = target_values.max(dim=1).values
    expected = batch.rewards + 0.9 * (1.0 - batch.terminated) * next_values

    assert torch.allclose(trainer._targets(batch), expected)


def test_select_action_without_exploration_is_the_greedy_action_of_q() -> None:
    trainer = _make_trainer()
    state = _random_batch().states[0]

    with torch.no_grad():
        greedy = int(trainer._q(state.unsqueeze(0)).argmax(dim=1))

    assert trainer.select_action(state, exploration_probability=0.0) == greedy


# --------------------------------------------------------------------------- #
# Parity with the Q_v path of WocaR-DQN
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("use_double_dqn", [False, True])
def test_updates_match_the_vanilla_q_path_of_wocar_dqn(use_double_dqn: bool) -> None:
    vanilla = _make_trainer(use_double_dqn=use_double_dqn)
    wocar = _make_wocar_trainer(use_double_dqn=use_double_dqn)
    _copy_parameters(vanilla._q, wocar._vanilla_q)
    _copy_parameters(vanilla._q, wocar._target_vanilla_q)

    for update in range(PARITY_UPDATES):
        batch = _random_batch(seed=100 + update)
        vanilla_loss = vanilla.update(batch, step=update).td_loss
        wocar_loss = wocar._update_vanilla_q(batch)  # only Q_v: no IBP, Q_phi or Q_r
        wocar._soft_update_target()

        assert vanilla_loss == pytest.approx(wocar_loss, abs=1e-6)

    _assert_same_parameters(vanilla._q, wocar._vanilla_q)
    _assert_same_parameters(vanilla._target_q, wocar._target_vanilla_q)


# --------------------------------------------------------------------------- #
# train_dqn with update_function "dqn"
# --------------------------------------------------------------------------- #


def test_short_dqn_training_saves_a_checkpoint_that_loads(tmp_path: Path) -> None:
    save: Path = tmp_path / "model.pt"

    train_dqn(_train_args(tmp_path, save), Console(quiet=True))

    checkpoint: dict = torch.load(save)  # weights_only by default
    assert checkpoint["algorithm"] == "dqn"
    assert "q" in checkpoint
    assert "robust_q" not in checkpoint
    assert checkpoint["episode_ending"] == "fleet"
    player = build_dqn_player(checkpoint, render=False)
    player.start_episode(seed=0)
    player.step()
    player.close()


def test_training_saves_a_checkpoint_every_checkpoint_every_steps(tmp_path: Path, monkeypatch) -> None:
    save: Path = tmp_path / "model.pt"
    args: Namespace = _train_args(tmp_path, save)
    args.checkpoint_every = 10
    writes: list[Path] = []
    original_save = torch.save

    def counting_save(obj, path, *save_args, **save_kwargs) -> None:
        writes.append(Path(path))
        original_save(obj, path, *save_args, **save_kwargs)

    monkeypatch.setattr(torch, "save", counting_save)

    train_dqn(args, Console(quiet=True))

    assert writes == [save, save, save, save]  # steps 10, 20, 30 and the final save


def test_training_saves_the_checkpoint_on_keyboard_interrupt(tmp_path: Path, monkeypatch) -> None:
    save: Path = tmp_path / "model.pt"
    args: Namespace = _train_args(tmp_path, save)
    calls: list[int] = []
    original_select = dqn_module._select_actions

    def interrupting_select(*select_args, **select_kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original_select(*select_args, **select_kwargs)

    monkeypatch.setattr(dqn_module, "_select_actions", interrupting_select)

    with pytest.raises(KeyboardInterrupt):
        train_dqn(args, Console(quiet=True))

    assert save.is_file()
    assert torch.load(save)["algorithm"] == "dqn"


def test_checkpoint_saves_the_requested_episode_ending(tmp_path: Path) -> None:
    save: Path = tmp_path / "model.pt"
    args: Namespace = _train_args(tmp_path, save)
    args.episode_ending = "per_car"

    train_dqn(args, Console(quiet=True))

    checkpoint: dict = torch.load(save)
    assert checkpoint["episode_ending"] == "per_car"
    player = build_dqn_player(checkpoint, render=False)
    assert player._env.unwrapped.config["episode_ending"] == "per_car"
    player.close()


def test_checkpoint_without_episode_ending_loads_with_fleet_ending() -> None:
    checkpoint: dict = {
        "algorithm": "dqn",
        "q": _build_robust_q(25 + 2, 5, HIDDEN, DEVICE).state_dict(),
        "n_agents": 2,
        "obs_dim": 25,
        "n_actions": 5,
        "hidden": HIDDEN,
        "dqn_env": "highway",
    }
    player = build_dqn_player(checkpoint, render=False)
    assert player._env.unwrapped.config["episode_ending"] == "fleet"
    player.start_episode(seed=0)
    player.step()
    player.close()


# --------------------------------------------------------------------------- #
# _add_alive_transitions
# --------------------------------------------------------------------------- #


def test_dead_car_stores_its_terminal_transition_once_and_then_nothing() -> None:
    buffer = ReplayBuffer(10, STATE_DIM, DEVICE)
    states: Tensor = torch.arange(3 * STATE_DIM, dtype=torch.float32).reshape(3, STATE_DIM)
    next_states: Tensor = states + 100
    rewards = np.array([-1.0, 0.5, 0.7], dtype=np.float32)
    alive = np.ones(3, dtype=np.bool_)

    alive = _add_alive_transitions(
        buffer, alive, states, [0, 1, 2], rewards, next_states, np.array([True, False, False])
    )
    assert alive.tolist() == [False, True, True]
    assert len(buffer) == 3
    assert buffer._terminated[:3].tolist() == [1.0, 0.0, 0.0]
    assert buffer._rewards[0] == -1.0

    alive = _add_alive_transitions(
        buffer, alive, states, [0, 1, 2], rewards, next_states, np.array([True, False, False])
    )
    assert alive.tolist() == [False, True, True]
    assert len(buffer) == 5  # car 0 stored nothing
    assert torch.equal(buffer._states[3:5], states[1:])
    assert buffer._terminated[:5].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #


def _make_trainer(use_double_dqn: bool = False) -> VanillaDQNTrainer:
    torch.manual_seed(0)
    q_network = _build_robust_q(STATE_DIM, NUM_ACTIONS, HIDDEN, DEVICE)
    target_network = _build_robust_q(STATE_DIM, NUM_ACTIONS, HIDDEN, DEVICE)
    config = VanillaDQNConfig(
        num_actions=NUM_ACTIONS,
        discount_factor=0.9,
        target_update_coefficient=TAU,
        learning_rate=1e-2,
        use_double_dqn=use_double_dqn,
    )
    return VanillaDQNTrainer(q_network, target_network, config)


def _make_wocar_trainer(use_double_dqn: bool) -> WocaRDQNTrainer:
    """WocaR-DQN with the same sizes and Q_v hyperparameters as _make_trainer."""
    args = Namespace(
        hidden=HIDDEN,
        gamma=0.9,
        tau=TAU,
        lr=1e-2,
        double_dqn=use_double_dqn,
        total_steps=100,
        warmup=10,
        eps_final=0.01,
        kappa_wst_start_fraction=1 / 3,
        dqn_kappa_wst_final=0.5,
        kappa_reg=0.01,
        regularizer_margin=1.0,
        bound_method="IBP",
    )
    return _build_trainer(PARITY_OBS_DIM, PARITY_AGENTS, NUM_ACTIONS, args, DEVICE)


def _copy_parameters(source: nn.Module, destination: nn.Module) -> None:
    """Copy by parameter name; BoundedModule and the plain mlp share them, unlike their state_dict keys."""
    source_parameters = dict(source.named_parameters())
    destination_parameters = dict(destination.named_parameters())
    assert source_parameters.keys() == destination_parameters.keys()
    with torch.no_grad():
        for name, parameter in destination_parameters.items():
            parameter.copy_(source_parameters[name])


def _assert_same_parameters(first: nn.Module, second: nn.Module) -> None:
    second_parameters = dict(second.named_parameters())
    for name, parameter in first.named_parameters():
        assert torch.allclose(parameter, second_parameters[name], atol=1e-6), name


def _random_batch(seed: int = 1) -> Batch:
    generator = torch.Generator().manual_seed(seed)
    return Batch(
        states=torch.rand(BATCH_SIZE, STATE_DIM, generator=generator) * 2 - 1,
        actions=torch.randint(NUM_ACTIONS, (BATCH_SIZE,), generator=generator),
        rewards=torch.rand(BATCH_SIZE, generator=generator),
        next_states=torch.rand(BATCH_SIZE, STATE_DIM, generator=generator) * 2 - 1,
        terminated=torch.tensor([0.0, 1.0] * (BATCH_SIZE // 2)),
    )


def _train_args(tmp_path: Path, save: Path) -> Namespace:
    return Namespace(
        update_function="dqn",
        dqn_env="highway",
        agents=2,
        reward="team",
        team_weight=0.0,
        seed=0,
        total_steps=40,
        warmup=20,
        buffer_size=1000,
        batch_size=8,
        hidden=HIDDEN,
        lr=1e-4,
        gamma=0.99,
        tau=0.005,
        double_dqn=False,
        explore_steps=20,
        explore_final=0.05,
        logdir=str(tmp_path / "runs"),
        run_name="run",
        save=str(save),
        render=False,
    )


def _snapshot(module: nn.Module) -> list[Tensor]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def _distance(first: nn.Module, second: nn.Module) -> float:
    return sum(
        float(torch.linalg.norm(a - b)) for a, b in zip(first.parameters(), second.parameters())
    )
