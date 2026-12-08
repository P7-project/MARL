import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import gymnasium as gym
import optuna
import pytest

ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG: str = str(ROOT / "configs" / "test" / "wocar_dqn_highway_individual_per_car.json")
VANILLA_CONFIG: str = str(ROOT / "configs" / "test" / "dqn_highway_individual_per_car.json")
WOCAR_CONFIG: str = str(ROOT / "configs" / "test" / "wocar_dqn_highway_individual_per_car.json")  # same setup as VANILLA_CONFIG
MPE_CONFIG: str = str(ROOT / "configs" / "test" / "wocar_dqn_simple_spread_3agents_1M.json")
FIXED_PARAMS: dict = {"kappa_reg": 0.3, "dqn_kappa_wst_final": 0.7}
VANILLA_PARAMS: dict = {"lr": 3e-4, "batch_size": 32, "hidden": 64, "tau": 0.01}


@pytest.fixture(scope="module")
def tune():
    """scripts/tune.py, imported only here.

    It imports the package as ``marl``, while the other tests use ``src.marl``, so the
    second copy of marl.env re-registers the gym envs with its own classes. Putting the
    registry back keeps that from leaking into the other test files.
    """
    registry: dict = dict(gym.registry)
    import scripts.tune as tune_module
    yield tune_module
    gym.registry.clear()
    gym.registry.update(registry)


def _options(tune, tmp_path: Path, *extra: str) -> Namespace:
    return tune.parse_options([
        "--study-name", "study", "--logdir", str(tmp_path),
        "--config", CONFIG, *extra,
    ])


def test_unknown_options_go_to_the_training_parser(tune, tmp_path) -> None:
    options: Namespace = _options(tune, tmp_path, "--total-steps", "40", "--seeds", "0", "1")
    assert options.seeds == [0, 1]
    assert options.training_args == ["--config", CONFIG, "--total-steps", "40"]


@pytest.mark.parametrize("flags", [["--seed", "1"], ["--save=model.pt"], ["--run-name", "run"], ["--render"]])
def test_flags_set_per_trial_are_rejected(tune, tmp_path, flags) -> None:
    with pytest.raises(SystemExit):
        _options(tune, tmp_path, *flags)


def test_only_wocar_dqn_is_tuned(tune, tmp_path) -> None:
    with pytest.raises(SystemExit):
        _options(tune, tmp_path, "--update-function", "mappo")


def test_trial_arguments_use_the_sampled_values_and_their_own_folders(tune, tmp_path) -> None:
    options: Namespace = _options(tune, tmp_path, "--total-steps", "40")
    hyperparameters: dict = tune.suggest_hyperparameters(optuna.trial.FixedTrial(FIXED_PARAMS), "wocar_dqn")
    first: Namespace = tune.training_args_for(options, hyperparameters, trial_number=3, seed=0)
    second: Namespace = tune.training_args_for(options, hyperparameters, trial_number=3, seed=1)

    assert {name: getattr(first, name) for name in FIXED_PARAMS} == FIXED_PARAMS
    assert first.total_steps == 40 and first.env == "highway"  # config and flags still apply
    assert (first.seed, second.seed) == (0, 1)
    assert first.run_name == "trial_0003_seed0" and second.run_name == "trial_0003_seed1"
    assert Path(first.save) == tmp_path / "study" / "trial_0003_seed0" / "model.pt"


def test_resuming_with_other_options_is_refused(tune, tmp_path) -> None:
    tune.create_study(_options(tune, tmp_path, "--total-steps", "40"))
    tune.create_study(_options(tune, tmp_path, "--total-steps", "40"))  # same options resume
    with pytest.raises(SystemExit, match="total_steps"):
        tune.create_study(_options(tune, tmp_path, "--total-steps", "80"))


def test_studies_with_the_old_environment_key_can_resume(tune, tmp_path) -> None:
    options = _options(tune, tmp_path)
    study = tune.create_study(options)
    training = options.setup["training"].copy()
    training["dqn_env"] = training.pop("env")
    del training["reward_scale"]
    study.set_user_attr("setup", {**options.setup, "training": training})

    reopened = tune.create_study(options)
    tune._check_setup_unchanged(reopened, options)


@pytest.mark.parametrize(
    ("search_flag", "base_config", "env_name"),
    [("--tune-lr", WOCAR_CONFIG, "highway"), ("--tune-all", MPE_CONFIG, "simple_spread")],
)
def test_wocar_search_trains_and_scores_only_clean_evaluation(tune, tmp_path, search_flag, base_config, env_name) -> None:
    command: list[str] = [
        sys.executable, str(ROOT / "scripts" / "tune.py"),
        "--study-name", "smoke", "--logdir", str(tmp_path), "--n-trials", "1", "--eval-episodes", "1",
        "--config", base_config, search_flag, "--total-steps", "40", "--warmup", "20",
    ]
    result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr

    study: optuna.Study = optuna.load_study(study_name="smoke", storage=f"sqlite:///{tmp_path / 'smoke' / 'study.db'}")
    [trial] = study.trials
    assert trial.state == optuna.trial.TrialState.COMPLETE
    assert trial.values == trial.user_attrs["clean_returns"]
    shared = {"lr"}
    wocar_only = set(FIXED_PARAMS)
    if search_flag == "--tune-all":
        shared.update(VANILLA_PARAMS, ["gamma", "buffer_size", "warmup", "explore_steps", "explore_final", "double_dqn"])
        wocar_only.update(["eps_final", "regularizer_margin", "kappa_wst_start_fraction"])
        assert 0 < trial.params["warmup"] < 40
        assert 0 < trial.params["explore_steps"] <= 40
    assert set(trial.params) == shared | wocar_only
    assert study.metric_names == ["clean_return"]
    assert "Best trial" in result.stdout
    config_path = tmp_path / "smoke" / "trial_0000_config.json"
    assert config_path.is_file()
    config = json.loads(config_path.read_text())
    assert config["env"] == env_name
    assert {name: config[name] for name in trial.params} == trial.params
    # Unset optional keys are written as null; the train parser rejects null for keys with choices.
    parse_config_path = tmp_path / "smoke" / "trial_0000_config_without_nulls.json"
    parse_config_path.write_text(json.dumps({name: value for name, value in config.items() if value is not None}))
    matched = tune.train_script.build_parser().parse(["--config", str(parse_config_path), "--update-function", "dqn"])
    assert matched.update_function == "dqn"
    assert {name: getattr(matched, name) for name in shared} == {
        name: config[name] for name in shared
    }
    run: Path = tmp_path / "smoke" / "trial_0000_seed0"
    assert (run / "model.pt").is_file()
    report = json.loads((run / "attack_evaluation" / "clean" / "results.json").read_text())
    assert report["settings"]["env"] == env_name
    assert report["settings"]["attacked_agents"] == 0
    assert report["results"][0]["episode_attacked_cars"] == [[]]
    assert not (run / "attack_evaluation" / "attacked").exists()


def test_changing_the_search_on_resume_is_refused(tune, tmp_path) -> None:
    tune.create_study(_options(tune, tmp_path, "--tune-lr"))
    tune.create_study(_options(tune, tmp_path, "--tune-lr"))
    with pytest.raises(SystemExit, match="tune_all"):
        tune.create_study(_options(tune, tmp_path, "--tune-all"))


@pytest.mark.parametrize("search_flag", ["--tune-lr", "--tune-all"])
def test_search_cannot_override_shared_settings(tune, tmp_path, capsys, search_flag) -> None:
    with pytest.raises(SystemExit):
        _options(tune, tmp_path, "--shared-from", "vanilla.json", search_flag)
    assert "not allowed with argument --shared-from" in capsys.readouterr().err


def _study_with_finished_trials(values: list[float], key: str = "0/100") -> optuna.Study:
    study: optuna.Study = optuna.create_study(direction="maximize")
    for value in values:
        study.add_trial(optuna.trial.create_trial(
            state=optuna.trial.TrialState.COMPLETE, value=0.0,
            user_attrs={"training_returns": {key: value}},
        ))
    return study


def _pruner(tune, trial: optuna.Trial, warmup_steps: int = 0, min_trials: int = 3):
    return tune.CleanReturnPruner(trial, seed=0, every=100, warmup_steps=warmup_steps,
                                  min_trials=min_trials, percentile=25.0)


def test_pruner_stores_the_mean_return_of_each_interval(tune) -> None:
    trial: optuna.Trial = _study_with_finished_trials([]).ask()
    pruner = _pruner(tune, trial)
    for step, episode_return in [(40, 1.0), (98, 3.0), (99, 5.0), (250, 7.0)]:
        assert not pruner(step, episode_return)
    # Steps are 0-indexed, so step 99 completes the check at 100; step 250 is the check at 200.
    assert trial.user_attrs["training_returns"] == {"0/100": 3.0, "0/200": 7.0}


def test_pruner_stops_a_trial_below_the_percentile_of_the_finished_trials(tune) -> None:
    trial: optuna.Trial = _study_with_finished_trials([10.0, 20.0, 30.0, 40.0]).ask()  # 25th percentile 17.5
    pruner = _pruner(tune, trial)
    assert pruner(99, 15.0)
    assert pruner.pruned_at == 100


def test_pruner_keeps_a_trial_at_or_above_the_percentile(tune) -> None:
    trial: optuna.Trial = _study_with_finished_trials([10.0, 20.0, 30.0, 40.0]).ask()
    assert not _pruner(tune, trial)(99, 17.5)


def test_pruner_waits_for_the_warmup_and_enough_finished_trials(tune) -> None:
    few: optuna.Trial = _study_with_finished_trials([10.0, 20.0]).ask()
    assert not _pruner(tune, few, min_trials=3)(99, -100.0)
    early: optuna.Trial = _study_with_finished_trials([10.0, 20.0, 30.0]).ask()
    assert not _pruner(tune, early, warmup_steps=200)(99, -100.0)


class _Status:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def update(self, message: str) -> None:
        self.messages.append(message)


def test_progress_tracker_reports_the_remaining_time(tune) -> None:
    tracker = tune.ProgressTracker(total_steps=200)
    status: _Status = _Status()
    tracker.show_in(status)
    assert tracker.estimated_remaining_time() is None
    assert "0/200 steps done" in status.messages[-1]

    tracker.step_done(100)
    assert tracker.estimated_remaining_time() is not None
    assert "100/200 steps done" in status.messages[-1]
    assert "remaining" in status.messages[-1]


def test_progress_tracker_drops_the_steps_of_a_stopped_trial(tune) -> None:
    tracker = tune.ProgressTracker(total_steps=200)
    tracker.step_done(40)
    tracker.finish_run(40, 100, completed=False)  # the run stopped after 40 of its 100 steps

    assert tracker.estimated_remaining_time() is not None
    tracker.skip_steps(100)  # a second seed of the trial will not run
    assert "40/40 steps done" in tracker.status_message()
    assert tracker.estimated_remaining_time() is None


def test_a_stopped_training_run_saves_no_checkpoint(tune, tmp_path) -> None:
    options: Namespace = _options(tune, tmp_path, "--total-steps", "200", "--warmup", "20")
    hyperparameters: dict = tune.suggest_hyperparameters(optuna.trial.FixedTrial(FIXED_PARAMS), "wocar_dqn")
    args: Namespace = tune.training_args_for(options, hyperparameters, trial_number=0, seed=0)
    Path(args.save).unlink()  # reserved empty by training_args_for
    steps: list[int] = []

    def stop_at_first_episode(step: int, episode_return: float) -> bool:
        steps.append(step)
        return True

    assert not tune.train_dqn(args, tune.console, stop_at_first_episode)
    assert len(steps) == 1 and steps[0] < 199
    assert not Path(args.save).exists()


def test_a_pruned_trial_is_marked_pruned_and_leaves_no_checkpoint(tune, tmp_path, monkeypatch) -> None:
    options: Namespace = _options(tune, tmp_path, "--total-steps", "40")
    saves: list[str] = []

    def stopped_training(args: Namespace, console, episode_callback) -> bool:
        saves.append(args.save)
        episode_callback.pruned_at = 100
        return False

    monkeypatch.setattr(tune, "train_dqn", stopped_training)
    study: optuna.Study = tune.create_study(options)
    study.optimize(lambda trial: tune.objective(trial, options), n_trials=1)
    [trial] = study.trials
    assert trial.state == optuna.trial.TrialState.PRUNED
    assert trial.user_attrs["pruned_at"] == {"seed": 0, "step": 100}
    assert not Path(saves[0]).exists()


def _vanilla_options(tune, tmp_path: Path, *extra: str) -> Namespace:
    return tune.parse_options(["--study-name", "vanilla", "--logdir", str(tmp_path), "--config", VANILLA_CONFIG, *extra])


def test_a_config_for_another_algorithm_is_refused(tune, tmp_path) -> None:
    with pytest.raises(SystemExit):
        _options(tune, tmp_path, "--update-function", "mappo")


def test_a_vanilla_config_tunes_vanilla_dqn_on_the_shared_knobs(tune, tmp_path) -> None:
    options: Namespace = _vanilla_options(tune, tmp_path)
    assert options.algorithm == "dqn"
    assert set(tune.suggest_hyperparameters(optuna.trial.FixedTrial(VANILLA_PARAMS), "dqn")) == set(tune.SHARED_KNOBS)
    assert set(tune.suggest_hyperparameters(optuna.trial.FixedTrial(FIXED_PARAMS), "wocar_dqn")) == set(FIXED_PARAMS)


def test_vanilla_dqn_refuses_shared_from(tune, tmp_path) -> None:
    with pytest.raises(SystemExit):
        _vanilla_options(tune, tmp_path, "--shared-from", "x.json")


def _vanilla_trial_config(tune, tmp_path: Path, *extra: str) -> Path:
    vanilla: Namespace = _vanilla_options(tune, tmp_path, *extra)
    (tmp_path / "vanilla").mkdir(exist_ok=True)
    tune.write_trial_config(vanilla, VANILLA_PARAMS, trial_number=7)
    return tmp_path / "vanilla" / "trial_0007_config.json"


def test_shared_from_takes_the_shared_knobs_of_the_vanilla_trial(tune, tmp_path) -> None:
    shared: Path = _vanilla_trial_config(tune, tmp_path)
    options: Namespace = tune.parse_options([
        "--study-name", "wocar", "--logdir", str(tmp_path),
        "--shared-from", str(shared), "--config", WOCAR_CONFIG, "--lr", "0.5",
    ])
    assert {name: getattr(options.base_training_args, name) for name in VANILLA_PARAMS} == VANILLA_PARAMS
    assert options.base_training_args.update_function == "wocar_dqn"


def test_shared_from_refuses_a_different_setup(tune, tmp_path) -> None:
    shared: Path = _vanilla_trial_config(tune, tmp_path, "--total-steps", "40")
    with pytest.raises(SystemExit):
        tune.parse_options([
            "--study-name", "wocar", "--logdir", str(tmp_path),
            "--shared-from", str(shared), "--config", WOCAR_CONFIG, "--total-steps", "80",
        ])


def test_vanilla_study_then_wocar_study_from_its_best_trial(tmp_path) -> None:
    common: list[str] = ["--logdir", str(tmp_path), "--n-trials", "1", "--eval-episodes", "1",
                         "--total-steps", "40", "--warmup", "20"]
    vanilla = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "tune.py"), "--study-name", "vanilla", *common, "--config", VANILLA_CONFIG],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert vanilla.returncode == 0, vanilla.stderr
    shared: Path = tmp_path / "vanilla" / "trial_0000_config.json"
    assert shared.is_file()

    wocar = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "tune.py"), "--study-name", "wocar", *common,
         "--shared-from", str(shared), "--config", WOCAR_CONFIG],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert wocar.returncode == 0, wocar.stderr
    study: optuna.Study = optuna.load_study(study_name="wocar", storage=f"sqlite:///{tmp_path / 'wocar' / 'study.db'}")
    [trial] = study.trials
    assert trial.state == optuna.trial.TrialState.COMPLETE and len(trial.values) == 1
    assert set(trial.params) == {"kappa_reg", "dqn_kappa_wst_final"}


@pytest.mark.parametrize("flags", [["--attack", "pgd"], ["--attack-eps=0.01"], ["--attacked-agents", "1"]])
@pytest.mark.parametrize("config", [VANILLA_CONFIG, WOCAR_CONFIG])
def test_tuning_rejects_attack_flags(tune, tmp_path, capsys, config, flags) -> None:
    with pytest.raises(SystemExit):
        tune.parse_options(["--study-name", "study", "--logdir", str(tmp_path), "--config", config, *flags])
    assert "use scripts/evaluate.py" in capsys.readouterr().err


def test_editing_the_config_during_a_study_does_not_change_later_runs(tune, tmp_path) -> None:
    config: Path = tmp_path / "config.json"
    config.write_text('{"update_function": "wocar_dqn", "total_steps": 40}')
    options: Namespace = tune.parse_options([
        "--study-name", "study", "--logdir", str(tmp_path),
        "--config", str(config),
    ])
    config.write_text('{"update_function": "wocar_dqn", "total_steps": 80}')
    hyperparameters: dict = tune.suggest_hyperparameters(optuna.trial.FixedTrial(FIXED_PARAMS), "wocar_dqn")
    assert tune.training_args_for(options, hyperparameters, trial_number=0, seed=0).total_steps == 40


def test_a_study_with_other_directions_or_without_a_setup_is_refused(tune, tmp_path) -> None:
    options: Namespace = _options(tune, tmp_path)
    storage: str = f"sqlite:///{tmp_path / 'study' / 'study.db'}"
    (tmp_path / "study").mkdir()
    optuna.create_study(study_name="study", storage=storage, directions=["maximize", "maximize"])
    with pytest.raises(SystemExit, match="directions"):
        tune.create_study(options)

    other: Namespace = _options(tune, tmp_path, "--study-name", "other")
    (tmp_path / "other").mkdir()
    old = optuna.create_study(study_name="other", storage=f"sqlite:///{tmp_path / 'other' / 'study.db'}",
                              direction="maximize")
    old.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.COMPLETE, value=0.0))
    with pytest.raises(SystemExit, match="no stored setup"):
        tune.create_study(other)


def test_the_sampler_seed_differs_per_worker_and_per_restart(tune) -> None:
    seeds: set[int] = {tune.sampler_seed(0, 0, 100), tune.sampler_seed(0, 0, 101), tune.sampler_seed(0, 5, 100)}
    assert len(seeds) == 3
    assert tune.sampler_seed(0, 5, 100) == tune.sampler_seed(0, 5, 100)


def test_a_failed_trial_does_not_stop_the_worker(tune, tmp_path, monkeypatch) -> None:
    options: Namespace = _options(tune, tmp_path, "--total-steps", "40")
    saves: list[str] = []

    def failing_training(args: Namespace, console, episode_callback) -> bool:
        saves.append(args.save)
        raise RuntimeError("diverged")

    monkeypatch.setattr(tune, "train_dqn", failing_training)
    study: optuna.Study = tune.create_study(options)
    study.optimize(lambda trial: tune.objective(trial, options), n_trials=2, catch=(Exception,))
    assert [trial.state for trial in study.trials] == [optuna.trial.TrialState.FAIL] * 2
    assert not any(Path(save).exists() for save in saves)


def test_pruned_trials_count_towards_the_threshold(tune) -> None:
    study: optuna.Study = _study_with_finished_trials([10.0, 20.0, 30.0, 40.0])  # 25th percentile 17.5
    for value in [0.0, 0.0, 0.0, 0.0]:
        study.add_trial(optuna.trial.create_trial(
            state=optuna.trial.TrialState.PRUNED, user_attrs={"training_returns": {"0/100": value}},
        ))
    assert not _pruner(tune, study.ask())(99, 15.0)  # 25th percentile of all eight is 0


def test_a_worker_stops_if_another_stored_a_different_setup(tune, tmp_path) -> None:
    options: Namespace = _options(tune, tmp_path, "--total-steps", "40")
    study: optuna.Study = tune.create_study(options)
    study.set_user_attr("setup", {**options.setup, "eval_episodes": 5})  # the other worker's write won
    with pytest.raises(SystemExit, match="another worker"):
        study.optimize(lambda trial: tune.objective(trial, options), n_trials=1, catch=(Exception,))


def test_training_closes_its_env_and_writer_after_an_exception(tune, tmp_path, monkeypatch) -> None:
    import marl.woca_r_rl.dqn as dqn_module

    options: Namespace = _options(tune, tmp_path, "--total-steps", "40", "--warmup", "20")
    hyperparameters: dict = tune.suggest_hyperparameters(optuna.trial.FixedTrial(FIXED_PARAMS), "wocar_dqn")
    args: Namespace = tune.training_args_for(options, hyperparameters, trial_number=0, seed=0)
    closed: list[str] = []
    real_writer = dqn_module.SummaryWriter

    class Writer(real_writer):
        def close(self) -> None:
            closed.append("writer")
            super().close()

    monkeypatch.setattr(dqn_module, "SummaryWriter", Writer)

    def fail(step: int, episode_return: float) -> bool:
        raise RuntimeError("diverged")

    with pytest.raises(RuntimeError, match="diverged"):
        tune.train_dqn(args, tune.console, fail)
    assert closed == ["writer"]
