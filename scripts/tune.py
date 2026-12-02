"""Hyperparameter search for vanilla DQN and WocaR-DQN on clean return.

To tune WocaR-DQN first, add --tune-all to search its shared DQN and WocaR-specific
learning settings together. The environment, reward, and training budget stay fixed:

    uv run scripts/tune.py --study-name wocar_highway_all_clean --tune-all \\
        --config configs/wocar_dqn_highway_indvidual.json --n-trials 30 --seeds 0 1 2

For MPE2 Simple Spread, use configs/wocar_dqn_simple_spread_3agents_1M.json and a
separate study name. --total-steps can override the config's training budget.

Every completed trial saves a config. To train plain DQN with the winning WocaR
trial's shared settings, pass that config to scripts/train.py and add
--update-function dqn. Use the same fresh seeds for both methods.

To select shared settings using vanilla DQN first:

1. Tune vanilla DQN (update_function "dqn"). Only the knobs both methods share are
   searched (SHARED_KNOBS: lr, batch_size, hidden, tau), on the clean return alone.

       uv run scripts/tune.py --study-name dqn_highway --n-trials 30 --seeds 0 1 2 \\
           --config configs/dqn_highway_individual.json --total-steps 200000

2. Tune WocaR-DQN with the shared knobs taken from the chosen vanilla trial. Every
   finished trial writes its settings to <logdir>/<study>/trial_NNNN_config.json;
   --shared-from reads the shared knobs from such a file and refuses to start if any
   other setting both methods use (env, reward, steps, exploration, ...) differs. Only
   the WocaR-specific knobs (kappa_reg, dqn_kappa_wst_final) are searched, on clean
   return alone.

       uv run scripts/tune.py --study-name wocar_highway --n-trials 30 --seeds 0 1 2 \\
           --shared-from runs/optuna/dqn_highway/trial_0007_config.json \\
           --config configs/wocar_dqn_highway_indvidual.json --total-steps 200000

Use scripts/evaluate.py for attack evaluation after choosing a config. Options this
script does not know are passed to the training parser of train.py. Running the same
command in several terminals adds workers to the same study, and running it again
later resumes it.

Pruning stops a trial whose recent clean training return is below a low percentile
of the other trials at the same step.
--no-pruning turns it off.
"""

import argparse
import copy
import json
import os
import sys
from argparse import Namespace
from pathlib import Path
from time import time
from typing import Any, Sequence

from optuna.trial import TrialState

import numpy as np
import optuna
from rich.console import Console
from rich.status import Status
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import train as train_script
from marl.training.evaluator import evaluate_attacked
from marl.woca_r_rl.dqn import train_dqn

console = Console()

VANILLA: str = "dqn"
WOCAR: str = "wocar_dqn"
TUNED_ALGORITHMS: tuple[str, ...] = (VANILLA, WOCAR)
CLEAN_EVALUATION_ATTACK: str = "random"  # any registered name works, since no car is attacked
# Tuned on vanilla DQN, then fixed for WocaR-DQN with --shared-from.
SHARED_KNOBS: tuple[str, ...] = ("lr", "batch_size", "hidden", "tau")
# Only WocaR-DQN reads these, so they may differ between the two studies.
WOCAR_ONLY_SETTINGS: tuple[str, ...] = (
    "update_function", "eps_final", "kappa_reg", "regularizer_margin", "dqn_kappa_wst_final",
    "kappa_wst_start_fraction",
)
# Set per run, so they are neither compared nor written to a trial's config.
PER_RUN_SETTINGS: tuple[str, ...] = ("config", "seed", "logdir", "run_name", "save")
TRAINING_RETURNS_ATTR: str = "training_returns"  # trial user attr: "<seed>/<step>" -> mean training return
# Set per trial by this script, so passing them as training flags is an error.
RESERVED_TRAINING_FLAGS: tuple[str, ...] = ("--seed", "--logdir", "--run-name", "--save", "--render")
# Options that change what a trial's values mean; a resumed study must keep them.
STUDY_DEFINING_OPTIONS: tuple[str, ...] = ("seeds", "eval_episodes", "eval_seed", "shared_from")
ATTACK_FLAGS: tuple[str, ...] = ("--attack", "--attack-eps", "--attacked-agents")
# Prior vanilla studies stored these unused options as null.
LEGACY_ATTACK_OPTIONS: dict[str, None] = {"attack": None, "attack_eps": None, "attacked_agents": None}


def suggest_hyperparameters(
    trial: optuna.Trial, algorithm: str, *, tune_lr: bool = False, tune_shared: bool = False
) -> dict[str, Any]:
    """Return the trial's sampled training settings."""
    parameters: dict[str, Any] = {}
    search_shared = algorithm == VANILLA or tune_shared
    if search_shared or tune_lr:
        parameters["lr"] = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    if search_shared:
        parameters.update({
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
            "hidden": trial.suggest_categorical("hidden", [64, 128, 256]),
            "tau": trial.suggest_float("tau", 1e-3, 5e-2, log=True),
        })
    if algorithm == VANILLA:
        return parameters
    return {
        **parameters,
        "kappa_reg": trial.suggest_categorical("kappa_reg", [0.01, 0.03, 0.1, 0.3, 1.0]),
        "dqn_kappa_wst_final": trial.suggest_float("dqn_kappa_wst_final", 0.1, 1.0),
    }


def suggest_full_wocar_hyperparameters(trial: optuna.Trial, total_steps: int) -> dict[str, Any]:
    """Search WocaR's learning settings while keeping the experiment setup fixed."""
    max_warmup = min(10_000, total_steps - 1)
    max_explore_steps = min(100_000, total_steps)
    return {
        **suggest_hyperparameters(trial, WOCAR, tune_shared=True),
        "gamma": trial.suggest_categorical("gamma", [0.95, 0.97, 0.99, 0.995, 0.999]),
        "buffer_size": trial.suggest_categorical("buffer_size", [25_000, 50_000, 100_000, 200_000]),
        "warmup": trial.suggest_int("warmup", min(1_000, max_warmup), max_warmup, log=True),
        "explore_steps": trial.suggest_int(
            "explore_steps", min(10_000, max_explore_steps), max_explore_steps, log=True
        ),
        "explore_final": trial.suggest_float("explore_final", 0.01, 0.2, log=True),
        "double_dqn": trial.suggest_categorical("double_dqn", [False, True]),
        "eps_final": trial.suggest_float("eps_final", 0.001, 0.075, log=True),
        "regularizer_margin": trial.suggest_categorical("regularizer_margin", [0.25, 0.5, 1.0, 2.0]),
        "kappa_wst_start_fraction": trial.suggest_float("kappa_wst_start_fraction", 0.0, 0.5),
    }


def build_parser() -> argparse.ArgumentParser:
    # No abbreviations, so a training flag such as --seed is never read as --seeds.
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study-name", type=str, required=True)
    parser.add_argument("--storage", type=str, default=None)  # default sqlite:///<logdir>/<study-name>/study.db
    parser.add_argument("--logdir", type=str, default="runs/optuna")  # trial runs go in <logdir>/<study-name>/
    parser.add_argument("--n-trials", type=int, default=20)  # trials this worker runs
    parser.add_argument("--timeout", type=float, default=None)  # seconds; no new trial starts after it
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])  # training seeds per trial; the objective is their mean
    parser.add_argument("--eval-episodes", type=int, default=50)  # clean episodes per seed
    parser.add_argument("--eval-seed", type=int, default=10_000)  # evaluation env seeds start here, away from the training seeds
    shared_settings = parser.add_mutually_exclusive_group()
    shared_settings.add_argument("--shared-from", type=str, help="copy shared settings from a vanilla DQN trial config")
    shared_settings.add_argument("--tune-lr", action="store_true", help="also search the learning rate for WocaR-DQN")
    shared_settings.add_argument("--tune-all", action="store_true",
                                 help="search all shared and WocaR-specific learning settings for WocaR-DQN")
    parser.add_argument("--sampler-seed", type=int, default=0)
    parser.add_argument("--no-pruning", dest="pruning", action="store_false")
    parser.add_argument("--prune-every", type=int, default=10_000)  # training steps between pruning checks
    parser.add_argument("--prune-warmup-steps", type=int, default=50_000)  # no pruning before this step
    parser.add_argument("--prune-min-trials", type=int, default=5)  # other trials with a value at a check needed before pruning
    parser.add_argument("--prune-percentile", type=float, default=25.0)  # prune below this percentile of the other trials
    return parser


def parse_options(argv: Sequence[str] | None = None) -> Namespace:
    """Tuning options, with the unknown ones kept in options.training_args."""
    parser: argparse.ArgumentParser = build_parser()
    options, training_args = parser.parse_known_args(argv)
    if any(arg.split("=")[0] in ATTACK_FLAGS for arg in training_args):
        parser.error("tuning uses clean evaluation only; use scripts/evaluate.py to evaluate attacks")
    reserved: list[str] = [arg for arg in training_args if arg.split("=")[0] in RESERVED_TRAINING_FLAGS]
    if reserved:
        parser.error(f"tune.py sets these per trial, so they cannot be passed: {', '.join(reserved)}")
    if options.eval_episodes < 1:
        parser.error(f"--eval-episodes must be at least 1, got {options.eval_episodes}")
    if options.prune_every < 1:
        parser.error(f"--prune-every must be at least 1, got {options.prune_every}")
    if not 0 < options.prune_percentile < 100:
        parser.error(f"--prune-percentile must be between 0 and 100, got {options.prune_percentile}")
    if options.prune_min_trials < 1:
        parser.error(f"--prune-min-trials must be at least 1, got {options.prune_min_trials}")
    options.training_args = training_args
    # Parsed once, so editing the config file during the study cannot change later runs.
    options.base_training_args = parse_training_args(training_args)
    options.algorithm = options.base_training_args.update_function
    if options.algorithm not in TUNED_ALGORITHMS:
        parser.error(f"tune.py tunes {' and '.join(TUNED_ALGORITHMS)}, got update_function={options.algorithm}")
    if options.algorithm == VANILLA:
        if options.shared_from is not None:
            parser.error("--shared-from is only used when tuning WocaR-DQN")
        if options.tune_lr:
            parser.error("--tune-lr is only used for WocaR-DQN; vanilla DQN already searches the learning rate")
        if options.tune_all:
            parser.error("--tune-all is only used for WocaR-DQN")
        return options
    if options.tune_all and options.base_training_args.total_steps < 2:
        parser.error("--tune-all requires --total-steps of at least 2 so training can proceed after warmup")
    if options.shared_from is not None:
        apply_shared_knobs(parser, options.base_training_args, Path(options.shared_from))
    elif not (options.tune_lr or options.tune_all):
        console.print("[yellow]No --shared-from: the shared knobs come from the config, not from a vanilla DQN study.")
    return options


def apply_shared_knobs(parser: argparse.ArgumentParser, args: Namespace, shared_from: Path) -> None:
    """Take the shared knobs from a vanilla trial's config; refuse other differences.

    Everything both methods use must match, or a difference in results could come from
    the setup instead of from WocaR.
    """
    try:
        vanilla = json.loads(shared_from.read_text())
    except (OSError, json.JSONDecodeError) as error:
        parser.error(f"cannot read --shared-from {shared_from}: {error}")
    if not isinstance(vanilla, dict):
        parser.error(f"--shared-from {shared_from} must contain a JSON object")
    vanilla = _normalize_training_settings(vanilla)
    if vanilla.get("update_function") != VANILLA:
        parser.error(f"--shared-from must be a vanilla DQN trial config, got update_function={vanilla.get('update_function')}")
    missing: list[str] = [name for name in SHARED_KNOBS if name not in vanilla]
    if missing:
        parser.error(f"--shared-from {shared_from} lacks {', '.join(missing)}")
    for name in SHARED_KNOBS:
        setattr(args, name, vanilla[name])
    wocar: dict[str, Any] = json.loads(json.dumps(vars(args), default=str))
    ignored: set[str] = set(WOCAR_ONLY_SETTINGS) | set(PER_RUN_SETTINGS)
    differences: list[str] = [
        f"{name}: {vanilla.get(name)!r} (vanilla) vs {wocar.get(name)!r} (WocaR)"
        for name in sorted((set(vanilla) | set(wocar)) - ignored)
        if vanilla.get(name) != wocar.get(name)
    ]
    if differences:
        parser.error("the WocaR-DQN setup differs from the vanilla DQN one in: " + "; ".join(differences))


def parse_training_args(training_args: Sequence[str]) -> Namespace:
    """train.py's arguments, with WocaR-DQN as the default update function.

    It is only a default, so a config or flag that names vanilla DQN or another algorithm is still seen.
    """
    parser = train_script.build_parser()
    parser.set_defaults(update_function=WOCAR)
    return parser.parse(training_args)


def study_folder(options: Namespace) -> Path:
    return Path(options.logdir) / options.study_name


def create_study(options: Namespace) -> optuna.Study:
    folder: Path = study_folder(options)
    folder.mkdir(parents=True, exist_ok=True)
    # The heartbeat lets a later worker mark the trial of a killed worker as failed, instead
    # of it staying RUNNING forever.
    storage = optuna.storages.RDBStorage(
        options.storage or f"sqlite:///{folder / 'study.db'}", heartbeat_interval=60, grace_period=180
    )
    study: optuna.Study = optuna.create_study(
        study_name=options.study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
    )
    if study.directions != [optuna.study.StudyDirection.MAXIMIZE]:
        raise SystemExit(f"study {options.study_name!r} has other directions: {study.directions}. Use a new --study-name.")
    _check_same_setup(study, options)
    study.set_metric_names(["clean_return"])
    study.sampler = optuna.samplers.TPESampler(seed=sampler_seed(options.sampler_seed, len(study.trials)))
    return study


def sampler_seed(base_seed: int, trial_count: int, process_id: int | None = None) -> int:
    """A sampler seed that differs per worker and per (re)start.

    A fixed seed would make every worker, and every resumed run, propose the same
    hyperparameters again during TPE's random start-up trials.
    """
    process_id = os.getpid() if process_id is None else process_id
    return int(np.random.SeedSequence([base_seed, trial_count, process_id]).generate_state(1)[0])


def _check_same_setup(study: optuna.Study, options: Namespace) -> None:
    """Store the options on a new study; refuse to resume one that used other options."""
    setup: dict[str, Any] = {name: getattr(options, name) for name in STUDY_DEFINING_OPTIONS}
    if options.tune_lr:
        setup["tune_lr"] = True  # Distinguish the larger search while keeping older studies resumable.
    if options.tune_all:
        setup["tune_all"] = True
    # The resolved training arguments, so an edited config file is caught too.
    setup["training"] = vars(options.base_training_args)
    setup.update(LEGACY_ATTACK_OPTIONS)  # Preserve compatibility with existing clean studies.
    setup = json.loads(json.dumps(setup, default=str))  # the form the storage gives back
    options.setup = setup  # objective checks it again, see _check_setup_unchanged
    stored = _stored_setup(study)
    if stored is None:
        if study.trials:
            raise SystemExit(f"study {options.study_name!r} has trials but no stored setup; use a new --study-name")
        study.set_user_attr("setup", setup)
        return
    if stored != setup:
        raise SystemExit(
            f"study {options.study_name!r} was created with other options, so its trials are not comparable.\n"
            f"differences (stored -> chosen): {_differences(stored, setup)}\nUse a new --study-name."
        )


def _normalize_training_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Read trial configs and study metadata written before Simple Spread support."""
    settings = settings.copy()
    if "dqn_env" in settings and "env" not in settings:
        settings["env"] = settings.pop("dqn_env")
    settings.setdefault("reward_scale", None)
    return settings


def _stored_setup(study: optuna.Study) -> dict[str, Any] | None:
    stored = study.user_attrs.get("setup")
    if stored is not None and "training" in stored:
        stored = {**stored, "training": _normalize_training_settings(stored["training"])}
    return stored


def _differences(stored: dict[str, Any], chosen: dict[str, Any]) -> str:
    stored_flat: dict[str, Any] = _flatten(stored)
    chosen_flat: dict[str, Any] = _flatten(chosen)
    names: list[str] = sorted(set(stored_flat) | set(chosen_flat))
    return ", ".join(
        f"{name}: {stored_flat.get(name)!r} -> {chosen_flat.get(name)!r}"
        for name in names
        if stored_flat.get(name) != chosen_flat.get(name)
    )


def _flatten(setup: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {name: value for name, value in setup.items() if name != "training"}
    flat.update({f"training.{name}": value for name, value in setup.get("training", {}).items()})
    return flat


class CleanReturnPruner:
    """Episode callback for train_dqn that stops a trial falling behind the other trials.

    At every multiple of `every` training steps it stores the mean return of the training
    episodes that ended since the previous check on the trial, under "<seed>/<step>".
    From warmup_steps on, and once min_trials other trials have a value there, it stops
    training when that mean is below the given percentile of their means for the same
    seed and step.
    """

    def __init__(
        self, trial: optuna.Trial, seed: int, every: int, warmup_steps: int, min_trials: int, percentile: float
    ) -> None:
        self._trial: optuna.Trial = trial
        self._seed: int = seed
        self._every: int = every
        self._warmup_steps: int = warmup_steps
        self._min_trials: int = min_trials
        self._percentile: float = percentile
        self._next_check: int = every
        self._episode_returns: list[float] = []
        self.pruned_at: int | None = None  # the step of the check that stopped training

    def __call__(self, step: int, episode_return: float) -> bool:
        self._episode_returns.append(episode_return)
        steps_done: int = step + 1
        if steps_done < self._next_check:
            return False
        check: int = self._next_check
        self._next_check = (steps_done // self._every + 1) * self._every
        value: float = float(np.mean(self._episode_returns))
        self._episode_returns.clear()
        key: str = f"{self._seed}/{check}"
        returns: dict[str, float] = {**self._trial.user_attrs.get(TRAINING_RETURNS_ATTR, {}), key: value}
        self._trial.set_user_attr(TRAINING_RETURNS_ATTR, returns)
        if check < self._warmup_steps or value >= self._threshold(key):
            return False
        self.pruned_at = check
        return True

    def _threshold(self, key: str) -> float:
        """The percentile of the other trials at this check; -inf while there are too few.

        Pruned and running trials count too. With finished trials alone, every value
        would come from a trial that survived pruning, so the cut would keep rising.
        """
        others: list[optuna.trial.FrozenTrial] = self._trial.study.get_trials(
            deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED, TrialState.RUNNING)
        )
        values: list[float] = [
            trial.user_attrs[TRAINING_RETURNS_ATTR][key]
            for trial in others
            if trial.number != self._trial.number and key in trial.user_attrs.get(TRAINING_RETURNS_ATTR, {})
        ]
        if len(values) < self._min_trials:
            return float("-inf")
        return float(np.percentile(values, self._percentile))


def _check_setup_unchanged(study: optuna.Study, options: Namespace) -> None:
    """Stop this worker if another one stored a different setup.

    Two workers starting a new study at the same time can both find no stored setup;
    the last write wins, and the worker that lost must not add trials.
    """
    stored = _stored_setup(study)
    if stored != options.setup:
        raise SystemExit(
            f"another worker stored a different setup for study {options.study_name!r}; stopping. "
            f"differences (stored -> this worker): {_differences(stored or {}, options.setup)}"
        )


class ProgressTracker:
    """Reports how many training steps are left across the whole study."""

    def __init__(self, total_steps: int) -> None:
        self._total_steps: int = total_steps
        self._steps_done: int = 0
        self._start_time: float = time()
        self._status: Status | None = None

    def show_in(self, status: Status) -> None:
        self._status = status
        self._refresh()

    def step_done(self, steps: int = 1) -> None:
        self._steps_done += steps
        self._refresh()

    def skip_steps(self, steps: int) -> None:
        """Drop steps that will not run, because a trial stopped early."""
        self._total_steps -= steps
        self._refresh()

    def finish_run(self, steps_done: int, planned_steps: int, *, completed: bool) -> None:
        """Account for the steps after the last finished episode of a training run."""
        unreported: int = max(planned_steps - steps_done, 0)
        if completed:
            self.step_done(unreported)
        else:
            self.skip_steps(unreported)

    def estimated_remaining_time(self) -> float | None:
        """Seconds until all steps are done, or None if it can't be estimated yet."""
        if self._total_steps <= self._steps_done or self._steps_done == 0:
            return None
        return self._seconds_per_step() * (self._total_steps - self._steps_done)

    def status_message(self) -> str:
        remaining: float | None = self.estimated_remaining_time()
        message: str = f"[bold green]Running optuna: {self._steps_done}/{self._total_steps} steps done"
        if remaining is not None:
            message += f", ~{_format_duration(remaining)} remaining"
        return message

    def _seconds_per_step(self) -> float:
        elapsed: float = time() - self._start_time
        return elapsed / self._steps_done

    def _refresh(self) -> None:
        if self._status is not None:
            self._status.update(self.status_message())


def _format_duration(seconds: float) -> str:
    total_seconds: int = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {remaining_seconds:02d}s"
    return f"{remaining_seconds}s"


def objective(trial: optuna.Trial, options: Namespace, tracker: ProgressTracker | None = None) -> float:
    _check_setup_unchanged(trial.study, options)
    if options.tune_all:
        hyperparameters = suggest_full_wocar_hyperparameters(trial, options.base_training_args.total_steps)
    else:
        hyperparameters = suggest_hyperparameters(trial, options.algorithm, tune_lr=options.tune_lr)
    clean_returns: list[float] = []
    run_folders: list[str] = []
    for run_index, seed in enumerate(options.seeds):
        args: Namespace = training_args_for(options, hyperparameters, trial.number, seed)
        run_folders.append(str(Path(args.logdir) / args.run_name))
        trial.set_user_attr("run_folders", run_folders)
        pruner: CleanReturnPruner | None = None
        if options.pruning:
            pruner = CleanReturnPruner(
                trial, seed, options.prune_every, options.prune_warmup_steps,
                options.prune_min_trials, options.prune_percentile,
            )
        episode_callback = pruner
        steps_seen: int = 0
        if tracker is not None:
            def tracked_callback(step: int, episode_return: float) -> bool:
                nonlocal steps_seen
                tracker.step_done(step + 1 - steps_seen)
                steps_seen = step + 1
                return pruner is not None and pruner(step, episode_return)
            episode_callback = tracked_callback
        try:
            finished: bool = train_dqn(args, console, episode_callback)
        except BaseException:
            _remove_empty_file(Path(args.save))  # the file reserved for the checkpoint
            if tracker is not None:
                tracker.finish_run(steps_seen, args.total_steps, completed=False)
                _skip_unstarted_runs(tracker, options, args.total_steps, run_index)
            raise
        if tracker is not None:
            tracker.finish_run(steps_seen, args.total_steps, completed=finished)
        if not finished:
            _remove_empty_file(Path(args.save))
            trial.set_user_attr("pruned_at", {"seed": seed, "step": pruner.pruned_at})
            if tracker is not None:
                _skip_unstarted_runs(tracker, options, args.total_steps, run_index)
            raise optuna.TrialPruned(f"clean training return fell behind at step {pruner.pruned_at} (seed {seed})")
        clean_returns.append(evaluate_checkpoint(options, args))
        trial.set_user_attr("clean_returns", clean_returns)
    write_trial_config(options, hyperparameters, trial.number)
    return float(np.mean(clean_returns))


def _skip_unstarted_runs(tracker: ProgressTracker, options: Namespace, steps_per_run: int, run_index: int) -> None:
    tracker.skip_steps((len(options.seeds) - run_index - 1) * steps_per_run)


def trial_config_path(options: Namespace, trial_number: int) -> Path:
    return study_folder(options) / f"trial_{trial_number:04d}_config.json"


def write_trial_config(options: Namespace, hyperparameters: dict[str, Any], trial_number: int) -> None:
    """The trial's training settings, as a config for train.py, or for --shared-from."""
    settings: dict[str, Any] = {**vars(options.base_training_args), **hyperparameters}
    config: dict[str, Any] = {name: value for name, value in settings.items() if name not in PER_RUN_SETTINGS}
    trial_config_path(options, trial_number).write_text(json.dumps(config, indent=2, default=str))


def _remove_empty_file(path: Path) -> None:
    if path.is_file() and path.stat().st_size == 0:
        path.unlink()


def training_args_for(
    options: Namespace, hyperparameters: dict[str, Any], trial_number: int, seed: int
) -> Namespace:
    """train.py's arguments for one seed of one trial, with its own run folder and checkpoint."""
    args: Namespace = copy.deepcopy(options.base_training_args)
    for name, value in hyperparameters.items():
        setattr(args, name, value)
    args.seed = seed
    args.render = False
    args.logdir = str(study_folder(options))
    args.run_name = train_script.reserve_run_folder(
        Path(args.logdir), f"trial_{trial_number:04d}_seed{seed}"
    )
    args.save = None
    train_script.resolve_save_path(args)
    return args


def evaluate_checkpoint(options: Namespace, args: Namespace) -> float:
    """Mean return of the trained checkpoint; the results go in its run folder."""
    report: dict = evaluate_attacked(
        Namespace(
            eval=args.save,
            eval_episodes=options.eval_episodes,
            attack=CLEAN_EVALUATION_ATTACK,
            attack_eps=[0.0],
            attacked_agents=0,
            seed=options.eval_seed,
            render=False,
            render_agents=None,
            out=None,
            logdir=str(Path(args.logdir) / args.run_name),
            run_name="clean",
        )
    )
    return report["results"][0]["return_mean"]


def print_best_trials(study: optuna.Study, options: Namespace) -> None:
    counts: dict[str, int] = {state.name.lower(): 0 for state in (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)}
    for trial in study.get_trials(deepcopy=False):
        if trial.state.name.lower() in counts:
            counts[trial.state.name.lower()] += 1
    console.print(", ".join(f"{count} {state}" for state, count in counts.items()) + " trials")
    if counts["complete"] == 0:
        console.print("No finished trials yet.")
        return
    trial = study.best_trial
    table = Table(title=f"Best trial of {study.study_name}")
    table.add_column("trial", justify="right")
    table.add_column("clean_return", justify="right")
    table.add_column("hyperparameters")
    params: str = ", ".join(f"{name}={_short(value)}" for name, value in trial.params.items())
    table.add_row(str(trial.number), f"{trial.value:.2f}", params)
    console.print(table)
    console.print(f"trial {trial.number} config: {trial_config_path(options, trial.number)}")


def _short(value: Any) -> str:
    return f"{value:.3g}" if isinstance(value, float) else str(value)


def main(argv: Sequence[str] | None = None) -> None:
    options: Namespace = parse_options(argv)
    total_steps: int = options.base_training_args.total_steps * len(options.seeds) * options.n_trials
    tracker: ProgressTracker = ProgressTracker(total_steps)
    study: optuna.Study = create_study(options)
    console.print(f"Study {options.study_name!r}, trial runs in {study_folder(options)}")
    with console.status(tracker.status_message()) as status:
        tracker.show_in(status)
        study.optimize(
            lambda trial: objective(trial, options, tracker),
            n_trials=options.n_trials,
            timeout=options.timeout,
            catch=(Exception,),
        )
    print_best_trials(study, options)


if __name__ == "__main__":
    main()
