"""Progress and remaining-time estimates for training runs."""

from time import time

from rich.status import Status


class ProgressTracker:
    """Reports how many training steps are left."""

    def __init__(self, total_steps: int, prefix: str = "Running optuna") -> None:
        self._total_steps: int = total_steps
        self._steps_done: int = 0
        self._start_time: float = time()
        self._prefix: str = prefix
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
        message: str = f"[bold green]{self._prefix}: {self._steps_done}/{self._total_steps} steps done"
        if remaining is not None:
            message += f", ~{format_duration(remaining)} remaining"
        return message

    def _seconds_per_step(self) -> float:
        elapsed: float = time() - self._start_time
        return elapsed / self._steps_done

    def _refresh(self) -> None:
        if self._status is not None:
            self._status.update(self.status_message())


def format_duration(seconds: float) -> str:
    total_seconds: int = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {remaining_seconds:02d}s"
    return f"{remaining_seconds}s"
