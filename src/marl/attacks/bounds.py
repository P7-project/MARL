"""The observation range the attacks clamp perturbed observations to."""

# highway-env normalises its observations to [-1, 1]. Envs with another range (MPE2
# Simple Spread is unbounded) pass their own bounds.
DEFAULT_OBSERVATION_BOUNDS: tuple[float, float] = (-1.0, 1.0)
