"""The training algorithms' names, as used by --update-function and in checkpoints."""

from enum import StrEnum


class Algorithm(StrEnum):
    MAPPO = "mappo"
    WOCAR_PPO = "wocar_ppo"
    WOCAR_DQN = "wocar_dqn"
    DQN = "dqn"  


DQN_ALGORITHMS: tuple[Algorithm, ...] = (Algorithm.WOCAR_DQN, Algorithm.DQN)