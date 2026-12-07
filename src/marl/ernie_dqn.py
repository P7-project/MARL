
"""
ERNIE-based MARL DQN: a Vanilla DQN trainer with Stackelberg
adversarial regularisation.

The underlying learner uses the same shared Q-network architecture as Vanilla DQN:
one Q-network Q for decentralised action selection, plus a soft-updated target Q'.

Per update(batch, step):
+ y = r + gamma * (1 - terminated) * max_a' Q'(s', a')
  (Double DQN optionally selects the next action using Q).
+ TD loss: MSE between Q(s, a) and y.
+ Adversarial regularisation: generate perturbed observations by gradient ascent
  to maximise the Frobenius distance between Q-values for clean and perturbed
  observations.
+ Combined loss: L = L_TD + lambda * L_adv.
+ One Adam step on Q, followed by a soft target update.

The adversarial regularisation follows the Stackelberg formulation:
- Initial perturbation is Gaussian noise with standard deviation 1e-3.
- Perturbations are optimised using differentiable gradient ascent.
- The perturbation updates are unrolled, allowing gradients to flow
  through the perturbation optimisation.
- The gradient is scaled by the absolute clean observation after
  the inner optimisation.
- No explicit epsilon projection is applied.

Only observation features are perturbed; one-hot agent IDs remain unchanged.

This adapts ERNIE's Stackelberg adversarial regularisation to our
shared decentralised DQN architecture. It does not reproduce the
original QCOMBO learner or its separate global and local networks.
"""



from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn

from auto_LiRPA import BoundedModule

from marl.woca_r_rl.dqn import Batch, _build_robust_q


from .vanilla_dqn import VanillaDQNTrainer, VanillaDQNConfig



@dataclass(frozen=True)
class ErnieDQNConfig:
    num_actions: int
    discount_factor: float
    target_update_coefficient: float
    learning_rate: float
    obs_dim: int
    n_agents: int

    use_double_dqn: bool = False

    ernie_lambda: float = 1.0
    perturb_num_steps: int = 5
    perturb_alpha: float = 0.01

    # Inner-loop loss scaling used in the original QCOMBO implementation.
    perturb_loss_scale: float = 1e-5
 


class ErnieMetrics(NamedTuple):
    td_loss: float
    adv_loss: float



class ErnieDQNTrainer(VanillaDQNTrainer):
    def __init__(
        self,
        q_network: BoundedModule,
        target_network: BoundedModule,
        config: ErnieDQNConfig,
    ) -> None:
        super().__init__(
            q_network,
            target_network,
            VanillaDQNConfig(
                num_actions=config.num_actions,
                discount_factor=config.discount_factor,
                target_update_coefficient=config.target_update_coefficient,
                learning_rate=config.learning_rate,
                use_double_dqn=config.use_double_dqn,
            ),
        )

        self._ernie_config = config



    def update(self, batch: Batch, step: int) -> ErnieMetrics:
        """Update the Q-network using the standard DQN TD loss combined with ERNIE adversarial regularisation."""

        # Standard DQN loss
        targets = self._targets(batch)
        predictions = self._gather(
            self._q(batch.states),
            batch.actions,
        )
        td_loss = nn.functional.mse_loss(predictions, targets)

        # ERNIE adversarial regularization
        adv_loss = self._stackelberg_adversarial_regularization(batch.states)

        # Combined training objective
        loss = td_loss + self._ernie_config.ernie_lambda * adv_loss

        #  Update the online Q-network.
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()

        #  Soft-update the target Q-network.
        self._soft_update_target()

        return ErnieMetrics(
            td_loss=float(td_loss.detach()),
            adv_loss=float(adv_loss.detach()),
        )

    def _stackelberg_adversarial_regularization(
        self,
        states: Tensor,
    ) -> Tensor:
        """
        Calculate adversarial regularisation using differentiable
        unrolled perturbation optimisation.

        The perturbation is optimised using gradient ascent. The final
        regularisation loss is differentiated through the perturbation
        updates, accounting for the dependence of the perturbation
        on the Q-network parameters.
        """

        obs_dim = self._ernie_config.obs_dim

        # Separate observation features from one-hot agent IDs.
        observations = states[:, :obs_dim]
        agent_ids = states[:, obs_dim:]

        clean_states = torch.cat(
            [observations, agent_ids],
            dim=1,
        )

        # 1. Initialise the perturbation.
        perturbation = torch.normal(
            mean=torch.zeros_like(observations),
            std=torch.ones_like(observations) * 1e-3,
        ).detach().requires_grad_(True)

        # Clean Q-values.
        clean_q_values = self._q(clean_states)

        # 2. Differentiable inner optimisation.
        for _ in range(self._ernie_config.perturb_num_steps):

            # Original QCOMBO inner loop uses the unscaled perturbation.
            perturbed_observations = observations + perturbation

            perturbed_states = torch.cat(
                [perturbed_observations, agent_ids],
                dim=1,
            )

            perturbed_q_values = self._q(perturbed_states)

            # Maximise the Frobenius distance between clean
            # and perturbed Q-values.
            distance = torch.norm(
                clean_q_values - perturbed_q_values,
                p="fro",
            )

            # Scale the inner-loop objective as in QCOMBO.
            inner_loss = (
                -distance
                * self._ernie_config.perturb_loss_scale
            )

            # Differentiate the inner objective with respect
            # to the perturbation, retaining higher-order gradients.
            perturbation_grad = torch.autograd.grad(
                outputs=inner_loss,
                inputs=perturbation,
                create_graph=True,
            )[0]

            # SGD minimisation of -distance is equivalent
            # to gradient ascent on the distance.
            perturbation = (
                perturbation
                - self._ernie_config.perturb_alpha
                * perturbation_grad
            )

        # 3. Apply the observation scaling used by QCOMBO
        # after the inner perturbation optimisation.
        final_perturbed_observations = (
            observations
            + perturbation * torch.abs(observations.detach())
        )

        final_perturbed_states = torch.cat(
            [final_perturbed_observations, agent_ids],
            dim=1,
        )

        # 4. Final adversarial regularisation loss.
        # The gradient flows through the unrolled perturbation updates.
        final_perturbed_q_values = self._q(final_perturbed_states)

        adv_reg_loss = torch.norm(
            clean_q_values - final_perturbed_q_values,
            p="fro",
        )

        return adv_reg_loss




def build_ernie_trainer(
    obs_dim: int,
    n_agents: int,
    n_actions: int,
    args: Namespace,
    device: torch.device,
) -> ErnieDQNTrainer:
    """Build an ERNIE-DQN trainer with a shared Q-network and adversarial regularisation."""
    input_dim = obs_dim + n_agents

    config = ErnieDQNConfig(
        num_actions=n_actions,
        discount_factor=args.gamma,
        target_update_coefficient=args.tau,
        learning_rate=args.lr,
        obs_dim=obs_dim,
        n_agents=n_agents,
        use_double_dqn=args.double_dqn,
        ernie_lambda=args.ernie_lambda,
        perturb_num_steps=args.perturb_num_steps,
        perturb_alpha=args.perturb_alpha,
    )

    q_network = _build_robust_q(input_dim, n_actions, args.hidden, device)
    target_network = _build_robust_q(input_dim, n_actions, args.hidden, device)

    return ErnieDQNTrainer(q_network, target_network, config)


def train_ernie_dqn(
    args: Namespace,
    console,
    episode_callback=None,
) -> bool:
    """Train ERNIE-DQN using the shared DQN training pipeline."""
    from marl.woca_r_rl.dqn import train_dqn

    return train_dqn(
        args,
        console,
        episode_callback=episode_callback,
    )