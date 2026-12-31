"""Several trained policies driving as one, and a steering-first way to pick the action (2026-12-22).

Rounds of the same recipe score 58-69% held-out with different mistakes; averaging their
action probabilities cancels part of the individual errors without any training.

``decode="steer"``: right is spread over three actions (3 full lock, 6 half lock, 8 creep), left
too, straight over four. Plain argmax compares single actions, so "straight" can win while most of
the probability says "right". Here the direction with the largest total is chosen first, then the
likeliest action within it.
"""
from __future__ import annotations

import numpy as np
import torch

from .schema import ACTIONS

DIRECTION = np.array([int(np.sign(steer)) for _, steer in ACTIONS])
DECODES = ("argmax", "steer")


def pick(probs: np.ndarray, decode: str = "argmax") -> int:
    if decode == "steer":
        total = {d: probs[DIRECTION == d].sum() for d in (0, 1, -1)}
        best = max(total, key=total.get)
        return int(np.argmax(np.where(DIRECTION == best, probs, -1.0)))
    return int(np.argmax(probs))


def brake_steer(probs: np.ndarray, brake: int = 5, min_share: float = 0.5) -> int:
    """Direction (+1 right, -1 left, 0) the policy wants while it brakes. The brake action has the
    wheels straight, so a car braking off-centre ran on to the kerb: in game drives (2026-12-22) the
    policy braked on 22-26% of the steps more than 0.7 m off the lane centre, the teacher on 2-6%."""
    rest = np.array(probs, dtype=float)
    rest[brake] = 0.0
    if rest.sum() <= 1e-6:
        return 0
    rest /= rest.sum()
    for d in (1, -1):
        if rest[DIRECTION == d].sum() > min_share:
            return d
    return 0


class PolicyEnsemble:
    """Same ``predict`` interface as a RecurrentPPO model, for one environment."""

    def __init__(self, models, decode: str = "argmax"):
        if decode not in DECODES:
            raise ValueError(f"decode must be one of {DECODES}")
        if not models:
            raise ValueError("no models")
        self.models, self.decode = list(models), decode

    @classmethod
    def load(cls, spec: str, decode: str = "argmax") -> "PolicyEnsemble":
        from sb3_contrib import RecurrentPPO
        return cls([RecurrentPPO.load(p.strip(), device="cpu") for p in spec.split(",") if p.strip()], decode)

    def probs(self, obs, state, episode_start):
        """(mean action probabilities [n_actions], new state) for one observation [1, features]."""
        states = state if state is not None else [None] * len(self.models)
        out, new = [], []
        starts = torch.as_tensor(np.asarray(episode_start), dtype=torch.float32)
        for model, st in zip(self.models, states):
            policy = model.policy
            policy.set_training_mode(False)
            if st is None:
                zero = torch.zeros(policy.lstm_hidden_state_shape[0], 1, policy.lstm_hidden_state_shape[2])
                st = (zero, zero.clone())
            with torch.no_grad():
                x, _ = policy.obs_to_tensor(np.asarray(obs, dtype=np.float32))
                dist, st = policy.get_distribution(x, st, starts)
            out.append(dist.distribution.probs[0].numpy())
            new.append(st)
        return np.mean(out, axis=0), new

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        p, state = self.probs(obs, state, np.zeros(1) if episode_start is None else episode_start)
        self.last_probs = p
        action = pick(p, self.decode) if deterministic else int(np.random.choice(len(p), p=p / p.sum()))
        return np.array([action]), state
