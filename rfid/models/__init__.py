"""Learned world-model families for the reaction-fidelity study. See rfid/models/base.py for the time-indexing
convention, the entity layout and the shared backbone, and DESIGN.md for the interface.

    model = build(family, obs_dim, act_dim, ctx, size, layout=None, **kw)   # layout: rfid.core.layout_from_env(env)
    model.fit_stats(train_deltas)    # (N, D) one-step deltas of normalised train obs; required for "ar"
"""
from __future__ import annotations

from .base import SIZES, WorldModel

FAMILIES = ("det", "ar", "diff", "rssm", "jepa", "jepa_idm", "ebm")


def build(family: str, obs_dim: int, act_dim: int, ctx: int, size: str = "m", layout: dict | None = None,
          **kw) -> WorldModel:
    if family == "det":
        from .det import DetModel as cls
    elif family == "ar":
        from .ar import ARModel as cls
    elif family == "diff":
        from .diff import DiffModel as cls
    elif family == "rssm":
        from .rssm import RSSMModel as cls
    elif family == "jepa":
        from .jepa import JEPAModel as cls
    elif family == "jepa_idm":
        from .jepa import JEPAIDMModel as cls
    elif family == "ebm":
        from .ebm import EBMModel as cls
    else:
        raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")
    return cls(obs_dim, act_dim, ctx, size, layout=layout, **kw)


__all__ = ["build", "FAMILIES", "SIZES", "WorldModel"]
