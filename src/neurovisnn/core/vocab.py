"""Closed vocabularies shared by the whole package."""

from __future__ import annotations

from typing import Literal

PopulationKind = Literal["generic", "excitatory", "inhibitory", "stimulator", "recorder"]
Sign = Literal["generic", "excitatory", "inhibitory"]
Nature = Literal["additive", "modulatory", "plastic"]
Rule = Literal["deterministic", "probabilistic"]
Status = Literal["illustration", "evidence"]
Normalisation = Literal["global", "local"]

__all__ = ["Nature", "Normalisation", "PopulationKind", "Rule", "Sign", "Status"]
