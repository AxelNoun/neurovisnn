"""Closed vocabularies shared by the whole package."""

from __future__ import annotations

from typing import Literal

PopulationKind = Literal["generic", "excitatory", "inhibitory", "stimulator", "recorder"]
Sign = Literal["generic", "excitatory", "inhibitory"]
Nature = Literal["additive", "modulatory", "plastic"]
Rule = Literal["deterministic", "probabilistic"]
Status = Literal["illustration", "evidence"]
Normalisation = Literal["global", "local"]

#: Connectivity concepts of Senk et al. (2022), Fig 8, and the rule each one is.
#: The symbol is what the annotation of a projection starts with.
CONCEPT_RULES: dict[str, Rule] = {
    "δ": "deterministic",  # one-to-one
    "Ω": "deterministic",  # all-to-all
    "X": "deterministic",  # explicit connections
    "p": "probabilistic",  # pairwise Bernoulli
    "N_syn": "probabilistic",  # random, fixed total number
    "K_in": "probabilistic",  # random, fixed in-degree
    "K_out": "probabilistic",  # random, fixed out-degree
}

__all__ = ["CONCEPT_RULES", "Nature", "Normalisation", "PopulationKind", "Rule", "Sign", "Status"]
