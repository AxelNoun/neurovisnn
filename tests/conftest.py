"""Shared fixtures."""

from __future__ import annotations

import pytest

from neurovisnn.core.model import Network, Population, Projection


@pytest.fixture
def small_network() -> Network:
    """Input -> E <-> I -> recorder, with one projection of each kind."""
    return Network.build(
        [
            Population("in", 4, "stimulator"),
            Population("e", 8, "excitatory"),
            Population("i", 2, "inhibitory"),
            Population("out", 1, "recorder"),
        ],
        [
            Projection("in", "e", sign="excitatory", weight=0.5),
            Projection("e", "i", sign="excitatory", rule="probabilistic", weight=0.4),
            Projection("i", "e", sign="inhibitory", weight=0.8),
            Projection("e", "e", sign="excitatory", weight=0.1),
            Projection("e", "out"),
        ],
        name="small",
    )
