"""Module ``circuit``: how does the network compute, and what does each condition change?"""

from neurovisnn.core.registry import ModuleSpec, Quantity
from neurovisnn.modules.circuit.derive import drive_proxy, population_rate

__all__ = ["MODULE", "drive_proxy", "population_rate"]

MODULE = ModuleSpec(
    name="circuit",
    question="How does the network compute, and what does each condition change?",
    requires=("network", "recording"),
    quantities=(
        Quantity(
            name="population_rate",
            unit="Hz",
            description="Spikes per unit and per second, averaged over trials, in fixed bins.",
            reference="Definition; checked against exact spike counts in tests/test_derive.py.",
            validated=True,
        ),
        Quantity(
            name="drive_proxy",
            unit="weight x spikes/s",
            description=(
                "Presynaptic rate x presynaptic size x mean absolute weight. A first-order "
                "proxy of the input a projection delivers, not a synaptic current."
            ),
            reference="No reference yet: to be replaced by a recomputed synaptic input.",
            validated=False,
        ),
    ),
    narratives=("R1", "R2", "R3", "R4"),
    status="experimental",
    summary="Rates and drives of a trained or simulated network, by trial and by condition.",
)
