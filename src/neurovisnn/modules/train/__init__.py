"""Module ``train``: is the network training properly?

Nothing is computed here yet. The three indicators below exist in the earlier
``neurovis3d`` project and are to be ported together with their oracle tests;
their exact definitions and units are taken from there when they are ported,
not restated from memory here. Until a test checks an indicator against a case
whose answer is known by construction, its ``validated`` flag stays false and
every rendering says so.
"""

from neurovisnn.core.registry import ModuleSpec, Quantity

__all__ = ["MODULE"]

_TO_PORT = "To be ported from neurovis3d, with its definition and its oracle."

MODULE = ModuleSpec(
    name="train",
    question="Is the network training properly?",
    requires=("network", "training_log"),
    quantities=(
        Quantity(
            name="dead_neuron_ratio",
            unit="to be set when ported",
            description="Indicator of units that stay silent.",
            reference=_TO_PORT,
        ),
        Quantity(
            name="layer_sparsity",
            unit="to be set when ported",
            description="Indicator of how sparse the activity of a layer is.",
            reference=_TO_PORT,
        ),
        Quantity(
            name="temporal_gradient_signature",
            unit="to be set when ported",
            description="Indicator of how the gradient behaves across time steps.",
            reference=_TO_PORT,
        ),
    ),
    narratives=("R5",),
    status="planned",
    summary="Health indicators of a training run, epoch by epoch, on the same diagram.",
)
