"""Module ``train``: is the network training properly?

Three indicators, ported from the earlier ``neurovis3d`` project with their
definitions (see :mod:`neurovisnn.modules.train.indicators`). Each one has an
oracle in ``tests/test_train_indicators.py``: a case whose answer is known by
construction. The functions take arrays and return arrays or plain values.

A training run is read epoch by epoch as a
:class:`~neurovisnn.modules.train.log.TrainingLog` and rendered by
:func:`~neurovisnn.modules.train.narrative.render_training` (narrative R5).
That rendering shows the dead neuron ratio only: layer sparsity and the
temporal gradient signature are not drawn yet, which is why the module is
experimental.
"""

from neurovisnn.core.registry import ModuleSpec, Quantity
from neurovisnn.modules.train.indicators import (
    GradientSignature,
    dead_mask,
    dead_neuron_ratio,
    layer_sparsity,
    saturation_alert,
    sparsity_rolling_mean,
    spike_fraction,
    temporal_gradient_signature,
)

__all__ = [
    "MODULE",
    "GradientSignature",
    "dead_mask",
    "dead_neuron_ratio",
    "layer_sparsity",
    "saturation_alert",
    "sparsity_rolling_mean",
    "spike_fraction",
    "temporal_gradient_signature",
]

_SOURCE = "neurovis3d charter (docs/notes/00_CHARTE.md at commit 8a1048f), section "
_ORACLE = "; oracle in tests/test_train_indicators.py."

MODULE = ModuleSpec(
    name="train",
    question="Is the network training properly?",
    requires=("network", "training_log"),
    quantities=(
        Quantity(
            name="dead_neuron_ratio",
            unit="fraction of units (0 to 1)",
            description=(
                "Share of the units of a layer that spike in less than 1 % of the time steps "
                "of an evaluation set (threshold tau_dead, strict)."
            ),
            reference=_SOURCE + "7.1" + _ORACLE,
            validated=True,
        ),
        Quantity(
            name="layer_sparsity",
            unit="fraction of silent units (0 to 1)",
            description=(
                "One minus the share of the units of a layer that spike at a time step, "
                "trial by trial; 1 means a silent layer."
            ),
            reference=_SOURCE + "7.2" + _ORACLE,
            validated=True,
        ),
        Quantity(
            name="temporal_gradient_signature",
            unit="log per time step",
            description=(
                "Slope of the regression of the log of the gradient norm at the membrane "
                "potential on the time step, over the last half of the backward pass; "
                "positive when the gradient explodes, negative when it vanishes."
            ),
            reference=_SOURCE + "7.3" + _ORACLE,
            validated=True,
        ),
    ),
    narratives=("R5",),
    status="experimental",
    summary="Health indicators of a training run, epoch by epoch, on the same diagram.",
)
