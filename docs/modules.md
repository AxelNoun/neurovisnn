# Writing a module

A module answers one question about a network. It lives in its own Python package and is discovered when that package is installed.

## 1. Declare it

```python
# my_package/__init__.py
from neurovisnn.core.registry import ModuleSpec, Quantity

MODULE = ModuleSpec(
    name="energy",
    question="What does the network cost on a given chip?",
    requires=("network", "recording"),
    quantities=(
        Quantity(
            name="synaptic_events",
            unit="events/s",
            description="Spikes delivered per second, summed over projections.",
            reference="Definition; oracle in tests/test_energy.py.",
            validated=False,
        ),
    ),
    narratives=("R1", "R2"),
    status="experimental",
    summary="Event counts and an energy estimate per condition.",
)
```

```toml
# pyproject.toml of my_package
[project.entry-points."neurovisnn.modules"]
energy = "my_package:MODULE"
```

After `pip install`, `neurovisnn modules` lists it. The name of the entry point and the name in the spec must match.

## 2. Compute

Derived quantities are pure functions of arrays: no global state, no file access, no randomness without a seed. See `neurovisnn/modules/circuit/derive.py` for the pattern.

Each quantity needs:

- a **unit**, stated in the spec and in the docstring;
- a **reference**: the paper or definition it follows;
- an **oracle test**: a case built so that the answer is known without running the function (a population that fires at every step, a silent one, a hand count).

Only then set `validated=True`. Until then every listing shows "NOT validated", and that is the correct state for new work.

## 3. Audit

A module that puts a number on screen provides a second way to obtain it from the raw data, written without sharing code with the first (`neurovisnn/core/audit.py` shows the one for firing rates). The pipeline runs it before rendering.

## 4. Status

| Status | Meaning |
|---|---|
| `planned` | declared; computes nothing yet |
| `experimental` | computes; at least one quantity is not validated |
| `validated` | every quantity is validated (the spec refuses this status otherwise) |

## What the core gives you

- the data model and its validation (`core/model.py`);
- the timeline and the state of each frame (`core/timeline.py`);
- the drawing in the standard notation (`core/draw.py`);
- the video, still and numbers outputs (`core/pipeline.py`);
- the scene file and the illustration/evidence rule (`core/scene.py`).

Views beyond the animated diagram (a raster, a matrix, a curve) are not part of the module contract yet; they will be added with the first module that needs one.
