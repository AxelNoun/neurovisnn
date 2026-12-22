"""Draw the simulated activity of the cortical microcircuit with the ``anatomy`` layout.

Consumes: the two full-scale NWB files of the simulation, spontaneous and
thalamic (not committed), and ``connectivity.toml``.
Produces, in ``references/pd14/figures/activity/`` (not committed): ``R1/``, the
brief thalamic stimulation over time, ``R2/``, the same clock beside the
spontaneous run, and ``R4/``, the stimulation again, one route at a time. Each holds
the video, its stills, the diagram and ``numbers.json``.
Working hypotheses:

* the weight of a projection is the mean absolute weight over all the pairs of
  neurons, connected or not: synapses x |weight| / (sources x targets). The beads
  show the mean synaptic current that one target neuron receives, in pA;
* one delay, the mean of the distribution, stands for all the synapses of a
  projection, and the spikes are put on steps of 1 ms;
* a spontaneous trial is a window of the run at the same place as the pulse in a
  thalamic trial: nothing happens there, so its time 0 is arbitrary;
* the spontaneous run has no thalamic neuron. Its thalamus is drawn at 0 Hz and
  its thalamic projections as cut;
* the routes of R4 are ours (``ROUTES``). They were written after the responses of
  R1 had been seen: an illustration, which cannot be marked as evidence.

Not part of the installed package. Needs ``pip install -e ".[video,formats]"``. Run
from the root of the repository:

    python references/pd14/draw_activity.py SPONTANEOUS.nwb THALAMIC.nwb

``--only R4`` renders one narrative.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
from draw_structure import HERE, THALAMUS, microcircuit

from neurovisnn.core.model import Design, Epoch, Network, Recording, Synapse
from neurovisnn.core.pipeline import render_all
from neurovisnn.core.scene import Scene
from neurovisnn.io.nwb_adapter import recording_from_nwb

BEFORE_MS, AFTER_MS = 20.0, 60.0
DT_MS = 1.0  # shorter than the refractory period (2 ms): no cortical spike is merged
BIN_MS = 2.0
SLOWDOWN = 100.0
#: "connection probabilities >0.04 are shown": legend of Fig. 1 of Potjans and Diesmann (2014).
#: The projections between two layers above it are drawn as named entries, the others counted.
#: The threshold is the one of the article: it was not chosen here, and reads no activity.
SHOWN_ABOVE = 0.04
STILL_AFTER_PULSE_MS = 7.0  # middle of the bin in which L5e and L2/3e fire most
SPONTANEOUS, THALAMIC = "spontaneous", "thalamic pulse"
#: Routes of narrative R4, chains of projections of Table 5: from the thalamus down the
#: excitatory populations, from the thalamus through layer 6, and the loop of layer 4.
ROUTES = [
    [THALAMUS, "L4e", "L2/3e", "L5e", "L6e"],
    [THALAMUS, "L6e", "L4e"],
    ["L4e", "L4i", "L4e"],
]


def shown_between_layers(path: Path) -> list[list[str]]:
    """Projections between two cortical layers whose probability is above ``SHOWN_ABOVE``."""
    table = tomllib.loads(path.read_text(encoding="utf-8"))
    names = table["populations"]
    return [
        [source, target]
        for target, row in table["probability"].items()
        for source, probability in zip(names, row, strict=True)
        if probability > SHOWN_ABOVE
        and THALAMUS not in (source, target)
        # The layer is the name without its last letter (e or i).
        and source[:-1] != target[:-1]
    ]


def from_thalamus(network: Network) -> list[list[str]]:
    """Every projection of the thalamus: as curves they would run across the layers."""
    return [list(proj.key) for proj in network.projections if proj.source == THALAMUS]


def simulation_info(path: Path) -> dict:
    """The parameters that ``to_nwb.py`` wrote in the notes of the file."""
    with h5py.File(path, "r") as handle:
        return json.loads(handle["general/notes"].asstr()[()])


def weighted(network: Network, info: dict) -> Network:
    """The network with its mean absolute weights over all pairs of neurons and its synapses."""
    syn, sizes = info["parameters"]["synapse"], info["sizes"]
    projections = []
    for proj in network.projections:
        weight = syn["weight_pa"]
        if proj.sign == "inhibitory":
            weight *= abs(syn["g"])
        elif proj.key == ("L4e", "L2/3e"):
            weight *= syn["l4e_to_l23e_factor"]
        synapses = info["n_synapses"][">".join(proj.key)]
        pairs = sizes[proj.source] * sizes[proj.target]
        delay = syn["delay_i_ms" if proj.sign == "inhibitory" else "delay_e_ms"]
        synapse = Synapse(
            tau_ms=info["parameters"]["neuron"]["tau_syn_ms"], unit="pA", delay_ms=delay
        )
        projections.append(replace(proj, weight=synapses * weight / pairs, synapse=synapse))
    return Network.build(network.populations.values(), projections, network.name)


def check(info: dict, condition: str, network: Network) -> None:
    sizes = {pid: p.size for pid, p in network.populations.items() if pid in info["sizes"]}
    if info["condition"] != condition or info["scale"] != 1.0 or info["sizes"] != sizes:
        raise SystemExit(
            f"expected the full-scale '{condition}' run, got '{info['condition']}' at scale "
            f"{info['scale']:g}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("spontaneous", type=Path)
    parser.add_argument("thalamic", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "figures" / "activity")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--only", nargs="+", choices=("R1", "R2", "R4"), help="narratives")
    args = parser.parse_args()
    structure = microcircuit(HERE / "connectivity.toml")
    info, info_rest = simulation_info(args.thalamic), simulation_info(args.spontaneous)
    check(info, "thalamic", structure)
    check(info_rest, "spontaneous", structure)
    network = weighted(structure, info)

    pulse = info["parameters"]["thalamic"]
    onset, length = pulse["onset_ms"], pulse["duration_ms"]
    cut = {"population": "population", "dt_ms": DT_MS}
    driven = recording_from_nwb(
        args.thalamic, align="onset_time", window_ms=(-BEFORE_MS, AFTER_MS), **cut
    )
    rest = recording_from_nwb(
        args.spontaneous, window_ms=(onset - BEFORE_MS, onset + AFTER_MS), **cut
    )
    silent = np.zeros((rest.n_trials, rest.n_steps, info["sizes"][THALAMUS]), dtype=np.uint8)
    rest_spikes = {**rest.spikes, THALAMUS: silent}
    both = Recording(
        DT_MS,
        {pid: np.concatenate([rest_spikes[pid], s]) for pid, s in driven.spikes.items()},
        spike_phase=driven.spike_phase,
    )

    scene = Scene(
        title="Cortical microcircuit: a brief thalamic stimulation",
        layout="anatomy",
        projections_drawn="named",
        named=shown_between_layers(HERE / "connectivity.toml") + from_thalamus(network),
        bin_ms=BIN_MS,
        slowdown=SLOWDOWN,
    )
    epochs = [Epoch("thalamic pulse", BEFORE_MS, BEFORE_MS + length)]
    source = f"Simulation of Potjans and Diesmann (2014), full scale, seed {info['seed']}"
    still = BEFORE_MS + STILL_AFTER_PULSE_MS
    runs = {
        "R1": (driven, Design(epochs=epochs), scene, source),
        "R2": (
            both,
            Design(
                epochs=epochs,
                conditions=[SPONTANEOUS] * rest.n_trials + [THALAMIC] * driven.n_trials,
                reference=SPONTANEOUS,
                weight_factors={
                    SPONTANEOUS: {p.key: 0.0 for p in network.projections if p.source == THALAMUS}
                },
            ),
            replace(
                scene,
                narrative="R2",
                conditions=[SPONTANEOUS, THALAMIC],
                # The panels of R2 are too narrow for named entries.
                projections_drawn="within_loops",
                named=[],
            ),
            f"{source}; no thalamus in the spontaneous run",
        ),
        "R4": (
            driven,
            Design(epochs=epochs),
            replace(scene, narrative="R4", routes=ROUTES, projections_drawn="all", named=[]),
            source,
        ),
    }
    for name, (recording, design, view, footer) in runs.items():
        if args.only and name not in args.only:
            continue
        result = render_all(
            network,
            recording,
            design,
            view,
            args.output / name,
            footer=footer,
            video=not args.no_video,
            still_at_ms=still,
        )
        if result.audit_problems:
            print("\n".join(result.audit_problems), file=sys.stderr)
            return 1
        print(f"{name}: {recording.n_trials} trials, {result.n_frames} frames", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
