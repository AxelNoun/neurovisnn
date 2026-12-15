"""Export the trained network to NIR and its spikes on test recordings to NIRData.

Consumes: ``references/shd/data/srnn_seed_<seed>.pt`` (written by
``train_srnn.py``), ``references/shd/data/shd_test.h5`` and the hyperparameter
file stored in the weights file.
Produces, in ``references/shd/data/`` (not committed, except the network files
of seeds 0 and 8, D040): ``srnn_seed_<seed>.nir``
(the network) and ``srnn_seed_<seed>_test.nir`` (NIRData: spikes of the input
and hidden populations and membrane potential of the readout units), plus
``references/shd/results/export_seed_<seed>.json`` (what was exported and the
result of the check below; committed).
Working hypothesis: the recordings are chosen by a rule that does not look at
the result, the first recording of each of the 20 classes in the order of the
test file.

How the model is written in NIR. The article integrates the synaptic current
as ``dI/dt = -I / tau_syn + sum_j W_ij S_j(t)``, so a spike adds its weight to
the current. NIR writes ``tau_syn dI/dt = -I + w_in S`` and does not say what
a spike is in discrete time. The graphs published with the NIR article
(``tests/fixtures/nir_paper/``, exported by snnTorch) take a spike as the value
1 during one time step and store ``w_in = tau_syn / dt``; Norse reads the
equation the same way. This file follows them: ``w_in = tau_syn / dt``, so
that one spike adds its weight to the current, and ``r = 1``. Times are in
seconds. ``dt`` and the update equations of ``train_srnn.py`` are recorded in
the metadata of the graph, because the parameters depend on them.

Check. The exported file is read back and simulated by a second
implementation, written here in NumPy from the NIR parameters and ``dt`` only;
its hidden spikes are compared with those of the PyTorch model. Norse 1.1.0
loads the file but cannot stand in for this check: it has no leaky integrator
with a synaptic current (``CubaLI``) and integrates with Euler steps, where
``train_srnn.py`` uses exact exponential decay (tried on 5 December 2026).

Not part of the installed package. Run from the root of the repository:

    python references/shd/export_nir.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import nir
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_srnn as srnn

MAX_MISMATCH = 1e-3  # share of (recording, step, unit) cells; see check_against_numpy


def first_of_each_class(labels: np.ndarray) -> np.ndarray:
    """Index of the first recording of each class, classes in increasing order."""
    return np.asarray([int(np.flatnonzero(labels == c)[0]) for c in np.unique(labels)])


def build_graph(weights: dict[str, np.ndarray], hp: dict, seed: int) -> nir.NIRGraph:
    net, sim = hp["network"], hp["simulation"]
    n_in, n_hid, n_out = net["n_inputs"], net["n_hidden"], net["n_classes"]
    tau_syn, tau_mem = net["tau_syn_ms"] / 1000.0, net["tau_mem_ms"] / 1000.0
    dt = sim["dt_ms"] / 1000.0

    def full(n: int, value: float) -> np.ndarray:
        return np.full(n, value, dtype=np.float32)

    nodes = {
        "input": nir.Input(input_type={"input": np.array([n_in])}),
        # train_srnn.py stores (source, target); NIR expects (target, source).
        "w_in": nir.Linear(weight=weights["w_in"].T.copy()),
        "hidden": nir.CubaLIF(
            tau_syn=full(n_hid, tau_syn),
            tau_mem=full(n_hid, tau_mem),
            r=full(n_hid, 1.0),
            v_leak=full(n_hid, net["v_leak"]),
            v_threshold=full(n_hid, net["v_threshold"]),
            v_reset=full(n_hid, 0.0),
            w_in=full(n_hid, tau_syn / dt),
        ),
        "v_rec": nir.Linear(weight=weights["v_rec"].T.copy()),
        "w_out": nir.Linear(weight=weights["w_out"].T.copy()),
        "readout": nir.CubaLI(
            tau_syn=full(n_out, tau_syn),
            tau_mem=full(n_out, tau_mem),
            r=full(n_out, 1.0),
            v_leak=full(n_out, net["v_leak"]),
            w_in=full(n_out, tau_syn / dt),
        ),
        "output": nir.Output(output_type={"output": np.array([n_out])}),
    }
    edges = [
        ("input", "w_in"),
        ("w_in", "hidden"),
        ("hidden", "v_rec"),
        ("v_rec", "hidden"),
        ("hidden", "w_out"),
        ("w_out", "readout"),
        ("readout", "output"),
    ]
    metadata = {
        "source": "references/shd/train_srnn.py of neurovisnn",
        "seed": seed,
        "time_unit": "second",
        "dt": dt,
        "spike": "the value 1 during one time step; w_in = tau_syn / dt",
        "discretisation": (
            "S[n] = u[n] > v_threshold; "
            "I[n+1] = exp(-dt/tau_syn) I[n] + W S_in[n] + V S[n]; "
            "u[n+1] = exp(-dt/tau_mem) u[n] (1 - S[n]) + (1 - exp(-dt/tau_mem)) I[n]"
        ),
        "reset": "to v_reset = 0, by multiplication",
    }
    return nir.NIRGraph(nodes=nodes, edges=edges, metadata=metadata)


def simulate_from_nir(graph: nir.NIRGraph, x: np.ndarray, dt: float) -> np.ndarray:
    """Hidden spikes of the exported graph, from its parameters only (float64)."""
    hidden = graph.nodes["hidden"]
    w_in = graph.nodes["w_in"].weight.astype(np.float64)
    v_rec = graph.nodes["v_rec"].weight.astype(np.float64)
    kappa = np.exp(-dt / hidden.tau_syn.astype(np.float64))
    lam = np.exp(-dt / hidden.tau_mem.astype(np.float64))
    # A spike is 1 during one step: it adds w_in * dt / tau_syn times its weight.
    gain = hidden.w_in.astype(np.float64) * dt / hidden.tau_syn.astype(np.float64)
    n_trials, n_steps, _ = x.shape
    syn = np.zeros((n_trials, len(kappa)))
    mem = np.zeros_like(syn)
    spikes = np.zeros((n_trials, n_steps, len(kappa)), dtype=np.uint8)
    for n in range(n_steps):
        spk = mem > hidden.v_threshold
        spikes[:, n] = spk
        drive = gain * (x[:, n].astype(np.float64) @ w_in.T + spk @ v_rec.T)
        mem, syn = (
            np.where(spk, hidden.v_reset, lam * mem) + (1.0 - lam) * hidden.r * syn,
            kappa * syn + drive,
        )
    return spikes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, default=srnn.DATA_DIR)
    parser.add_argument("--results", type=Path, default=srnn.RESULTS_DIR)
    args = parser.parse_args()

    state_path = args.data / f"srnn_seed_{args.seed}.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    hp = state["hparams"]
    if len(state["log"]) != state["n_epochs"]:
        sys.exit(
            f"{state_path} holds {len(state['log'])} of {state['n_epochs']} epochs: "
            "finish the training before exporting"
        )
    net, sim, extra = hp["network"], hp["simulation"], hp["not_in_the_article"]
    weights = {k: v.to(torch.float32) for k, v in state["best"]["weights"].items()}
    n_steps = round(sim["duration_ms"] / sim["dt_ms"])

    events = srnn.read_events(args.data / "shd_test.h5", sim["dt_ms"], sim["duration_ms"])
    chosen = first_of_each_class(events.labels)
    device = torch.device("cpu")
    x, labels = srnn.make_batch(events, chosen, n_steps, net["n_inputs"], device)
    with torch.no_grad():
        readout, spikes = srnn.forward(
            weights,
            x,
            kappa=math.exp(-sim["dt_ms"] / net["tau_syn_ms"]),
            lam=math.exp(-sim["dt_ms"] / net["tau_mem_ms"]),
            beta=extra["surrogate_beta"],
            detach_reset=extra["detach_reset"],
        )
    predicted = readout.max(dim=1).values.argmax(dim=1)
    x_np = x.dense(0, n_steps).numpy().astype(np.uint8)
    spikes_np = spikes.numpy().astype(np.uint8)

    graph = build_graph({k: v.numpy() for k, v in weights.items()}, hp, args.seed)
    graph_path = args.data / f"srnn_seed_{args.seed}.nir"
    data_path = args.data / f"srnn_seed_{args.seed}_test.nir"
    nir.write(graph_path, graph)
    dt_s = sim["dt_ms"] / 1000.0
    nir.write_data(
        data_path,
        nir.NIRGraphData(
            nodes={
                "input": nir.NIRNodeData({"spikes": nir.TimeGriddedData(x_np.astype(bool), dt_s)}),
                "hidden": nir.NIRNodeData(
                    {"spikes": nir.TimeGriddedData(spikes_np.astype(bool), dt_s)}
                ),
                "readout": nir.NIRNodeData({"v": nir.TimeGriddedData(readout.numpy(), dt_s)}),
            }
        ),
    )

    # Check on the files as written, not on the objects in memory.
    graph_back = nir.read(str(graph_path))
    data_back = nir.read_data(str(data_path))
    stored = np.asarray(data_back.nodes["hidden"].observables["spikes"].data)
    recomputed = simulate_from_nir(
        graph_back, np.asarray(data_back.nodes["input"].observables["spikes"].data), dt_s
    )
    n_mismatch = int((recomputed != stored).sum())
    share = n_mismatch / stored.size
    summary = {
        "script": "references/shd/export_nir.py",
        "seed": args.seed,
        "kept_epoch": state["best"]["epoch"],
        "recordings": {
            "rule": "first recording of each class, in the order of shd_test.h5",
            "indices": chosen.tolist(),
            "labels": labels.tolist(),
            "predicted": predicted.tolist(),
            "n_correct": int((predicted == labels).sum()),
        },
        "shapes": {
            "input_spikes": list(x_np.shape),
            "hidden_spikes": list(spikes_np.shape),
            "readout_v": list(readout.shape),
        },
        "n_spikes": {"input": int(x_np.sum()), "hidden": int(spikes_np.sum())},
        "check_numpy_simulation_from_nir_file": {
            # float64 against the float32 of PyTorch: a potential that sits on the
            # threshold can fall on either side, and the difference then spreads.
            "cells_compared": int(stored.size),
            "cells_that_differ": n_mismatch,
            "share": share,
            "limit": MAX_MISMATCH,
            "passed": share <= MAX_MISMATCH,
        },
        "files": [graph_path.name, data_path.name],
        "nir": nir.__version__,
    }
    args.results.mkdir(parents=True, exist_ok=True)
    out = args.results / f"export_seed_{args.seed}.json"
    out.write_bytes((json.dumps(summary, indent=1) + "\n").encode("utf-8"))
    print(f"wrote {graph_path.name}, {data_path.name} and {out.name}")
    print(
        f"{len(chosen)} recordings, {summary['recordings']['n_correct']} classified correctly; "
        f"hidden spikes: {n_mismatch} of {stored.size} cells differ from the NumPy simulation"
    )
    if share > MAX_MISMATCH:
        print("CHECK FAILED: the exported graph does not reproduce the spikes of the model")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
