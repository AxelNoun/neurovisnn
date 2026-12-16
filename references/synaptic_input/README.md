# Check of the synaptic input against NEST

Neurovisnn recomputes the synaptic input of a projection from the spikes of its source population (`synaptic_input`, module `circuit`). Here it is compared with the currents that [NEST](https://www.nest-simulator.org) 3.10.0 records itself, on synthetic networks of excitatory and inhibitory neurons.

| Script | What it does |
|---|---|
| `record_with_nest.py` | simulates two networks and writes the spikes and the currents in `nest_currents.npz` (committed). Linux or WSL2, with the environment of `references/pd14` |
| `compare.py` | recomputes the currents from the spikes and writes `results.json` |

Both networks have 40 excitatory and 10 inhibitory neurons. In `exact`, every neuron has the same number of outgoing synapses, one weight and one delay. In `random`, connections, weights and delays are drawn at random, as in the cortical microcircuit.

## Result

The criterion was written before the first run; see the head of `record_with_nest.py`.

- **`exact`: met.** The largest difference is 6e-16 of the largest current, for a criterion of 1e-9. `tests/test_synaptic_input.py` repeats this comparison.
- **`random`: not met for three projections out of four.** The root mean square difference, in bins of 5 ms, is 9 to 20 % of the mean current, for a criterion of 10 %.

The computation gives every source neuron the same mean weight and every synapse the same delay. With 10 or 40 source neurons, those that fire may have more outgoing synapses than the others. The networks were then made larger, to test this explanation after the result was seen:

| Neurons | Smallest and largest difference over the four projections |
|---|---|
| 50 | 9.4 to 20.4 % |
| 200 | 2.7 to 5.8 % |
| 500 | 1.3 to 3.0 % |
| 2000 | 0.4 to 1.0 % |

The difference shrinks as the network grows, which agrees with it. One network of each size was drawn. **For small populations with random connections, the synaptic input of Neurovisnn is an approximation**, off by 10 to 20 % here.

To repeat the last three rows:

```bash
python references/synaptic_input/record_with_nest.py --times 4 --output times_4.npz
python references/synaptic_input/compare.py references/synaptic_input/nest_currents.npz times_4.npz
```

The second command rewrites `results.json` with the files it is given.
