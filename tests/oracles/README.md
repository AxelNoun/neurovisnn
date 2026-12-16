# Oracles

An oracle is a test case whose answer is known **before** the code runs: a population that fires at every time step, a silent one, a count done by hand.

A derived quantity may be marked `validated=True` only when such a test exists for it. The current ones are in `tests/test_derive.py` (`circuit` module) and `tests/test_train_indicators.py` (`train` module: arrays built by hand, such as ten units where unit *k* spikes exactly *k* times). The synaptic input has its closed forms and the currents recorded by NEST in `tests/test_synaptic_input.py` (data in `references/synaptic_input`). The statistics of `references/shd/aggregate_seeds.py` have theirs in `tests/test_shd_aggregate.py` (closed forms of the Student quantile, counts done by hand), the reading of event data in `tests/test_nir.py` and the placement of edge annotations in `tests/test_notation_draw.py`.

When an oracle needs a data file (a small recorded network with a known property, for instance), it goes in this directory with a note saying how it was built and why the answer is known.

Planned:

- the indicators of the `train` module on a simulated network built to have a known value (for example, a layer whose units are disconnected from the input must be reported as fully silent);
- a network with one modulated projection and a hand-computed gain, for the `circuit` module.
