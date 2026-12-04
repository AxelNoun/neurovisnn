# Notation

Neurovisnn draws every network with one graphical notation, the one proposed by Senk et al. (2022) in *Connectivity concepts in neuronal network modeling* (PLoS Comput Biol 18(9): e1010086, [doi:10.1371/journal.pcbi.1010086](https://doi.org/10.1371/journal.pcbi.1010086), Fig 8). The aim of that proposal is the aim of this tool: a reader should not have to learn a new visual language for each paper.

![Legend](assets/legend.png)

The legend above is produced by `neurovisnn legend`. It is drawn by the same functions as the diagrams (`neurovisnn/core/notation.py`), so the legend and the diagrams cannot disagree.

> **To do before the first public release.** The notation was implemented from the text of the article. Each element still has to be compared with the original figure, and this page corrected where they differ.

## The standard elements

### Nodes

| Element | Meaning | In the data model |
|---|---|---|
| Square | generic population, type not stated | `kind="generic"` |
| Triangle | excitatory population | `kind="excitatory"` |
| Circle | inhibitory population | `kind="inhibitory"` |
| Hexagon | stimulating device (an input, a generator) | `kind="stimulator"` |
| Parallelogram | recording device | `kind="recorder"` |
| Thin frame | a single unit | `size == 1` |
| Thick frame | a population | `size > 1` |

### Edges

| Element | Meaning | In the data model |
|---|---|---|
| Solid line | deterministic connection rule (one-to-one, all-to-all, an explicit weight matrix) | `rule="deterministic"` |
| Dashed line | probabilistic connection rule (random with a probability, fixed in-degree, fixed out-degree) | `rule="probabilistic"` |
| Open arrowhead | generic connection, sign not stated | `sign="generic"` |
| Filled triangle | excitatory connection | `sign="excitatory"` |
| Filled circle | inhibitory connection | `sign="inhibitory"` |

Senk et al. also define annotations written next to an edge, for instance the connection probability *p*, the in-degree *K_in*, the out-degree *K_out* or the number of synapses *N_syn*. The data model has a free-text `annotation` field for them; drawing it on the diagram is planned.

## The Neurovisnn extensions

The article allows additional elements provided the legend defines them. Neurovisnn adds two, and always draws them **in colour** so that they cannot be mistaken for the standard, which is black.

### Modulatory projection

A purple line ending in an open diamond, **on the edge it acts on** rather than on a node.

It stands for a projection whose effect is not added to the input of the target, but scales another projection (a gain, a gate). Neither the standard notation nor NIR has an element for this: in NIR, everything that arrives at a node is summed. In the data model it is `nature="modulatory"` together with `modulates=(source, target)`, the projection being scaled.

### Activity

- The **fill level** of a node is its firing rate, on the scale stated under the title.
- **Beads** travelling along an edge show its drive: faster, larger and more opaque when the drive is higher.

Dashes are never animated. A dashed line already means "probabilistic"; moving dashes to show a flow would give one sign two meanings.

Colours carry no information that shapes do not: blue fill and beads for excitatory, red for inhibitory, grey for the rest. A diagram stays readable in greyscale.

## Converting an existing schematic

Three steps, the same for every schematic:

1. **List the populations.** For each one: is it a single unit or many (frame), and is it excitatory, inhibitory, a device, or not stated (shape)? When the source does not say, use the square. Do not guess.
2. **List the projections.** For each one: is the rule deterministic or probabilistic (line), and is the sign excitatory, inhibitory or not stated (tip)?
3. **Write it down** as a `Network` and let the tool draw it.

### Example 1: a "two boxes" excitatory-inhibitory network

Many papers draw a balanced random network as two boxes labelled E and I, four arrows between them, and an arrow coming from outside. The arrows usually all look the same; the reader learns from the text that I is inhibitory and that connections are random.

| In the original schematic | In the standard notation |
|---|---|
| box "E" | triangle, thick frame |
| box "I" | circle, thick frame |
| arrow from outside | hexagon (stimulating device), solid lines |
| arrows from E | dashed lines (random connectivity), filled triangle tips |
| arrows from I | dashed lines, filled circle tips |

![Excitatory-inhibitory network](assets/example-ei_network.png)

Source: [`examples/01_build_a_network.py`](../examples/01_build_a_network.py).

### Example 2: a layer stack from a deep-learning diagram

Trained spiking networks are usually drawn as a row of layer blocks: `Input - Linear - LIF - Linear - LIF - Output`. In the standard notation the neurons are the nodes and the weights are the edges:

| In the original schematic | In the standard notation |
|---|---|
| "Input" block | hexagon |
| "LIF" block | square, thick frame (the type is not stated: a trained layer mixes positive and negative weights) |
| "Linear" block | edge, solid line (an explicit weight matrix), open arrowhead (mixed signs) |
| recurrent "Linear" block | edge from the population to itself |
| "Output" block | parallelogram |

![Recurrent network read from NIR](assets/example-feedforward.png)

This conversion is automatic for networks stored as NIR graphs. Source: [`examples/02_from_nir.py`](../examples/02_from_nir.py). When all the weights leaving a population have the same sign, the adapter draws it as excitatory or inhibitory; pass `refine_kinds=False` to keep squares.

### Example 3: a layered cortical model

For a model such as the cortical microcircuit of Potjans and Diesmann (2014), with an excitatory and an inhibitory population in each of four layers:

| In the model | In the standard notation |
|---|---|
| eight populations | four triangles and four circles, thick frames |
| connections drawn with a probability | dashed lines, tip by the type of the source |
| thalamic input, background input | hexagons |
| spike recorders | parallelograms |

No figure is shown here yet: with dozens of projections between eight mutually connected populations, the `flow` layout is not readable. This example is the test case for the `anatomy` layout (milestone 4).

## When the notation is not enough

If a model needs something this page does not cover (gap junctions, plasticity rules, spatial kernels), do not overload an existing sign. Open an issue describing the concept; an extension is added to the legend first, then to the drawing.
