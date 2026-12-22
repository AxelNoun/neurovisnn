# Notation

Neurovisnn draws every network with one graphical notation, the one proposed by Senk et al. (2022) in *Connectivity concepts in neuronal network modeling* (PLoS Comput Biol 18(9): e1010086, [doi:10.1371/journal.pcbi.1010086](https://doi.org/10.1371/journal.pcbi.1010086), Fig 8). The aim of that proposal is the aim of this tool: a reader should not have to learn a new visual language for each paper.

![Legend](assets/legend.png)

The legend above is produced by `neurovisnn legend`. It is drawn by the same functions as the diagrams (`neurovisnn/core/notation.py`), so the legend and the diagrams cannot disagree.

## The standard elements

### Nodes

The **node type** is told by the shape, the **node class** by the frame.

| Element | Meaning | In the data model |
|---|---|---|
| Square | generic node: the specific types do not apply, or are not emphasised | `kind="generic"` |
| Triangle | excitatory neural node | `kind="excitatory"` |
| Circle | inhibitory neural node | `kind="inhibitory"` |
| Hexagon | stimulating device node (an input, a generator) | `kind="stimulator"` |
| Parallelogram | recording device node | `kind="recorder"` |
| Thin frame | an individual unit | `size == 1` |
| Thick frame | a population | `size > 1` |

For a population the article allows a thick frame or a double frame. Neurovisnn draws the thick one only.

### Edges

| Element | Meaning | In the data model |
|---|---|---|
**Determinism** is told by the line, the **edge type** by the tip, the **directionality** by where the tips are.

| Element | Meaning | In the data model |
|---|---|---|
| Solid line | deterministic connection rule (one-to-one, all-to-all, explicit connections such as a weight matrix) | `rule="deterministic"` |
| Dashed line | probabilistic connection rule (pairwise Bernoulli, random with a fixed total number, a fixed in-degree or a fixed out-degree) | `rule="probabilistic"` |
| Classical open arrowhead | generic edge: the specific types do not apply, or are not emphasised | `sign="generic"` |
| Filled triangle | excitatory edge | `sign="excitatory"` |
| Filled circle | inhibitory edge | `sign="inhibitory"` |
| One tip, at the target | unidirectional connection | every projection |
| A tip at both ends | bidirectional connection: the same connections and the same parameters in both directions | **not in the data model yet**; use two projections |

### Annotations

An edge can carry annotations. In the article the concept and its constraint are written above the edge, the parameterization below it.

| Annotation | Meaning |
|---|---|
| δ | one-to-one |
| Ω | all-to-all |
| *X* | explicit connections |
| *p* | pairwise Bernoulli, with probability *p* |
| *N_syn* | random, fixed total number of connections |
| *K_in* | random, fixed in-degree |
| *K_out* | random, fixed out-degree |
| *A*, *M* | autapses allowed, multapses allowed; a struck-out letter means prohibited |
| *w* with an overline | constant parameter (here a weight) |
| *w* ~ *D* | parameter drawn from the distribution *D* |
| *f*(·) | functional dependence, for instance *p*(*r*) on distance or *w*(*t*) on time |

In the data model a projection has two free-text fields for them: `concept`, drawn above the edge, and `parameterization`, drawn below it.

```python
Projection(
    "E", "I", sign="excitatory", rule="probabilistic", concept="p = 0.1", parameterization="w ~ D"
)
```

How they are placed:

- at the middle of the edge, the text kept horizontal;
- "above" is the side of the edge towards the top of the picture; for a vertical edge, its left side;
- on a loop and on the two edges of a reciprocal pair, where the inner side has no room, both are written on the outer side, the concept on the first line and the parameterization under it.

Three limits. The text is written as given: the bundled font has no overline and no strike-out, so a constant parameter and a prohibited constraint cannot be typeset as in the article; write them out (`w = 0.1`, `no autapses`). A concept that starts with one of the symbols above must agree with the line: `p = 0.1` on a projection declared deterministic is refused. The `annotation` field is a note on where a projection comes from (the NIR adapter writes the names of the weight nodes there); it is not drawn, and the NIR adapter writes no concept.

## Checked against the article

Every element was compared with Fig 8 of the article, read in full resolution, and with the text of its section "Proposal for a graphical notation for network models", on 4 December 2026.

| Element | Article | Neurovisnn | Difference |
|---|---|---|---|
| Five node shapes | square, triangle, circle, hexagon, parallelogram | the same, same orientation | none |
| Node class | thin frame; thick or double frame | thin frame; thick frame | the double frame is not offered |
| Determinism | solid line; dashed line | the same | none |
| Edge type | classical arrowhead, filled triangle, filled circle | the same | none |
| Directionality | one tip, or a tip at both ends | one tip | bidirectional edges are in the legend but not in the data model |
| Annotations | symbols above and below the edge | text above and below the edge; on the outer side for a loop or a reciprocal pair | no overline and no strike-out; the outer-side rule is not in the article (added on 8 December 2026) |
| Colour | free; red for inhibitory and blue for excitatory is one of the conventions cited | blue for excitatory, red for inhibitory | none |

## The Neurovisnn extensions

The article allows additional elements provided the legend defines them. Neurovisnn adds four, and always draws them **in colour**, while it draws the standard elements in black, so that the two cannot be mistaken. The article itself leaves colour free.

### Modulatory projection

A purple line ending in an open diamond, **on the edge it acts on** rather than on a node.

It stands for a projection whose effect is not added to the input of the target, but scales another projection (a gain, a gate). Neither the standard notation nor NIR has an element for this: in NIR, everything that arrives at a node is summed. In the data model it is `nature="modulatory"` together with `modulates=(source, target)`, the projection being scaled.

### Region

A pale sand-coloured frame under the nodes, with the name of the region in its corner. Only the `anatomy` layout draws it. The frames follow the order in which the regions are declared: they show neither a depth nor a distance, and with two regions or more the footer of the picture says so.

The article has no element for a region. The arrangement is the one of Fig 1 of [Potjans and Diesmann (2014)](https://doi.org/10.1093/cercor/bhs358): one band per cortical layer, the excitatory population on the left and the inhibitory one on the right, the thalamic input outside. That figure draws only the connections with a probability above 0.04; Neurovisnn applies no threshold.

### Named entry

A short line that arrives on its target, with the name of its source written at its free end, in bold and in the colour of that source. The line itself keeps the standard signs: black, dashed when the rule is probabilistic, its tip for the sign.

It stands for a projection that enters a region from outside it, and replaces the line that would cross the picture from the source. Nothing about the projection is lost: its source is named instead of joined. The drawing is then read from the target: all the inputs of a population are around it, but what a population sends is not gathered in one place.

Only a scene with `projections_drawn = "named"` draws it, in the `anatomy` layout and not in the panels of R2 and R3, which are too narrow. By default every projection between two local loops in different regions becomes a named entry; the scene key `named` lists them instead, the others between two loops being counted in the footer and named in `numbers.json`, and may add the projections of an input. A population takes five named entries at most, four when its frame leaves no room under it; more are refused, and the message says to list fewer. The lines inside a region are then straight and the label of a node stands beside it.

The article has no such element. Its nearest relative is the off-page connector of circuit diagrams.

### Activity

- The **fill level** of a node is its firing rate, on the scale stated under the title.
- **Beads** travelling along an edge show its drive: faster, larger and more opaque when the drive is higher. The drive is the mean synaptic input of one target cell when the network declares its synapses; the footer then says so, with the largest value and its unit. Otherwise it is a proxy (rate x size x weight), which only orders the projections.

Dashes are never animated. A dashed line already means "probabilistic"; moving dashes to show a flow would give one sign two meanings.

### Colour

No standard that fixes the colour of a type of neuron was found (search of 16 December 2026): neither the community nomenclature of cortical cell types (Yuste et al. 2020, [doi:10.1038/s41593-020-0685-8](https://doi.org/10.1038/s41593-020-0685-8)) nor the common cell type nomenclature (Miller et al. 2020, [doi:10.7554/eLife.59928](https://doi.org/10.7554/eLife.59928)) proposes one, and Senk et al. give colour no meaning of its own. Neurovisnn follows four rules:

1. **Colour repeats, it never informs alone.** The shape says what a node is and the tip says what an edge does. A diagram stays readable in greyscale.
2. **Blue is excitatory, orange-red is inhibitory**, grey is everything else (inputs, recorders, generic nodes), purple is modulation. Fills and beads take these colours; the lines of the standard elements stay black.
3. **Subtypes of inhibitory cells (PV, SOM, VIP) stay in the orange-red family** and are told apart by their names. No common colour code for them was found.
4. **The legend always states the code**, because the opposite one is also in use.

Why this pair. Senk et al. (2022) report two habits: excitatory in red and inhibitory in blue ("water tap"), or inhibitory in red and excitatory in blue or black ("bank account"), which they use in their Fig 1. The Allen Institute's whole mouse brain taxonomy agrees with the second: glutamate `#2B93DF`, GABA `#FF3358` ([file of 15 December 2023](https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/WMB-taxonomy/20231215/cluster_annotation_term.csv)). Its colours for the subclasses are made to separate 338 of them in an atlas, not to be read on a diagram.

Blue and orange-red also stay far apart for colour-blind readers, which a test checks with the simulation of Machado et al. (2009, [doi:10.1109/TVCG.2009.113](https://doi.org/10.1109/TVCG.2009.113)). Green for excitatory and red for inhibitory is avoided: without green cones the two can merge.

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
| "connection probability 0.1" in the text | *p* = 0.1 along each random edge |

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

No figure is shown here. `references/pd14/draw_structure.py` draws this model with the `anatomy` layout, one frame per cortical layer; it is readable when only the projections inside the local loops are drawn.

## When the notation is not enough

If a model needs something this page does not cover, do not overload an existing sign. The article already suggests two of them: a zig-zag line for gap junctions, and the annotations *w*(*t*) for plastic weights and *p*(*r*) for spatial kernels. The two annotations can be written as text; the zig-zag line is not drawn. Open an issue describing the concept; an extension is added to the legend first, then to the drawing.
