# Gallery

Seven renderings: the five narratives and the three layouts, each at least once. They are the set that continuous integration renders on Linux, Windows and macOS and compares at every push ([reproducibility](reproducibility.md)). Nothing here is drawn for the site: `scripts/make_gallery.py` renders the set and copies the files as they are.

**Read this first.**

- Six of the seven show **made-up data**: a toy network and seeded spikes that stand for no experiment. They show what the tool draws, not a result. The seventh is a real training run, on one seed.
- All seven are marked **illustration**, not evidence; each picture says so in its footer.
- The reference networks whose data are not committed are **not here**: the first video of the network trained on Spiking Heidelberg Digits, and the cortical microcircuit. The [README](index.md#what-works-today) says what was done with them.

For each rendering: a still, the video (H.264, 1920 x 1080, 30 frames per second), the interactive page (the same frames as SVG, with a timeline; one file of 3 to 6 MB, 20 MB for the training run) and `numbers.json`, which holds every number shown, the scene, the versions and the hash of the frames. How to read the shapes, lines and arrow tips is in the [notation](notation.md).

## R1: the mean activity of a network

![Diagram of the demo network at 300 ms: an input, an excitatory and an inhibitory population in a loop, a readout; the fill of each node follows its rate and beads move along the edges](_generated/renders/r1/still.png)

The synthetic demo, layout `flow`. The fill of a node is the mean firing rate of its population over 20 trials, in bins of 10 ms; the beads on an edge follow the drive of the projection. Every rate is recounted from the spikes by a second code path before anything is drawn.

<video controls preload="metadata" width="100%" src="renders/r1/video.mp4"></video>

<a href="renders/r1/page.html">Interactive page</a> · <a href="renders/r1/video.mp4">video</a> · <a href="renders/r1/numbers.json">numbers.json</a>

Command: `neurovisnn demo --page -o out/demo`

## R2: two conditions side by side

![Two panels of the demo network on one clock and one scale: control, and weak inhibition where the weight from the inhibitory to the excitatory population is multiplied by 0.33; each rate is written with its interval](_generated/renders/r2/still.png)

The same toy network under two made-up conditions, 20 trials each, on one clock and one scale. Each rate is written with the 95 % Student interval of its mean over the trials. The intervals are a description, per bin and per panel: **no test of a difference between the conditions** is made.

<video controls preload="metadata" width="100%" src="renders/r2/video.mp4"></video>

<a href="renders/r2/page.html">Interactive page</a> · <a href="renders/r2/video.mp4">video</a> · <a href="renders/r2/numbers.json">numbers.json</a>

Command: `neurovisnn demo --narrative R2 --page -o out/demo-r2`

## R3: reference, perturbation, rescue

![Three panels of the demo network: control, weak inhibition, then weak inhibition with a weak input; the change made to the weights is written above each panel](_generated/renders/r3/still.png)

Three made-up conditions, read as reference, perturbation and rescue. What each condition does to the weights is declared in the design and written above its panel. As for R2, the intervals describe and do not test.

<video controls preload="metadata" width="100%" src="renders/r3/video.mp4"></video>

<a href="renders/r3/page.html">Interactive page</a> · <a href="renders/r3/video.mp4">video</a> · <a href="renders/r3/numbers.json">numbers.json</a>

Command: `neurovisnn demo --narrative R3 --page -o out/demo-r3`

## R4: one route at a time

![Route 1 of 2 of the demo network: only the projections from the input to the excitatory population and on to the readout are drawn](_generated/renders/r4/still_route_1.png)

![Route 2 of 2 of the demo network: only the two projections of the loop between the excitatory and the inhibitory population are drawn](_generated/renders/r4/still_route_2.png)

The same recording as R1, shown once per route, with the projections of that route only. Places, rates and the scale of the edges are those of the whole network. **The routes are chosen by the author; nothing measures that the activity follows them**, and the footer of the picture says so.

<video controls preload="metadata" width="100%" src="renders/r4/video.mp4"></video>

<a href="renders/r4/page.html">Interactive page</a> · <a href="renders/r4/video.mp4">video</a> · <a href="renders/r4/numbers.json">numbers.json</a>

Command: `neurovisnn demo --narrative R4 --page -o out/demo-r4`

## Layout `motif`

![The demo network with the layout motif: the excitatory population above its inhibitory partner, the input on the left and the readout on the right](_generated/renders/motif/still.png)

One column per local loop, each excitatory population above its inhibitory partners; partners are found from the structure, never from the activity. The demo network has a single loop, so this picture differs little from R1: the layout matters for networks with several loops, and no such network is in the gallery.

<video controls preload="metadata" width="100%" src="renders/motif/video.mp4"></video>

<a href="renders/motif/page.html">Interactive page</a> · <a href="renders/motif/video.mp4">video</a> · <a href="renders/motif/numbers.json">numbers.json</a>

Rendered by `scripts/render_check_set.py`.

## Layout `anatomy`

![A made-up network of two layers with the layout anatomy: one frame per layer, the excitatory population on the left and the inhibitory one on the right, the input outside the frames](_generated/renders/anatomy/still.png)

A made-up network of two layers, with seeded spikes whose rate steps up during a stimulus. One frame per declared region, stacked in the order of declaration: **an order, not a depth or a distance**. In this still, the edge from L1e to L2e crosses the rate written under L1e.

<video controls preload="metadata" width="100%" src="renders/anatomy/video.mp4"></video>

<a href="renders/anatomy/page.html">Interactive page</a> · <a href="renders/anatomy/video.mp4">video</a> · <a href="renders/anatomy/numbers.json">numbers.json</a>

Rendered by `scripts/render_check_set.py`.

## R5: a training run, epoch by epoch

![Training of a recurrent network on Spiking Heidelberg Digits at epoch 181 of 200: the diagram of the network above five panels of curves, accuracies, shares of hidden units below 20 Hz and silent, gradient norm, units that spike, gradient left after steps back](_generated/renders/r5/still.png)

The only rendering of the gallery made from real data: the training of the first reference network, a recurrent spiking network on Spiking Heidelberg Digits (Cramer et al. 2022), **one seed** (seed 8, 200 epochs). The upper panels show, once per epoch, the accuracies and the shares of hidden units under the threshold of the dead neuron ratio and without a spike, recounted before rendering. The lower panels show what probes measured on one batch of 256 validation recordings; they are drawn as given and not recounted. No regime of the gradient is named and no threshold is drawn. The still is the epoch whose weights were kept. Over the ten seeds trained, the mean test accuracy is 69.3 %, against 71.4 ± 1.9 % in the article; the [README](index.md#what-works-today) gives the details.

<video controls preload="metadata" width="100%" src="renders/r5/video.mp4"></video>

<a href="renders/r5/page.html">Interactive page</a> (20 MB) · <a href="renders/r5/video.mp4">video</a> · <a href="renders/r5/numbers.json">numbers.json</a>

Command: `python references/shd/make_training_video.py --seed 8 --tag _probes --page --output out/training`

## Rendering the gallery again

```bash
pip install -e ".[video,nir]"
python scripts/make_gallery.py
```

It takes from 7 to 25 minutes, depending on the machine. The frames and the numbers must then be the ones shown here; `frames_sha256` in each `numbers.json` is listed in [reproducibility](reproducibility.md). The video file differs from one system to the next.
