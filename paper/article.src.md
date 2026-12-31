# Neurovisnn: audited circuit animations for spiking neural networks

**Draft 2. Not submitted, not reviewed.** Text marked TODO needs the author.

Axel Coiffard-Donaty, independent researcher, France (TODO: city). ORCID: [0009-0006-4453-0582](https://orcid.org/0009-0006-4453-0582)

## Abstract

Pictures of spiking neural networks are often either schematics drawn by hand, which no data back, or raster plots, which show data without the circuit. Neurovisnn is an open-source Python package that takes a network and its spikes and produces a diagram, an animation and a file of the numbers behind them. It follows three rules. Networks are drawn in one published notation (Senk et al., 2022). Every firing rate on screen is recomputed from the spikes by a second code path, and nothing is rendered when the two disagree. Each output says whether it is an illustration or evidence, and a picture whose cells were grouped by looking at the activity it shows cannot be marked as evidence. We describe the method and apply it to three networks that we trained or simulated against criteria written beforehand: a recurrent network trained on spoken digits, a full-scale model of a cortical microcircuit, and a small network whose best possible accuracy is known. The first and the third meet their criterion. The second does not: one population out of four fires {{pd14_l23e_diff}} % above the published rate, and we trace most of that excess to rounded connection probabilities. The software checks that a picture agrees with its data. It does not check that the data are right, nor that a reader understands the picture better; we did not measure the latter.

**Keywords:** spiking neural networks; visualization; reproducibility; graphical notation; cortical microcircuit; open-source software

## 1. Introduction

Published descriptions of neuronal network models vary in content and in form, which makes them hard to compare and to reproduce (Nordlie et al., 2009). Diagrams share the problem. Senk et al. (2022) surveyed how connectivity is described and proposed a graphical notation in which the shape of a node, its frame, the line of an edge and its tip each carry one meaning.

A notation settles what a sign means. It does not settle whether an animated picture of activity shows what the network did. Between the spikes and the screen lie choices that are rarely reported: the bin, the scale, the slowing factor, which cells were grouped and when that was decided. Grouping cells by the effect that is then displayed is a form of circular analysis (Kriegeskorte et al., 2009), and a convincing animation can hide it.

Several tools show spiking networks. NEST Desktop builds and explores NEST simulations in a graphical interface (Spreizer et al., 2021). VIOLA displays the output of simulations of layered, spatially organised networks in a browser (Senk et al., 2018). The Open Source Brain explorer shows, edits and runs models in three dimensions (Quintana et al., 2015). Nowke et al. (2015) study how to bring such views into the daily work of modellers. For trained networks, VS2N shows the recorded activity over time in a browser, whatever the simulator (Elbez et al., 2021), and SNNtrainer3D designs, trains and shows small networks in three dimensions (Jurj et al., 2024). These are interactive tools for exploring a model. Neurovisnn has another purpose: a fixed, repeatable output, made to be put in a talk or in a paper, with the numbers it shows and a record of how it was made. Section 3.5 compares what these tools write and check. The list comes from searches of Europe PMC, OpenAlex and GitHub made on 28 December 2026 (`docs/prior-art.md`); it is not a systematic review.

Our contribution is a rendering chain in which the checks are part of the program rather than left to the care of its user, and an account of what this chain did, and failed to do, on three networks.

## 2. Method

### 2.1 Inputs

A rendering starts from three objects: a network (populations and projections), a recording (for each population, an array of zeros and ones over trials, time steps and units) and a design (the epochs of a trial and the condition of each trial). Validation returns all the problems of a file at once. Networks can be read from the Neuromorphic Intermediate Representation (Pedersen et al., 2024). Recordings can be read from Neo objects (Garcia et al., 2014) and from Neurodata Without Borders files (Rübel et al., 2022). A scene file in TOML holds every choice of a rendering, so that it can be repeated without interaction.

### 2.2 Notation

Shapes, frames, lines and tips are those of Fig 8 of Senk et al. (2022): a triangle for an excitatory population, a circle for an inhibitory one, a dashed line for a probabilistic rule (Figure 1). The legend is drawn by the functions that draw the diagrams, so the two cannot drift apart. Two elements of the source are missing: edges with a tip at both ends, and the typographic marks of its annotations (overline, strike-out).

Activity is added without giving an existing sign a second meaning. The fill level of a node is its firing rate. Beads that travel along an edge show the drive of the projection. Dashes never move, because a dashed line already means a probabilistic rule. Three more elements, always in colour, are defined in the legend: a projection that scales another one, a frame for a region, and a named entry, a short line that carries the name of its source in place of a line across the picture.

### 2.3 Quantities

The rate of a population is the number of its spikes in a bin, divided by the number of trials, the number of units and the duration of the bin. A frame shows the rate of the bin that holds its time, never a value between two bins.

The drive of a projection is the mean synaptic input of one target cell, computed from the spikes of the source population for exponential synapses of declared time constant and delay. We compared it with the currents that NEST (Gewaltig & Diesmann, 2007) records itself. When all the source cells have the same outgoing synapses, the two agree to rounding error. With random connections the computation is an approximation, since it gives each source cell the mean output. In a network of {{syn_small}} neurons the root mean square difference is {{syn_small_low}} to {{syn_small_high}} % of the mean current: our criterion, {{syn_limit}} %, is missed by {{syn_failed}} projections out of {{syn_total}}. Larger networks, tried after this result, bring it to {{syn_large_low}} to {{syn_large_high}} % with {{syn_large}} neurons. When a network declares no synapse, the beads show a proxy (rate times size times weight) that is not a current, and the picture says so.

Three indicators describe training: the share of units that spike less than a threshold, the share of silent units at each time step, and the slope of the gradient over time. Every quantity carries a unit, a reference and a flag that may be set only when a test checks it on a case whose answer is known without running the function.

### 2.4 Audit

Before anything is drawn, the rates are counted again from the spikes with plain loops that share no code with the vectorised function that produced them, and the synaptic inputs are recomputed by a direct sum over the spikes. If a value differs by more than a small tolerance ({{audit_tolerance}} Hz for rates), the program lists the disagreements and writes no picture. The tests of the package alter the rates on purpose and check that both things happen.

The audit has a limited reach. It detects an error of computation between the recording and the screen. It cannot detect an error that is already in the recording, nor a mistake in a definition that both paths share.

### 2.5 Illustration or evidence

Each output is marked as an illustration or as evidence. A grouping found in the activity, such as clusters, can never support evidence. A grouping that depends on activity can do so only if it was fixed independently of the result shown. The user declares when a choice was made; the program enforces what follows from the declaration and cannot verify the declaration itself.

### 2.6 Narratives

Five narratives order the frames: one recording over time (R1), two conditions side by side (R2), a reference, a perturbation and a rescue (R3), one route of the network at a time (R4), and a training run epoch by epoch (R5). Conditions share one clock and one scale. In R2 and R3 each rate is given with the 95 % Student interval of its mean over trials. These intervals are computed bin by bin, without correction for the number of bins. They describe a spread and test no difference.

### 2.7 Repeatable output

Frames follow a virtual clock. Text uses a font shipped with the package, coordinates are rounded to two decimals, and frames are rasterised without a browser. For each of the five narratives and each of the three layouts, the vector files, the frames and the numbers were the same on Linux, Windows and macOS, in {{env_low}} to {{env_high}} environments depending on the rendering. The encoded video differs between systems, because each has its own build of the encoder; the frames, not the video, are what a citation should identify. This is an observation on the environments tried, not a proof.

### 2.8 Installation and use

From a clone, `python -m pip install -e ".[video]"` installs the package with the video encoder. `neurovisnn doctor` checks the installation and `neurovisnn demo` renders a small synthetic network. The other extras add the readers of the file formats.

### 2.9 Use of an AI assistant

Claude (Anthropic; models Claude Fable 5.2, Claude Opus 5.5 and Claude Opus 5.6) was used through Claude Code in December 2026 to write code, tests and documentation, to run and analyse the simulations and the trainings, to check the references against their records, and to draft this text. The figures are drawn by the package from data; no image comes from a generative model. The author read and corrected what the assistant produced, and is accountable for the whole content.

## 3. Three use cases

The three networks are kept outside the package, with their scripts and results. For each one a criterion was written before the runs that it judges, and the verdict is reported whatever it is.

### 3.1 Is the network training properly? Spoken digits

**Network and criterion.** We trained the recurrent baseline of Cramer et al. (2022) on the Spiking Heidelberg Digits: {{shd_inputs}} input channels, {{shd_hidden}} recurrent leaky integrate-and-fire neurons and {{shd_classes}} readout units, with a surrogate gradient (Neftci et al., 2019). The source reports a test accuracy of {{shd_pub}} ± {{shd_pub_sd}} % over {{shd_pub_n}} experiments. We required the mean of ten seeds to be within two of these standard deviations ({{shd_crit_low}} to {{shd_crit_high}} %). This threshold was fixed before any training; the way of summarising the seeds was written down when four of the ten were known, and did not change the threshold.

**Result.** The mean is {{shd_mean}} % (standard deviation {{shd_sd}} points, 95 % Student interval of the mean {{shd_low}} to {{shd_high}} %, n = {{shd_n}}). The criterion is met. The mean is nevertheless {{shd_gap}} points below the published one, which lies outside our interval, and we did not look for the cause. The article leaves several settings open that we had to choose.

**What is shown.** Figure 2 is a still of a video that follows one training run epoch by epoch. Figure 3 shows a trained network, then the same network with its recurrent weights set to zero, then with its input strengthened until the mean hidden rate comes back. Over the ten networks, cutting the recurrence lowers the mean accuracy from {{res_intact}} to {{res_cut}} %. Restoring the mean rate ({{res_rate_intact}} Hz intact, {{res_rate_cut}} Hz cut, {{res_rate_resc}} Hz restored) leaves it at {{res_resc}} %, where chance is {{shd_chance}} %. Within a network, the stronger input changes the accuracy of the cut network by {{res_diff}} points on average (95 % Student interval {{res_diff_low}} to {{res_diff_high}}, n = 10). The mean rate that a picture shows most readily is therefore not what these networks lost. They were trained with their recurrence and the readout was not retrained, so this does not say that a network without recurrence could not learn the task.

### 3.2 How does the network compute? A cortical microcircuit

**Network and criterion.** We simulated the model of Potjans and Diesmann (2014) at full scale, {{pd14_n}} neurons and about 0.3 billion synapses, with NEST {{pd14_nest}}, from the text of the article. The criterion had three points: the rate of each excitatory population within 20 % of the published one, inhibitory rates above excitatory ones in each layer with L5e the most active excitatory population, and a mean coefficient of variation of the interspike intervals above 0.8.

**Result.** The criterion is not met (Table 1). The last two points hold, and three of the four rates are within {{pd14_others}} %, but L2/3e fires {{pd14_l23e_diff}} % above the published rate.

Table 1. Spontaneous rates over {{pd14_s}} s, one network. The article prints the excitatory rates; the inhibitory ones, marked "figure", were read in its Figure 6B after the simulation and are not part of the criterion. The last column uses the connection probabilities with four decimals and the parameters of the authors' implementation.

| Population | Published, Hz | Simulated, Hz | Difference, % | With the authors' parameters, Hz |
|---|---|---|---|---|
{{pd14_table}}

We then looked for the cause; these runs were decided after the result and are exploratory. The article prints connection probabilities with three decimals. The same table is printed with four by Lindqvist and Podobas (2024). In runs of 10 s, L2/3e fires at {{pd14_3dec_2}} and {{pd14_3dec_3}} Hz with three decimals (seeds 2 and 3) and at {{pd14_4dec_1}} and {{pd14_4dec_2}} Hz with four (seeds 1 and 2). With the parameters of the authors' implementation as well, all eight rates are within {{pd14_auth_max}} % of the rates printed in the documentation of that implementation. Rounding a published table to three decimals was thus enough to move one population outside a 20 % tolerance.

The agreement with the documented rates depends on the background input. Ten reference realizations published with the current implementation of the authors (Tetzlaff et al., 2026) give other rates: L4e fires at {{ref_l4e}} Hz there, against {{ref_l4e_ours}} Hz in our run with their parameters, and L4e, L4i, L5i and L6i differ by {{ref_sd_low}} to {{ref_sd_high}} standard deviations between networks. These realizations replace the Poisson background of the article by a constant current. With Poisson trains, one run of the same implementation gives {{ref_l4e_poisson}} Hz for L4e.

**What is not reproduced.** The response to a thalamic pulse remains unexplained. At the {{pd14_th}} Hz given in the article it is far weaker than in its Figure 10. We then tried {{pd14_th120}} Hz, the rate used by the first public code of the authors. L4e gives {{th_l4e}} extra spikes per 100 neurons in the 20 ms after the onset, against {{fig_l4e}} read in the figure, while L2/3e gives {{th_l23e}} ± {{th_l23e_hw}} against {{fig_l23e}}. With the authors' parameters L2/3e gives {{tha_l23e}} ± {{tha_l23e_hw}}. The ± is the half width of the 95 % Student interval over {{pd14_pulses}} pulses given to one network, whereas the article averages 100 networks. The draw of the network does not explain the excess: three other networks with the authors' parameters give a mean of {{net_l23e}} (95 % Student interval between networks {{net_l23e_low}} to {{net_l23e_high}}, n = {{net_n}}), with a comparison fixed before these runs. Our script is not its origin either: the current public implementation of the authors, given the same pulses with the same version of NEST, gives {{inm_l23e}} ({{inm_l23e_low}} to {{inm_l23e_high}}, n = {{inm_n}}), again above the figure and again by a rule fixed before the runs. The difference between the two implementations, {{inm_diff}} ({{inm_diff_low}} to {{inm_diff_high}}, Welch), is too imprecise to show that they are equivalent. L5e exceeds the figure with our script ({{net_l5e}} against {{fig_l5e}}); with that of the authors its interval includes the figure ({{inm_l5e}}, {{inm_l5e_low}} to {{inm_l5e_high}}). The code that drew the figure is older and was not run. The article doubles the weight from L4e to L2/3e; without the doubling, in one network, L2/3e is silent before the pulse and does not respond to it ({{cause_l23e}}), so this does not explain the excess either. Nor does the smaller spread of this weight in the first public code of the authors: three networks give {{sd14_l23e}} ({{sd14_l23e_low}} to {{sd14_l23e_high}}), above the figure. By the rule fixed before these runs the setting is discarded, although the mean gap to the figure over the eight populations decreases in each of the three networks. We do not know the cause, and we do not claim to reproduce that figure.

**What is shown.** Figure 4 draws one frame per cortical layer. The {{pd14_nproj}} projections drawn together are unreadable. The picture therefore draws those inside a layer as lines, those of the thalamus and those between layers above a probability of {{pd14_shown}} as named entries, and writes in the footer how many are left out.

### 3.3 Did it learn what we think? A task with a known ceiling

**Network and criterion.** A network trained on real data does not tell how far it is from the best possible result. We therefore built a task whose ceiling is known. A recording has {{ord_steps}} time steps and {{ord_codes}} channels, with one event A, one event B and {{ord_bg}} background events. The label says whether A came before B, and is wrong in {{ord_wrong}} % of the recordings at random. A rule that reads the order perfectly is right in {{ord_ceiling}} % of them on average, and counting events gives 50 %. The network has {{ord_hidden}} hidden and 2 output leaky integrate-and-fire neurons and no recurrence.

Three conditions were committed to the repository before the first training run: a mean accuracy of at least {{ord_min}} % over ten seeds; no seed above {{ord_max}} %, since a higher value would mean that the label leaks into the input; and a mean between {{ord_s_low}} and {{ord_s_high}} % when the order of the events is destroyed. The author knew the result of an earlier feasibility test on the same task (83.2 ± 1.3 % over three seeds) when writing them, so they are not blind.

**Result.** The three conditions hold. The mean is {{ord_mean}} % (standard deviation {{ord_sd}} points, 95 % Student interval of the mean {{ord_low}} to {{ord_high}} %, n = {{ord_n}}), the highest seed reaches {{ord_highest}} %, and the mean falls to {{ord_scr}} % without the order. The true order is found in {{ord_found}} % of the test recordings, and in {{ord_close}} % of those where the two events are one or two steps apart.

**What is shown.** Figure 5 puts the two orders side by side for seed 0, chosen before the results; it is also the lowest of the ten. The picture led to a correction of our own reading. A first still, taken after both events, showed almost no difference between the orders. Looking for the reason, we found that in this network the first output spike always comes before the second event, in the {{ord_first}} test recordings that have one. The same count on the ten networks, exploratory like the first, finds {{ord_late}} exceptions in {{ord_first_all}} recordings. These networks can solve the task by noticing which event comes first, and their accuracy is no evidence that they keep a memory of the order. The still was then moved to an earlier time, a choice made after seeing the result; the picture is marked as an illustration.

### 3.4 Reading recordings made by others

To test the readers on files that we did not make, five public data sets were read twice, once by the package and once by a reading that does not use it. Three are in `references/recordings`: macaque motor cortex during reaching (Churchland & Kaufman, 2022) and during grasping (Brochier et al., 2018), and mouse motor cortex (Economo & Svoboda, 2022; {{rec_sessions}} sessions). No cell of the arrays differed, over {{rec_cells}} million cells. The two others, in `references/published`, gave the same result: units of the human medial temporal lobe (Zheng et al., 2022), and two neurons of macaque motor cortex distributed with the Elephant library, whose documentation attributes them to Riehle et al. (1997). This checks that spikes land in the right trial, time step and unit. It says nothing about the biology.

### 3.5 Comparison with existing tools

**The same rates as an established library.** The rates of Figure 4 were computed again with Elephant {{ele_version}} (Denker et al., 2026), from the same spike file read without our package. In the {{ele_populations}} cortical populations, every one of the {{ele_bins}} bins agrees with the numbers file to its sixth decimal. In the thalamus, Elephant counts {{ele_lost}} spikes more: they share a 1 ms step with another spike of the same unit, the renderer merges the two, and it says so in a warning. This is a check of the rates only, on one file.

**What the tools write.** Table 2 was filled from the source code of each tool, read on 31 December 2026; the programs were not run. "None found" means that a search of the code found nothing, not that the function cannot exist. SNNtrainer3D and the Open Source Brain explorer are left out: according to their abstracts, they edit and run a model and do not aim at recorded activity.

Table 2. Neurovisnn and four interactive or scripted tools.

| | Input | Circuit drawn | File written | Second count of what is shown |
|---|---|---|---|---|
| Neurovisnn | recorded or simulated spikes (NIR, Neo, NWB, arrays) | populations and projections | SVG, PNG, MP4, HTML page, numbers file | yes, before drawing |
| NEST Desktop 4.3.0 | simulations that it runs (NEST, Norse or PyNN) | nodes and connections, edited by hand | PNG, SVG, JPEG or WebP of a plot; events in JSON or CSV | none found |
| VIOLA (2018) | spike files with positions, or binned activity | layers, without projections | none found | none found |
| VS2N (January 2024) | activity stored by a simulator in a database | neurons in a plane, coloured by their spikes | none found besides the image export of its plotting library | none found |
| Viziphant 0.5.0b1 | Neo objects and results of Elephant | no | figures, and one animation of trajectories (GIF or MOV) | none found |

The interactive tools do what Neurovisnn does not: they let a person build a network, change it and look around in the activity. For exploring a model they are the better choice. Neurovisnn fits a narrower need, a fixed picture or video of a circuit whose numbers can be checked. Alpaca (Köhler et al., 2024) also records how a result was made, in more detail and in a standard format, for any analysis script; it does not draw circuits and could be combined with ours. We did not measure whether readers understand one kind of picture better than another.

**Cost.** On a laptop, making the still and the numbers file of Figure 4 took {{cost_total}} s, of which {{cost_reading}} s went to reading the two spike files and cutting them around the pulses. The rest took {{cost_rest}} s, with {{cost_audit}} s for the audit. This is one run, with other programs open. The check costs little here; the reading of a large NWB file is slow and could be improved.

## 4. Discussion

The checks proved useful in ways that differ from their purpose. The audit passed on every rendering reported here, so it brought no discovery; it only allows us to say that the rates on screen are those of the spikes. What taught us something was the practice around it: a criterion fixed beforehand turned a rate {{pd14_l23e_diff}} % too high into a failure to be explained, and a picture that showed almost nothing made us correct what we believed a network had learned.

**Limits.**

- We ran no study with readers. That the notation or the animation helps understanding is a hypothesis.
- The author of the software chose the three use cases. They show that the chain works on networks of different kinds, not that it suits any network.
- Large recurrent networks stay unreadable when all their projections are drawn. Leaving some out is a choice of the author of the picture; the program states it and does not judge it.
- The routes of narrative R4 are chosen by the author. Nothing measures that the activity follows them.
- The microcircuit was simulated with one network per main condition. Intervals over pulses do not cover the spread between networks.
- The third network uses made-up data and abstract time. The count of its first output spikes was decided after a picture had been seen.
- Training was repeated on one machine only.
- One person, working with an AI assistant (section 2.9), wrote the software and chose the criteria. No one outside the project has yet reproduced the results.

**Outlook.** The question that a rendering answers is a plug-in, so that others can be added without changing the core. Hardware cost and the comparison of one network across platforms are planned and not written.

## 5. Information Sharing Statement

- Software: Neurovisnn, version 0.1.0, MIT licence, Python 3.11 or later, Linux, Windows and macOS. Source: <https://github.com/AxelNoun/neurovisnn>. Archived version: doi:10.5281/zenodo.25842177.
- Networks: `references/shd`, `references/pd14` and `references/order` hold scripts, settings and results.
- Data: Spiking Heidelberg Digits, CC BY 4.0, from its authors. The recordings of section 3.4 are public; their addresses and licences are in `references/recordings` and `references/published`. The simulated spikes from which Figures 3 and 4 are drawn are deposited on Zenodo under CC BY 4.0 (doi:10.5281/zenodo.25827397).
- The results quoted in section 3 are inserted in this text from the result files by `python paper/build.py`.

## Statements and Declarations

- **Funding.** The author received no funding for this work.
- **Competing interests.** The author declares no competing interests.
- **Ethics approval.** Not applicable: the study uses simulations and recordings that others had already published.
- **Data and code availability.** See section 5.
- **Author contributions.** Axel Coiffard-Donaty is the only author.

## Figures

Figure 1 is the legend that the package draws, Figures 2 to 5 are stills of its videos. They are gathered by `paper/make_figures.py` and not retouched. The videos are written by the scripts named in the captions.

![Figure 1](figures/figure_1.png)

**Figure 1. Legend of the notation.** The first four rows follow Fig 8 of Senk et al. (2022). The fifth holds the elements added by Neurovisnn. Colour repeats what the shape and the tip already say. Drawn by `neurovisnn legend`.

![Figure 2](figures/figure_2.png)

**Figure 2. Training of the first network, seed 0 (narrative R5).** Still at the epoch whose weights were kept, the one of best validation accuracy. The fill of the hidden population is its mean rate, scaled to its maximum over the run. Left: accuracies; the training one is the running accuracy over the batches of an epoch. Right: share of the hidden units that fire below 20 Hz, and share of those that never fire. All but the training accuracy are measured on the validation recordings. Written by `references/shd/make_training_video.py`.

![Figure 3](figures/figure_3.png)

**Figure 3. Recurrence cut, then mean rate restored, seed 0 (narrative R3).** The same 20 test recordings, one per class, in the three panels. The rates are those of one bin of 10 ms, hence higher than the means over whole recordings given in the text; ± is the half width of the 95 % Student interval of the mean over the recordings. The beads show a proxy of the drive, not a current. The accuracies of the footer are those of this seed. Written by `references/shd/make_rescue_video.py`.

![Figure 4](figures/figure_4.png)

**Figure 4. Cortical microcircuit during a thalamic pulse at {{pd14_th}} Hz, the rate given in the article (narrative R1).** Still 7 ms after the onset, mean over {{pd14_pulses}} pulses given to one network. One frame per layer; the order of the frames is that of the layers and not a measured depth. Dashed lines are probabilistic connections. A short line that carries a name comes from the population of that name. The beads show the mean synaptic input of one target cell. Written by `references/pd14/draw_activity.py`.

![Figure 5](figures/figure_5.png)

**Figure 5. The two orders side by side, seed 0 (narrative R2).** The first 200 test recordings of each order. The time of the still was chosen after a first rendering had been seen (section 3.3). Time is abstract: one step is drawn as 1 ms, so a rate in hertz only means spikes per step. ± as in Figure 3, over the recordings. Written by `references/order/make_videos.py`.

## References

- Brochier, T., Zehl, L., Hao, Y., Duret, M., Sprenger, J., Denker, M., Grün, S., & Riehle, A. (2018). Massively parallel recordings in macaque motor cortex during an instructed delayed reach-to-grasp task. *Scientific Data*, *5*, 180055. https://doi.org/10.1038/sdata.2018.55
- Churchland, M., & Kaufman, M. (2022). MC_Maze_Small: macaque primary motor and dorsal premotor cortex spiking activity during delayed reaching. DANDI Archive, version 0.220113.0408. https://doi.org/10.48324/dandi.000140/0.220113.0408
- Cramer, B., Stradmann, Y., Schemmel, J., & Zenke, F. (2022). The Heidelberg spiking data sets for the systematic evaluation of spiking neural networks. *IEEE Transactions on Neural Networks and Learning Systems*, *33*(7), 2744–2757. https://doi.org/10.1109/TNNLS.2020.3044364
- Denker, M., Kern, M., Köhler, C., & Jos, H. A. (2026). Elephant (version 1.2.1). Zenodo. https://doi.org/10.5281/zenodo.1186602
- Economo, M. N., & Svoboda, K. (2022). Mouse anterior lateral motor cortex (ALM) in delay response task. DANDI Archive, version 0.220126.1855. https://doi.org/10.48324/dandi.000006/0.220126.1855
- Elbez, H., Benhaoua, M. K., Devienne, P., & Boulet, P. (2021). VS2N: interactive dynamic visualization and analysis tool for spiking neural networks. *2021 International Conference on Content-Based Multimedia Indexing (CBMI)*, 1–6. https://doi.org/10.1109/CBMI50038.2021.9461916
- Garcia, S., Guarino, D., Jaillet, F., Jennings, T., Pröpper, R., Rautenberg, P. L., Rodgers, C. C., Sobolev, A., Wachtler, T., Yger, P., & Davison, A. P. (2014). Neo: an object model for handling electrophysiology data in multiple formats. *Frontiers in Neuroinformatics*, *8*, 10. https://doi.org/10.3389/fninf.2014.00010
- Gewaltig, M.-O., & Diesmann, M. (2007). NEST (NEural Simulation Tool). *Scholarpedia*, *2*(4), 1430. https://doi.org/10.4249/scholarpedia.1430
- Jurj, S. L., Nouri, S. B., & Strutwolf, J. (2024). SNNtrainer3D: training spiking neural networks using a user-friendly application with 3D architecture visualization capabilities. *Applied Sciences*, *14*(13), 5752. https://doi.org/10.3390/app14135752
- Köhler, C. A., Ulianych, D., Grün, S., Decker, S., & Denker, M. (2024). Facilitating the sharing of electrophysiology data analysis results through in-depth provenance capture. *eNeuro*, *11*(6), ENEURO.0476-23.2024. https://doi.org/10.1523/ENEURO.0476-23.2024
- Kriegeskorte, N., Simmons, W. K., Bellgowan, P. S. F., & Baker, C. I. (2009). Circular analysis in systems neuroscience: the dangers of double dipping. *Nature Neuroscience*, *12*(5), 535–540. https://doi.org/10.1038/nn.2303
- Lindqvist, B. A., & Podobas, A. (2024). Fast algorithms for spiking neural network simulation with FPGAs. arXiv. https://doi.org/10.48550/arXiv.2405.02019
- Neftci, E. O., Mostafa, H., & Zenke, F. (2019). Surrogate gradient learning in spiking neural networks: bringing the power of gradient-based optimization to spiking neural networks. *IEEE Signal Processing Magazine*, *36*(6), 51–63. https://doi.org/10.1109/MSP.2019.2931595
- Nordlie, E., Gewaltig, M.-O., & Plesser, H. E. (2009). Towards reproducible descriptions of neuronal network models. *PLoS Computational Biology*, *5*(8), e1000456. https://doi.org/10.1371/journal.pcbi.1000456
- Nowke, C., Zielasko, D., Weyers, B., Peyser, A., Hentschel, B., & Kuhlen, T. W. (2015). Integrating visualizations into modeling NEST simulations. *Frontiers in Neuroinformatics*, *9*, 29. https://doi.org/10.3389/fninf.2015.00029
- Pedersen, J. E., Abreu, S., Jobst, M., Lenz, G., Fra, V., Bauer, F. C., Muir, D. R., Zhou, P., Vogginger, B., Heckel, K., Urgese, G., Shankar, S., Stewart, T. C., Sheik, S., & Eshraghian, J. K. (2024). Neuromorphic intermediate representation: a unified instruction set for interoperable brain-inspired computing. *Nature Communications*, *15*, 8122. https://doi.org/10.1038/s41467-024-52259-9
- Potjans, T. C., & Diesmann, M. (2014). The cell-type specific cortical microcircuit: relating structure and activity in a full-scale spiking network model. *Cerebral Cortex*, *24*(3), 785–806. https://doi.org/10.1093/cercor/bhs358
- Quintana, A., Cantarelli, M., Marin, B., Silver, R. A., & Gleeson, P. (2015). Visualizing, editing and simulating neuronal models with the Open Source Brain 3D explorer. *BMC Neuroscience*, *16*(S1), P82. https://doi.org/10.1186/1471-2202-16-S1-P82
- Riehle, A., Grün, S., Diesmann, M., & Aertsen, A. (1997). Spike synchronization and rate modulation differentially involved in motor cortical function. *Science*, *278*(5345), 1950–1953. https://doi.org/10.1126/science.278.5345.1950
- Rübel, O., Tritt, A., Ly, R., Dichter, B. K., Ghosh, S., Niu, L., Baker, P., Soltesz, I., Ng, L., Svoboda, K., Frank, L., & Bouchard, K. E. (2022). The Neurodata Without Borders ecosystem for neurophysiological data science. *eLife*, *11*, e78362. https://doi.org/10.7554/eLife.78362
- Senk, J., Carde, C., Hagen, E., Kuhlen, T. W., Diesmann, M., & Weyers, B. (2018). VIOLA: a multi-purpose and web-based visualization tool for neuronal-network simulation output. *Frontiers in Neuroinformatics*, *12*, 75. https://doi.org/10.3389/fninf.2018.00075
- Senk, J., Kriener, B., Djurfeldt, M., Voges, N., Jiang, H.-J., Schüttler, L., Gramelsberger, G., Diesmann, M., Plesser, H. E., & van Albada, S. J. (2022). Connectivity concepts in neuronal network modeling. *PLoS Computational Biology*, *18*(9), e1010086. https://doi.org/10.1371/journal.pcbi.1010086
- Spreizer, S., Senk, J., Rotter, S., Diesmann, M., & Weyers, B. (2021). NEST Desktop, an educational application for neuroscience. *eNeuro*, *8*(6), ENEURO.0274-21.2021. https://doi.org/10.1523/ENEURO.0274-21.2021
- Tetzlaff, T., Graber, S., Mitchell, J., Peraza Coppola, G., Senk, J., & Terhorst, D. (2026). microcircuit-PD14-model reference data. Zenodo. https://doi.org/10.5281/zenodo.18957278
- Zheng, J., Schjetnan, A. G. P., Yebra, M., Gomes, B. A., Mosher, C. P., Kalia, S. K., Valiante, T. A., Mamelak, A. N., Kreiman, G., & Rutishauser, U. (2022). Neurons detect cognitive boundaries to structure episodic memories in humans. *Nature Neuroscience*, *25*(3), 358–368. https://doi.org/10.1038/s41593-022-01020-w
