# Published recordings: trial of the Neo and NWB adapters

Three public data sets, all under CC BY 4.0, read by `neurovisnn.io.neo_adapter` and `neurovisnn.io.nwb_adapter`, then by a second reading that does not use the adapters. Two others, under the same licence, serve only to validate the rule of [the last section](#interruptions-of-the-recording). The data are not committed.

| Data set | Why this one | File(s) |
|---|---|---|
| MC_Maze_Small, [dandiset 000140](https://doi.org/10.48324/dandi.000140/0.220113.0408), part of the Neural Latents Benchmark; task of Churchland et al. (2010), [doi:10.1016/j.neuron.2010.09.015](https://doi.org/10.1016/j.neuron.2010.09.015) | macaque, trials aligned on the movement, and the intervals during which each unit was observed (`obs_intervals`) | the 2 NWB files |
| Mouse ALM, [dandiset 000006](https://doi.org/10.48324/dandi.000006/0.220126.1855); Economo et al. (2018), [doi:10.1038/s41586-018-0642-9](https://doi.org/10.1038/s41586-018-0642-9) | a cell type per unit, files written with another version of the format (2.0.2) | the 53 NWB files |
| Reach-to-grasp, [INT/multielectrode_grasp](https://gin.g-node.org/INT/multielectrode_grasp); Brochier et al. (2018), [doi:10.1038/sdata.2018.55](https://doi.org/10.1038/sdata.2018.55) | macaque, published as a data descriptor, read by Neo from the file of the acquisition system | `i140703-001-03.nev` |

## Run

```bash
pip install -e ".[nir,formats]"
python references/recordings/fetch_recordings.py    # 404 MB, SHA-256 checked
python references/recordings/check_adapters.py      # writes results/check.json
```

DANDI publishes the SHA-256 of its files. The other repository (GIN) records the size and the MD5 of `i140703-001-03.nev` in its git-annex key, `MD5-s168323228--2c19fedac036b789e3a1192541a6f338`. The copy used here has both, and the script holds its SHA-256.

## Result (16 December 2026, 1 ms steps)

| Recording | Trials x steps x units | Cells with a spike | Cells that differ |
|---|---|---|---|
| 000140, train | 100 x 700 x 142 | 41,347 | 0 |
| 000140, test | 100 x 700 x 107 | 32,897 | 0 |
| 000006, 53 sessions | 1,149 units, 2,000 steps | 5,355,387 | 0 |
| i140703, sorted units | 162 x 2000 x 175 | 494,880 | 0 |

This checks that the cells are the spikes of the file, in the right trial, step, unit and population. It says nothing on the neuroscience, and no video was made from these recordings.

## What the trial changed and what it found

- In 000140 the area of a unit is not in the units table but in the electrodes it points to. The adapter could not read it; it now accepts `population="electrodes.<column>"`.
- In 000006 the events of a trial (`cue_start_time` and others) are smaller than its `start_time` in the 53 sessions: they are on another clock. The adapter cut the windows elsewhere in the session without a word. It now refuses an event outside its own trial.
- The clocks of 000006 are explained by the [code that exported the files](https://github.com/datajoint-company/DJ-NWB-Economo-2018) and by the original data ([doi:10.25378/janelia.7007846](https://doi.org/10.25378/janelia.7007846)), checked with `check_alm_clock.py`:
  - the events are relative to the start of their trial. The export adds `start_time` to them since 6 December 2019; the 53 files date from 7 October 2019;
  - the spikes are on the clock of the session: in the 1,149 units they are `start_time` + cue + the original time, which is relative to the go cue;
  - except in about the first ten and the last ten trials of each unit, 7.5 % of the spikes of the original data. The MATLAB code of the authors leaves these trials out of its alignment, and their spikes are 2.70 s late. This is why no session has a spike in the first 5.6 s after its first trial start. The authors leave these trials empty in their own averages;
  - the delay is also visible in the activity itself, without the recording window or the code of the authors: the firing rates of the units in these trials look most like those of the other trials when shifted by 2.70 s, in the 31 sessions that have enough units and trials (50 ms steps, delays from 0 to 4 s; median correlation 0.79, against -0.18 without a shift);
  - five units of the original data have no spike in an aligned trial by this rule. Three fired in the first ten trials only (18, 1 and 553 spikes), and their averages are empty. Two fired in trials 258 to 270 only, around the end of the aligned range: the averages of the authors hold two or three of their trials, so the rule is off by a few trials for them.

  To draw these files around the cue: add `start_time` to the events, and drop the first ten and the last ten trials of each unit. The adapter does neither by itself.
- In 000140 every unit points to an electrode of the PMd group, although the title of the data set names M1 as well.
- In i140703 the last trial starts less than 2 s before the end of the recording. The Neo adapter refuses segments of unequal length; the script leaves this trial out and counts it.

## Interruptions of the recording

When a file has no `obs_intervals`, the NWB adapter warns about windows that cover a time when no unit of the file fires: before the first spike, after the last one, or, from 10 units on, a silence too long for the rate of the file. `python references/recordings/check_silences.py` measures the last rule on these files and on the one of `../published/`.

- 000140 tells when its units were observed. Without reading that column, the rule finds 99 of 99 holes in the test file and 82 of 99 in the training file; the 17 others last 14 to 34 ms. It reports no silence that is not a hole.
- 000006 tells nothing. Of its 53 files, 19 have at least 10 units, and each holds 107 to 185 such silences, up to 107 s. Nothing in the files says which ones are interruptions.
- The file of 000207 (14 units) holds none.

The two constants of the rule (10 units, 0.01 silence expected) were set after these files were read: so far this describes the rule.

It was then validated on two data sets of other laboratories, chosen for their `obs_intervals` and their size before any of their spikes was read, with the constants unchanged: MC_RTT ([dandiset 000129](https://doi.org/10.48324/dandi.000129/0.241017.1444)) and DMFC_RSG ([dandiset 000130](https://doi.org/10.48324/dandi.000130/0.241017.1448)), both prepared for the Neural Latents Benchmark like 000140.

| File | Known holes | Found | Silences that are no hole |
|---|---|---|---|
| 000129, test | 271 | 271 | 2 (45 ms) |
| 000129, train | 3 | 3 | 4 (33 to 42 ms) |
| 000130, test | 282 | 282 | 3 (63 to 70 ms) |
| 000130, train | 5 | 5 | 33 (54 to 110 ms) |

- All 561 holes are found, but they last 72 to 138 ms, and 40 to 130 units are recorded: this says nothing of shorter holes or of sparser files.
- 42 silences are rests of units that were observed. In 000130, 32 of the 33 fall within 140 s near the end of the session. The rule supposes a constant rate and independent spikes, which real units do not respect.
- A warning is therefore a reason to look at the file, not a proof that the recording had stopped. This is why the adapter warns and does not refuse. The constants were not adjusted to these results.

What the spikes cannot tell is said at each reading of a file without `obs_intervals`: the shortest interruption that would be noticed (34 to 60 ms in the six files of 000129, 000130 and 000140 when the column is removed), or, below 10 units, that none would be (34 of the 53 files of 000006). If you know when the units were recorded, give it to `recording_from_nwb` with `observed`: on copies of these six files without the column, `observed` gave the same cells and the same refusals as the column itself (`python references/recordings/check_observed.py`). A window that meets `/intervals/invalid_times`, the standard table of what the authors leave out of analysis, is refused; none of the files tried here has this table.
