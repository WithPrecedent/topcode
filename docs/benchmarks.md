# Predictive Benchmarks

Do `topcode`'s features help models predict? This page compares models
trained on a dataset's own features, on its topological features, and on
both. It uses every dataset that ships with scikit-learn, one that
scikit-learn generates, and two generated for this benchmark whose columns
have real places (signals and images).

## Verdict

* **On ordinary tabular data, `topcode` still does not help.** The new
  options (features of each column, placing columns by the label,
  averaging over layouts, comparing with neighbors, and tuning) left the
  verdict where it was. Added to the original features, each feature set
  was significantly better on at most 1 of the 12 dataset and model pairs,
  and significantly worse on 1 or 2, with a median change of about 0.
* **When the columns have real places and the label depends on shape,
  `topcode` helps a lot.** Telling signals apart by how many bumps they
  have, logistic regression went from 0.627 to 0.826 accuracy with the
  topological features on the signals' own time axis, and gradient
  boosting from 0.711 to 0.836. The topological features alone, with no
  original features, scored 0.814.
* **The known layout mattered more than any of the new options.** Without
  it, the best new options roughly doubled what plain `topcode` added on
  the signals (from +0.055 to +0.098 for logistic regression with the
  label-guided layout, and from +0.005 to +0.062 for boosting with the
  layout ensemble), but stayed well below the known layout's gains.
* **Not every shape is easy.** On noisy 9 by 9 images of a disk, a ring,
  or two disks, the topological features did not help, and alone they were
  far worse than the pixels (0.716 against 0.916 with logistic
  regression). Pixel noise makes many short-lived features that swamp the
  one ring or second disk, and `min_persistence` was left at 0.

## The new options

On the two generated datasets (4 dataset and model pairs), with the
learned layout unless noted, added to the original features:

| feature set | better | worse | mean change |
| --- | --- | --- | --- |
| topology (as before) | 1 | 0 | +0.014 |
| topology (per column) | 1 | 0 | +0.021 |
| topology (target layout) | 2 | 0 | +0.034 |
| topology (layout ensemble) | 2 | 0 | +0.035 |
| topology (tuned) | 2 | 0 | +0.026 |
| neighbors | 1 | 0 | +0.023 |
| topology (known layout) | 2 | 1 | +0.066 |
| topology (per column, known layout) | 2 | 0 | +0.072 |

"Better" and "worse" count significant differences from the original
features (p < 0.05). On the six tabular datasets (12 pairs), every one of
these sets had 0 or 1 significantly better and 0 to 2 significantly worse.

What each option did:

* **Per-column features** (`per_column` on every method) did a little
  better than the summaries alone. On the signals, they raised boosting
  from 0.716 to 0.760.
* **Placing columns by the label** (`target_weight = 0.5`) and
  **averaging over 5 layouts** (`LayoutEnsembleEncoder`) were the best of
  the options that need no known layout. Both helped most on the signals,
  where the learned layout does not know the order of the times.
* **Tuning `relief` and `scale`** by inner cross-validation was no better
  than the defaults and cost about 30 to 90 times as much as the
  per-column encoder.
* **Neighbor comparisons** (`ShapeNeighborsEncoder`) added little to the
  original features. Alone, they were worse than the per-column features
  they were computed from.
* **Dropping features that hardly vary** (`max_mode_share = 0.99`) was
  used by every per-column set to remove counts that never change on small
  surfaces. The benchmark did not compare it with keeping them.

On Friedman's first problem, the options raised ridge regression's gain
from +0.058 to +0.073 R² (with the label-guided layout or the layout
ensemble). That is still far below plain spline features (0.896 against
0.818).

## Setup

| | |
| --- | --- |
| Tabular datasets | iris, wine, breast cancer, and digits (classification); diabetes and Friedman #1 (1,000 rows, 10 features, noise 1.0) (regression) |
| Generated datasets | **Bump signals**: 900 signals of 32 times, labeled by their number of bumps (1, 2, or 3), with random bump heights, widths, and places (at least 7 times apart), a random offset and slope, and noise. **Shape images**: 600 images of 9 by 9 pixels of one disk, one ring, or two smaller disks, of random sizes and places, at a random brightness, with noise (standard deviation 0.35). |
| Models | Logistic regression or ridge regression (on standardized features), and histogram gradient boosting |
| Validation | 5-fold cross-validation repeated twice (10 folds), stratified for classification, with the same folds for every model and feature set |
| Topology | `TopologyEncoder`, fitted on the training rows of each fold only. "topology" has every method with default parameters and the curvature at each column. "per column" has every method's per-column features and `max_mode_share = 0.99`. |
| Known layouts | The digits' and images' pixel grids, and the signals' times in a zigzag strip (so each time is joined to the two before and after it) |
| Tuning | `relief` in (0.5, 1, 2) and `scale` in ("standard", "rank"), chosen by 3-fold cross-validation within each training fold |
| Test | Corrected resampled t-test (Nadeau and Bengio, 2003) of the paired difference from "original" over the 10 folds; * marks p < 0.05 |

The datasets that scikit-learn downloads (such as California housing) were
not used.

## Results

Each cell is the mean over the 10 folds, with the mean difference from
"original" in parentheses (positive is better). The main metric is accuracy
for classification and R² for regression. Every set here includes the
original features except the last column.

| dataset | model | original | + topology | + per column | + target layout | + layout ensemble | + neighbors | + tuned | + per column, known layout | per column, known layout alone |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| iris | logistic | 0.957 | 0.960 (+0.003) | 0.950 (-0.007) | 0.957 (+0.000) | 0.963 (+0.007) | 0.963 (+0.007) | 0.943 (-0.013) | | |
| iris | boosting | 0.950 | 0.950 (+0.000) | 0.953 (+0.003) | 0.950 (+0.000) | 0.950 (+0.000) | 0.937 (-0.013) | 0.950 (+0.000) | | |
| wine | logistic | 0.983 | 0.986 (+0.003) | 0.983 (-0.000) | 0.983 (+0.000) | 0.992 (+0.008) | 0.994 (+0.011) | 0.986 (+0.003) | | |
| wine | boosting | 0.977 | 0.977 (+0.000) | 0.977 (+0.000) | 0.980 (+0.003) | 0.986 (+0.008) | 0.983 (+0.006) | 0.986 (+0.008) | | |
| breast cancer | logistic | 0.975 | 0.966 (-0.010) | 0.966 (-0.010) | 0.960 (-0.015) | 0.966 (-0.010) | 0.977 (+0.002) | 0.967 (-0.009) | | |
| breast cancer | boosting | 0.968 | 0.970 (+0.002) | 0.969 (+0.001) | 0.971 (+0.003) | 0.968 (-0.000) | 0.972 (+0.004) | 0.962 (-0.006) | | |
| digits | logistic | 0.969 | 0.961 (-0.008) | 0.961 (-0.008) | 0.966 (-0.003) | 0.965 (-0.004) | 0.973 (+0.004) | 0.965 (-0.004) | 0.963 (-0.006) | 0.945 (-0.024*) |
| digits | boosting | 0.971 | 0.967 (-0.004) | 0.971 (-0.001) | 0.971 (-0.001) | 0.969 (-0.002) | 0.967 (-0.005) | 0.968 (-0.003) | 0.968 (-0.003) | 0.951 (-0.021*) |
| diabetes | ridge | 0.488 | 0.459 (-0.029*) | 0.454 (-0.034) | 0.472 (-0.016) | 0.465 (-0.023) | 0.479 (-0.009) | 0.446 (-0.042) | | |
| diabetes | boosting | 0.392 | 0.379 (-0.013) | 0.393 (+0.001) | 0.394 (+0.002) | 0.417 (+0.026) | 0.400 (+0.008) | 0.394 (+0.002) | | |
| friedman1 | ridge | 0.745 | 0.803 (+0.058*) | 0.814 (+0.069*) | 0.818 (+0.073*) | 0.818 (+0.073*) | 0.760 (+0.015) | 0.816 (+0.071*) | | |
| friedman1 | boosting | 0.916 | 0.895 (-0.021*) | 0.891 (-0.024*) | 0.889 (-0.027*) | 0.891 (-0.025*) | 0.900 (-0.015*) | 0.891 (-0.025*) | | |
| bump signals | logistic | 0.627 | 0.682 (+0.055*) | 0.677 (+0.051) | 0.725 (+0.098*) | 0.704 (+0.078*) | 0.717 (+0.090*) | 0.691 (+0.064*) | 0.813 (+0.186*) | 0.801 (+0.174*) |
| bump signals | boosting | 0.711 | 0.716 (+0.005) | 0.760 (+0.049*) | 0.764 (+0.053*) | 0.773 (+0.062*) | 0.717 (+0.007) | 0.760 (+0.049*) | 0.836 (+0.125*) | 0.836 (+0.125*) |
| shape images | logistic | 0.916 | 0.924 (+0.008) | 0.917 (+0.001) | 0.919 (+0.003) | 0.927 (+0.012) | 0.915 (-0.001) | 0.919 (+0.003) | 0.911 (-0.005) | 0.818 (-0.098*) |
| shape images | boosting | 0.958 | 0.943 (-0.014) | 0.939 (-0.018) | 0.940 (-0.018) | 0.944 (-0.013) | 0.953 (-0.004) | 0.946 (-0.012) | 0.941 (-0.017) | 0.782 (-0.175*) |

With the summary features on the known layout (instead of per-column
ones), the bump signals reached 0.826 (+0.199*) with logistic regression
and 0.797 (+0.086*) with boosting. Every feature set, including each group
alone, is in "benchmarks/tables.md".

## Cost

Mean seconds to fit the encoder and encode a fold's rows (one core):

| dataset | topology | per column | layout ensemble | neighbors | tuned (per model) |
| --- | --- | --- | --- | --- | --- |
| iris | 0.1 | 0.1 | 0.4 | 0.1 | 3.3 |
| breast cancer | 0.4 | 0.8 | 3.8 | 0.8 | 22.6 |
| digits | 2.2 | 4.2 | 20.8 | 4.3 | 374.2 |
| bump signals | 0.6 | 1.0 | 5.0 | 1.1 | 64.7 |
| shape images | 0.9 | 1.5 | 7.4 | 1.5 | 91.3 |

The whole benchmark (3,760 model fits) took 55 minutes with 6 parallel
jobs.

## Caveats

* The two generated datasets were made for this benchmark, so that the
  label depends on shape. They show what `topcode` can do when that is
  true, not how often it is true of real data. The images' noise was raised
  from 0.15 to 0.35 after a first trial, because the pixels alone already
  scored 0.993 with boosting.
* Most tabular baselines are near their ceiling (above 0.95 accuracy),
  which leaves little room to improve.
* "Best" options were judged on 4 dataset and model pairs, so their order
  is not certain.
* With 10 folds, the tests can detect only fairly large differences.
* A few encodings (56 of thousands) hit a division of 0 by 0 in
  `MorseSmaleEncoder` when two columns were placed at the same spot, which
  was fixed after the run. It affected only the Morse-Smale cells of those
  rows.

## Reproducing

```sh
uv run python scripts/predictive_benchmark.py --output benchmarks
```

This writes the score of every fold (`fold_scores.csv`), the summary
(`summary.csv`), and the tables of every feature set (`tables.md`) to
"benchmarks".
