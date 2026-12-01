# Predictive Benchmarks

Do `topcode`'s features help models predict? This page compares models
trained on a dataset's own features, on its topological features, and on
both, for every dataset that ships with scikit-learn plus one that
scikit-learn generates.

## Verdict

On these datasets, **`topcode` did not improve prediction in any way that
matters.**

* **Topological features alone were always worse** than the original
  features. They were significantly worse in 38 of the 50 classification
  comparisons and 19 of the 24 regression comparisons, and never
  significantly better.
* **Adding topological features to the original ones was neutral.** The
  median change was 0.000 in accuracy and -0.003 in R². In 74
  combined comparisons on the main metrics, 2 were significantly better
  and 6 significantly worse.
* **The one real gain was a linear model on a nonlinear problem.** On
  Friedman's first problem, ridge regression improved from R² 0.745 to
  0.803 with the topological features (p < 0.001), mostly from the
  curvature group. But plain spline or quadratic features take the same
  ridge model to 0.896, and gradient boosting on the original features
  reaches 0.916. So the topological features worked as a weak nonlinear
  expansion, not as new information.
* **Layout matters, which points to where `topcode` might help.** On the
  digits, placing the pixels on their own 8 by 8 grid beat the learned
  scaffold (logistic accuracy 0.908 against 0.891 from topology alone).
  These datasets are tabular, and their columns have no natural
  arrangement. That is the hardest case for a method built on the shape of
  a row. Data whose columns have real geometry (images, spectra, sensor
  grids, and time series) is the better test.

## Setup

| | |
| --- | --- |
| Datasets | iris, wine, breast cancer, and digits (classification); diabetes and Friedman #1 (1,000 rows, 10 features, noise 1.0) (regression) |
| Models | Logistic regression or ridge regression (on standardized features), and histogram gradient boosting |
| Validation | 5-fold cross-validation repeated twice (10 folds), stratified for classification, with the same folds for every model and feature set |
| Topology | `TopologyEncoder` with every method and default parameters, with per-column curvature, fitted on the training rows of each fold only |
| Feature sets | original; topology; original + topology; each group (traits, curvature, strata, morse, spectral) alone and with the original features; and, for digits, topology on the pixel grid (`layout`) |
| Test | Corrected resampled t-test (Nadeau and Bengio, 2003) of the paired difference from "original" over the 10 folds; * marks p < 0.05 |

The datasets that scikit-learn downloads (such as California housing) were
not used.

## Results

Each cell is the mean over the 10 folds, with the mean difference from
"original" in parentheses (positive is better). The main metric is accuracy
for classification and R² for regression.

| dataset | model | metric | original | topology | original + topology | best original + group | topology (grid) | original + topology (grid) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| iris | logistic | accuracy | 0.957 | 0.943 (-0.013) | 0.960 (+0.003) | 0.967 (+0.010) curvature | | |
| iris | boosting | accuracy | 0.950 | 0.930 (-0.020) | 0.950 (+0.000) | 0.953 (+0.003) curvature | | |
| wine | logistic | accuracy | 0.983 | 0.975 (-0.008) | 0.986 (+0.003) | 1.000 (+0.017) curvature | | |
| wine | boosting | accuracy | 0.977 | 0.966 (-0.011) | 0.977 (+0.000) | 0.980 (+0.003) curvature | | |
| breast cancer | logistic | accuracy | 0.975 | 0.956 (-0.019) | 0.966 (-0.010) | 0.976 (+0.001) strata | | |
| breast cancer | boosting | accuracy | 0.968 | 0.955 (-0.013) | 0.970 (+0.002) | 0.971 (+0.003) morse | | |
| digits | logistic | accuracy | 0.969 | 0.891 (-0.078*) | 0.961 (-0.008) | 0.970 (+0.001) spectral | 0.908 (-0.061*) | 0.971 (+0.002) |
| digits | boosting | accuracy | 0.971 | 0.920 (-0.051*) | 0.967 (-0.004) | 0.972 (+0.000) strata | 0.922 (-0.049*) | 0.965 (-0.006*) |
| diabetes | ridge | R² | 0.488 | 0.443 (-0.045*) | 0.459 (-0.029*) | 0.490 (+0.002) spectral | | |
| diabetes | boosting | R² | 0.392 | 0.368 (-0.024) | 0.379 (-0.013) | 0.399 (+0.007) strata | | |
| friedman1 | ridge | R² | 0.745 | 0.694 (-0.051) | 0.803 (+0.058*) | 0.796 (+0.051*) curvature | | |
| friedman1 | boosting | R² | 0.916 | 0.696 (-0.220*) | 0.895 (-0.021*) | 0.913 (-0.002) strata | | |

"Best original + group" is the best of five groups, chosen after the fact,
so its gains are biased upward.

### Every comparison

Counts of feature sets that were significantly better or worse than
"original" (p < 0.05), over every dataset and model:

| feature sets | metric | comparisons | better | worse | median change |
| --- | --- | --- | --- | --- | --- |
| topology or a group alone | accuracy | 50 | 0 | 38 | -0.212 |
| topology or a group alone | ROC AUC | 50 | 0 | 39 | -0.100 |
| topology or a group alone | R² | 24 | 0 | 19 | -0.418 |
| original + topology or a group | accuracy | 50 | 0 | 1 | 0.000 |
| original + topology or a group | ROC AUC | 50 | 0 | 1 | -0.000 |
| original + topology or a group | log loss | 50 | 2 | 1 | -0.003 |
| original + topology or a group | R² | 24 | 2 | 5 | -0.003 |

### The groups alone

Among the groups, the spectral and curvature features carried the most
signal, and the strata and Morse-Smale features the least:

* **Spectral features** came closest to the original features (for
  example, 0.960 against 0.957 on iris, and 0.483 against 0.488 on
  diabetes). The leading coefficients are a linear rotation of the
  standardized inputs, so with few columns they nearly repeat them.
* **Curvature with per-column angle defects** was the strongest truly
  nonlinear group (0.902 accuracy on digits with boosting).
* **Persistent homology (traits)** carried moderate signal (0.60 to 0.79
  accuracy), consistent with summary statistics that discard which columns
  were high or low.
* **Strata and Morse-Smale features** were near chance on most datasets.
  With 4 to 30 columns, each row's surface has only a few critical points
  and neighborhoods, so these counts vary little.

## Cost

Encoding with every method took at most 0.3 seconds a fold for the smaller
datasets and 1.6 seconds for the digits (both layouts). The whole benchmark
(1,600 model fits) took 2.7 minutes with 6 parallel jobs.

## Caveats

* Most baselines are near their ceiling (above 0.95 accuracy), which leaves
  little room to improve.
* Every `topcode` parameter was left at its default. `relief`, `scale`,
  `association`, and the per-method settings were not tuned.
* With 10 folds, the tests can detect only fairly large differences.

## Reproducing

```sh
uv run python scripts/predictive_benchmark.py --output benchmarks
```

This writes the score of every fold (`fold_scores.csv`), the summary
(`summary.csv`), and the tables of every feature set (`tables.md`) to
"benchmarks".
