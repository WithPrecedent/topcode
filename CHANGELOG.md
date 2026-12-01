# Changelog

All notable changes to this project will be documented in this file.

<!-- insertion marker -->

## 0.0.1

* Added `ColumnHeights`, which turns columns of every type (numeric, boolean, datetime, timedelta, and categorical or text, by the share of training rows with each value or by any `pre_encoder` such as one from category_encoders) into heights on a common scale
* Added `Scaffold`, which places the columns in the plane by how strongly they are associated (classical multidimensional scaling of `1 - |Spearman correlation|`) and joins them into triangles, so that each row lifts it into its own surface
* Added `TopologicalTraitsEncoder` (persistent homology from gudhi, Betti numbers, and the Euler characteristic curve), `GaussBonnetEncoder` (Gaussian and mean curvature), `DimensionStrataEncoder` (strata by local dimension), `MorseSmaleEncoder` (critical points and Morse-Smale cells), `SpectralEncoder` (graph Fourier coefficients on the scaffold), and `TopologyEncoder` (any of them on one shared scaffold)
* Made every encoder a scikit-learn transformer that keeps `pandas` indexes and column names, passes other columns through (as category_encoders does), and encodes pieces of rows at once with `n_jobs`
* Added a predictive benchmark ("scripts/predictive_benchmark.py") that cross-validates models on the original, topological, and combined features of scikit-learn's datasets, and a report of its results ("docs/benchmarks.md")
* Dropped Python 3.15 from the classifiers and the `ci` Action because gudhi has no wheels for it yet
* Added `per_column` to `TopologicalTraitsEncoder` (the lifetime of the basin and the peak born at each column) and `MorseSmaleEncoder` (whether each column is a peak or pit, its saddle multiplicity, and its amplitude)
* Added `target_weight` to every encoder and to `Scaffold.from_heights`, which places columns partly by how much each says about the label (mutual information)
* Added `max_mode_share` to every encoder, which drops features whose most common value is shared by too many training rows
* Added `LayoutEnsembleEncoder`, which averages an encoder's features over several jittered layouts of the columns
* Added `ShapeNeighborsEncoder`, which compares each row's shape with the nearest training shapes and, given a label, with their labels (leaving each training row out of its own neighbors in `fit_transform`)
* Fixed `MorseSmaleEncoder` stopping a vertex's path when a neighbor placed at the same spot had the same height (a division of 0 by 0)
* Added the new options and two generated datasets whose columns have places (signals and images) to the predictive benchmark, and rewrote its report
* Made `ShapeNeighborsEncoder` find the same distances whether rows are encoded together or apart (by searching with a ball tree)
