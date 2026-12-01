# topcode

| | |
| --- | --- |
| Version | [![PyPI Latest Release](https://img.shields.io/pypi/v/topcode.svg?style=for-the-badge&color=cornflowerblue&label=PyPI&logo=PyPI&logoColor=yellow)](https://pypi.org/project/topcode/) [![GitHub Latest Release](https://img.shields.io/github/v/tag/WithPrecedent/topcode?style=for-the-badge&color=forestgreen&label=GitHub&logo=github)](https://github.com/WithPrecedent/topcode/releases) |
| Status | [![Build Status](https://img.shields.io/github/actions/workflow/status/WithPrecedent/topcode/ci.yml?style=for-the-badge&branch=main&color=cadetblue&label=Tests&logo=pytest)](https://github.com/WithPrecedent/topcode/actions/workflows/ci.yml?query=branch%3Amain) [![Code Coverage](https://img.shields.io/codecov/c/github/WithPrecedent/topcode?style=for-the-badge&color=cadetblue&label=Coverage&logo=codecov)](https://app.codecov.io/gh/WithPrecedent/topcode) [![Development Status](https://img.shields.io/badge/Development-Active-seagreen?style=for-the-badge&logo=git)](https://www.repostatus.org/#active) [![Project Stability](https://img.shields.io/pypi/status/topcode?style=for-the-badge&logo=pypi&label=Stability&logoColor=yellow)](https://pypi.org/project/topcode/) |
| Documentation | [![Hosted By](https://img.shields.io/badge/Hosted_by-Github_Pages-blue?style=for-the-badge&color=forestgreen&logo=github)](https://WithPrecedent.github.io/topcode) |
| Tools | [![Documentation](https://img.shields.io/badge/MkDocs-magenta?style=for-the-badge&color=deepskyblue&logo=markdown&labelColor=gray)](https://squidfunk.github.io/mkdocs-material/) [![Linter](https://img.shields.io/endpoint?style=for-the-badge&url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![Type Checker](https://img.shields.io/badge/mypy-steelblue?style=for-the-badge&logo=python&logoColor=white&labelColor=gray)](https://mypy-lang.org/) [![Dependency Manager](https://img.shields.io/badge/uv-mediumpurple?style=for-the-badge&logo=uv&labelColor=gray)](https://docs.astral.sh/uv/) [![Pre-commit](https://img.shields.io/badge/pre--commit-darkolivegreen?style=for-the-badge&logo=pre-commit&logoColor=white&labelColor=gray)](https://pre-commit.com/) [![CI](https://img.shields.io/badge/GitHub_Actions-forestgreen?style=for-the-badge&logo=githubactions&labelColor=gray&logoColor=white)](https://github.com/features/actions) [![Editor Settings](https://img.shields.io/badge/Editor_Config-paleturquoise?style=for-the-badge&logo=editorconfig&labelColor=gray)](https://editorconfig.org/) [![Repository Template](https://img.shields.io/badge/snickerdoodle-bisque?style=for-the-badge&logo=cookiecutter&labelColor=gray)](https://www.github.com/WithPrecedent/snickerdoodle) [![Dependency Maintainer](https://img.shields.io/badge/dependabot-forestgreen?style=for-the-badge&logo=dependabot&logoColor=white&labelColor=gray)](https://github.com/dependabot) |
| Compatibility | [![Compatible Python Versions](https://img.shields.io/pypi/pyversions/topcode?style=for-the-badge&color=cornflowerblue&label=Python&logo=python&logoColor=yellow)](https://pypi.org/project/topcode/) [![Linux](https://img.shields.io/badge/Linux-lightseagreen?style=for-the-badge&logo=linux&labelColor=gray&logoColor=white)](https://www.linux.org/) [![MacOS](https://img.shields.io/badge/MacOS-antiquewhite?style=for-the-badge&logo=apple&labelColor=gray)](https://www.apple.com/macos/) [![Windows](https://img.shields.io/badge/Windows-blue?style=for-the-badge)](https://www.microsoft.com/en-us/windows?r=1) |
| Stats | [![PyPI Download Rate (per month)](https://img.shields.io/pypi/dm/topcode?style=for-the-badge&color=cornflowerblue&label=Downloads%20💾&logo=pypi&logoColor=yellow)](https://pypi.org/project/topcode/) [![GitHub Stars](https://img.shields.io/github/stars/WithPrecedent/topcode?style=for-the-badge&color=forestgreen&label=Stars%20⭐&logo=github)](https://github.com/WithPrecedent/topcode/stargazers) [![GitHub Contributors](https://img.shields.io/github/contributors/WithPrecedent/topcode?style=for-the-badge&color=forestgreen&label=Contributors%20🙋&logo=github)](https://github.com/WithPrecedent/topcode/graphs/contributors) [![GitHub Issues](https://img.shields.io/github/issues/WithPrecedent/topcode?style=for-the-badge&color=forestgreen&label=Issues%20📘&logo=github)](https://github.com/WithPrecedent/topcode/issues) [![GitHub Forks](https://img.shields.io/github/forks/WithPrecedent/topcode?style=for-the-badge&color=forestgreen&label=Forks%20🍴&logo=github)](https://github.com/WithPrecedent/topcode/forks) |
| | |

-----

## What is topcode?

`topcode` encodes data topologically. It replaces each observation (row) in
a dataset with features of the shape that the observation makes.

A row is a list of values, so it needs a place for each value before it has
a shape. At `fit`, `topcode` learns a *scaffold* from the training rows:
each column becomes a vertex in the plane, placed so that columns that move
together sit close, and the vertices are joined into triangles. At
`transform`, each row lifts the scaffold into its own surface by raising
each vertex to the row's (rescaled) value for that column. Rows with similar
values in related columns get similar landscapes. An encoder then measures
the landscape:

| Encoder | Measures |
| --- | --- |
| `TopologicalTraitsEncoder` | Persistent homology of the surface's sublevel and superlevel sets (counts, total and longest lifetimes, persistent entropy), Betti numbers, and the Euler characteristic curve. |
| `GaussBonnetEncoder` | Gaussian curvature (angle defects), boundary turning, and mean curvature, which add up to `2 * pi` times the Euler characteristic by the discrete Gauss-Bonnet theorem. |
| `DimensionStrataEncoder` | Manifold decomposition into strata by local dimension (needle, sheet, or rough volume). |
| `MorseSmaleEncoder` | Manifold decomposition into critical points (pits, peaks, and saddles) and Morse-Smale cells. |
| `SpectralEncoder` | Manifold decomposition into the vibrations of the scaffold (a graph Fourier transform of the row). |
| `TopologyEncoder` | Any of the above at once, on one shared scaffold. |
| `LayoutEnsembleEncoder` | Any encoder's features, averaged over several jittered layouts of the columns. |
| `ShapeNeighborsEncoder` | How each row's shape compares with the nearest training shapes (and, given a label, their labels). |

## Why use topcode?

* **Every data type.** Numeric, boolean, datetime, timedelta, and
  categorical or text columns all become heights. Categories become the
  share of training rows with each value, or are encoded by any
  `pre_encoder` you pass (such as one from category_encoders).
* **Missing values mean something.** A missing value removes its vertex,
  which can leave a hole in the row's surface that the Betti numbers and
  Euler characteristic measure.
* **No dependence on column order.** The scaffold is learned from how the
  columns relate, not from their order. A `layout` can be given instead
  when the columns already have places (a grid, or a time series).
* **scikit-learn and pandas.** Every encoder is a scikit-learn transformer
  that works in pipelines, grid searches, and `ColumnTransformer`s. Like
  category_encoders, it takes and returns `pandas.DataFrame`s, keeps the
  index, and passes through the columns it does not encode.
* **Fast.** Curvature, strata, Morse-Smale cells, spectra, and Euler curves
  are vectorized across rows. Rows can be encoded in parallel pieces with
  `n_jobs`.

Each row's features come from its own values, so a row is not compared to
its neighbors. To compare rows, use their features (for example, with a
nearest-neighbors model).

## Getting started

### Requirements

Python 3.11 to 3.14. `topcode` depends on gudhi, joblib, numpy, pandas,
scikit-learn, and scipy.

### Installation

To install `topcode`, use `pip`:

```sh
pip install topcode
```

### Usage

```py
import pandas as pd
import topcode
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

encoder = topcode.TopologyEncoder(
    methods = ('traits', 'gauss_bonnet', 'spectral'),
    method_parameters = {'gauss_bonnet': {'per_column': True}})
features = encoder.fit_transform(data)

model = make_pipeline(topcode.GaussBonnetEncoder(), LogisticRegression())
model.fit(train, labels)
```

Choose the columns that make the shape with `cols` (the other columns pass
through), keep them with `keep_original = True`, and set how steep the
surfaces are with `relief`.

In an `amos` workflow, wrap an encoder by its import path:

```py
amos.Transformer(name = 'topology', contents = 'topcode.TopologyEncoder')
```

## Contributing

Contributors are always welcome. Feel free to grab an [issue](https://www.github.com/WithPrecedent/topcode/issues) to work on or make a suggested improvement. If you wish to contribute, please read the [Contribution Guide](https://www.github.com/WithPrecedent/topcode/blob/main/CONTRIBUTING.md) and [Code of Conduct](https://www.github.com/WithPrecedent/topcode/blob/main/CODE_OF_CONDUCT.md).

## Similar Projects

* [category_encoders](https://github.com/scikit-learn-contrib/category_encoders),
  whose interface `topcode` follows.
* [GUDHI](https://gudhi.inria.fr/), which `topcode` uses for persistent
  homology.
* [giotto-tda](https://github.com/giotto-ai/giotto-tda) and
  [scikit-tda](https://scikit-tda.org/), which compute topological features
  of whole point clouds, time series, and images rather than of each row.

## License

Use of this repository is authorized under the [Apache Software License 2.0](https://www.github.com/WithPrecedent/topcode/blob/main/LICENSE).
