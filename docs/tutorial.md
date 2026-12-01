# Tutorial

## From a row to a shape

A row of data is a list of values. To give it a shape, `topcode` needs a
place for each value, and those places must be the same for every row so
that the shapes can be compared. `fit` learns them in two steps:

1. `ColumnHeights` turns each column into a number (booleans become 0 or 1,
   datetimes become seconds, and categories become the share of training
   rows with each value) and rescales the numbers with statistics of the
   training rows ("standard" scaling by default).
2. `Scaffold` places the columns in the plane. Columns whose heights move
   together in the training rows (by the absolute Spearman correlation)
   sit close, and the places are joined into triangles.

`transform` then lifts the scaffold into a surface for each row, raising
each column's vertex to the row's height for that column, and measures the
surface.

```py
import pandas as pd
import topcode

data = pd.DataFrame({
    'income': [52_000, 61_000, 38_000, 75_000],
    'age': [34, 45, 29, 51],
    'tenure': [3, 10, 1, 22],
    'region': ['north', 'south', 'north', 'east'],
    'member': [True, False, True, True]})

encoder = topcode.GaussBonnetEncoder()
features = encoder.fit_transform(data)
```

`features` has a row for each row of `data` and a column for each feature
(such as `curvature_total_curvature`). The fitted scaffold is in
`encoder.scaffold_`, and the fitted heights in `encoder.heights_`.

## Choosing an encoder

| Encoder | Use it to describe |
| --- | --- |
| `TopologicalTraitsEncoder` | How many basins, peaks, and rings a row's landscape has, and how pronounced they are. |
| `GaussBonnetEncoder` | How the landscape bends: peaks and pits against saddles, and how rugged it is. |
| `DimensionStrataEncoder` | Where the landscape is smooth (a sheet) or spiky or rough. |
| `MorseSmaleEncoder` | How many hills and valleys the landscape breaks into, and how tall they are. |
| `SpectralEncoder` | Whether the row changes smoothly or abruptly across related columns. |
| `TopologyEncoder` | All of these (or a chosen few) at once. |

```py
encoder = topcode.TopologyEncoder(
    methods = ('traits', 'morse_smale'),
    method_parameters = {'traits': {'levels': 5}})
```

## Common parameters

Every encoder accepts these parameters:

* `cols`: the columns that make the shape. The other columns are passed
  through unchanged.
* `keep_original`: whether to keep the columns in `cols` in the output.
* `scale`: how to rescale columns into heights ("standard", "robust",
  "minmax", "rank", or "none").
* `relief`: what the heights are multiplied by. Larger values make steeper
  surfaces, which changes the curvature and strata features.
* `association` and `layout`: how the scaffold is placed (see the advanced
  guide).
* `pre_encoder`: a transformer for the categorical and text columns, such as
  `category_encoders.TargetEncoder()`.
* `n_jobs` and `chunk_size`: encode pieces of `chunk_size` rows in parallel.
* `return_df`: whether `transform` returns a `pandas.DataFrame`.

## In a pipeline

```py
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

model = make_pipeline(
    topcode.TopologyEncoder(n_jobs = -1),
    RandomForestClassifier())
model.fit(train, labels)
```
