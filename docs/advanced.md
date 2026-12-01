# Advanced User Guide

## The scaffold

`Scaffold.from_heights` measures the association between each pair of
columns (the absolute Spearman correlation by default, or "pearson",
"kendall", or a square array of strengths from 0 to 1). It places the
columns by classical multidimensional scaling of the distances
`1 - |association|` and joins them with a Delaunay triangulation. The places
are rescaled so that the median edge has a length of 1, so a height of 1 is
as large as the typical distance between neighboring columns. The result is
a triangulated disk with Euler characteristic 1.

Columns that already have places (pixels, sensors, or the times of a
series) can be given a `layout`: an array with a row for each column, a
mapping from each column to a pair of numbers, or a `pandas.DataFrame`
indexed by the columns.

```py
grid = {f'p{row}_{column}': (column, row)
        for row in range(8) for column in range(8)}
encoder = topcode.TopologicalTraitsEncoder(layout = grid)
```

A `pre_encoder` that makes several columns from one (such as one-hot
encoding) gives each of them its own vertex.

## Missing values

A missing value removes its vertex, and the edges and triangles that touch
it, from that row's surface. A missing value in the middle of the scaffold
leaves a hole (`traits_betti_1` counts them), and missing values can split
the surface (`traits_betti_0`). The spectral encoder is the exception: it
replaces a missing height with the column's training mean.

## Persistent homology

`TopologicalTraitsEncoder` filters each row's surface by height. In the
sublevel filtration, a vertex enters at its height and an edge or triangle
enters with its highest vertex (the lower-star filtration). Basins are born
at pits and die when they merge; a ring of low ground is born when it
closes around a peak and dies when the peak is covered. The superlevel
filtration does the same from the top down. The persistence intervals come
from gudhi, and features whose lifetime is at most `min_persistence` are
ignored.

## The Gauss-Bonnet theorem

For every triangulated surface,

```
sum(2 * pi - angles at v - pi * (boundary edges at v) / 2) = 2 * pi * chi
```

where `chi` is the Euler characteristic (vertices - edges + triangles). At
an inner vertex the term is the angle defect (the discrete Gaussian
curvature), and at a boundary vertex it is the turning of the boundary.
Because the total is fixed by the topology, `GaussBonnetEncoder` describes
how a row spends it: how much is positive (peaks and pits) or negative
(saddles), how it is spread, and how much is pushed to the boundary. The
mean curvature is half the sum, over inner edges, of each edge's length
times the angle between its two triangles.

## Manifold decompositions

* `DimensionStrataEncoder` runs principal components on the lifted points
  around each vertex. A stratum is the fewest directions that hold
  `variance` of the spread: 1 where the heights dwarf the spacing (a
  needle), 2 where the points lie near a plane (a sheet), and 3 where they
  are too rough for a plane.
* `MorseSmaleEncoder` classifies each vertex by comparing it with its
  neighbors in order around it, and follows the steepest paths up and down
  from each vertex to assign it to a Morse-Smale cell.
* `SpectralEncoder` projects the row (less the training means) onto the
  eigenvectors of the scaffold's weighted graph Laplacian. Low eigenvalues
  are smooth patterns across related columns, and high ones are rough.
