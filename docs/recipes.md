# Recipes

## Encode some columns and keep the rest

```py
encoder = topcode.TopologyEncoder(cols = ['x1', 'x2', 'x3', 'x4', 'x5'])
```

## Target-encode categories before lifting them

```py
import category_encoders

encoder = topcode.GaussBonnetEncoder(
    pre_encoder = category_encoders.TargetEncoder())
encoder.fit(train, labels)
```

## Add the curvature at each column

```py
encoder = topcode.GaussBonnetEncoder(per_column = True)
```

## Keep only features that vary

```py
encoder = topcode.TopologyEncoder(max_mode_share = 0.95)
```

## Make every method describe each column

```py
encoder = topcode.TopologyEncoder(
    method_parameters = {
        'traits': {'per_column': True},
        'gauss_bonnet': {'per_column': True},
        'strata': {'per_column': True},
        'morse_smale': {'per_column': True}})
```

## Place the most predictive columns together

```py
encoder = topcode.TopologyEncoder(target_weight = 0.5)
encoder.fit(train, labels)
```

## Average over several layouts

```py
encoder = topcode.LayoutEnsembleEncoder(n_layouts = 8, random_state = 0)
```

## Compare each row with the nearest training shapes

```py
pipeline = make_pipeline(
    topcode.ShapeNeighborsEncoder(n_neighbors = 15),
    LogisticRegression())
```

## Use an encoder in amos

```py
amos.Transformer(name = 'topology', contents = 'topcode.TopologyEncoder')
```

## Encode a large dataset in parallel

```py
encoder = topcode.TopologyEncoder(n_jobs = -1, chunk_size = 4096)
```
