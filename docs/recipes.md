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

## Use an encoder in amos

```py
amos.Transformer(name = 'topology', contents = 'topcode.TopologyEncoder')
```

## Encode a large dataset in parallel

```py
encoder = topcode.TopologyEncoder(n_jobs = -1, chunk_size = 4096)
```
