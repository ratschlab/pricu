# User guide

## Tables with metadata

```python
from datetime import timedelta

import polars as pl
from pricu import TsTable

df = pl.DataFrame({"stay_id": [1, 1], "time": [timedelta(0), timedelta(hours=1)], "hr": [80, 110]})
vitals = TsTable(df, id_vars=["stay_id"], index_var="time")    # interval inferred
vitals.filter(pl.col("hr") > 100)                              # keeps the metadata
vitals.fill_gaps().change_interval(timedelta(hours=2))
```

`IdTable` and `WinTable` (windows such as infusions) work the same way.

## Multivariate extraction

The examples below continue the {doc}`quickstart` (`import pricu`,
`src = pricu.attach_src("mimic_demo")`).

`extract_ts` puts concepts on a per-stay time grid (one column per concept) and loads
static concepts per stay:

```python
from datetime import timedelta

dyn, sta = pricu.extract_ts(
    ["hr", "map", "sofa"], src,
    static=["age", "sex"],
    max_len=timedelta(days=14),   # cap each stay window
    clip=True,                    # drop observations outside the window
)
```

`load_concept`, `load_concepts` and `extract_ts` take `n_workers` to load concepts in
parallel; peak memory grows with it.
