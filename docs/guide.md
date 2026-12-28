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

## Compare databases

A wrong unit or item often shows when the same concept is compared between databases.
`pricu distributions` does this for the imported databases and prints a report in Markdown,
ready to paste into a comment on GitHub:

```bash
pricu distributions                                  # all concepts, all imported databases
pricu distributions eicu miiv@3.1 --concepts crea hr # some of them
pricu distributions --data-dir /data/a /data/b       # databases in several directories
pricu distributions --since main                     # concepts changed since main, before and after
```

The report has one table for each kind of concept:

- **Numeric:** median and quartiles of the hourly values, and the share of stays with a value.
  The values have a unit each if it differs between the databases.
- **Yes/no:** shares of the stays without a value, with yes and with no.
- **Category:** share of the stays for each category and without a value.

A mark (⚠️) asks for a closer look. It is no error, as patients and care differ between
hospitals. Where it compares with the other databases, the error can also be in those. A
database gets a mark

- if its median lies beyond the medians of all other databases and outside the quartiles of
  at least three quarters of them,
- if the limits of the concept remove more than a quarter of its values,
- if a yes/no or category concept has a share of stays more than 25 percentage points away
  from the shares of all others,
- if a numeric concept has no values at all, although the shares of the others let expect
  values for ten stays or more, or
- if, with `--since`, more than a quarter of the stays with a value have none after the change.

How many stays have a numeric value differs a lot between hospitals. A gap alone therefore
gives no mark.

Medians are only compared if at least ten stays have values, and every comparison needs at
least two other databases. Several versions of a database, and its demo, have one vote.
MIMIC-III and MIMIC-IV are not compared with each other if two other databases have the
concept. An error that all databases share gets no mark.

The report holds quartiles and shares of stays, no single values and no ids. If it is too long
for a comment on GitHub, it leaves out the tables of concepts without a mark, then all tables
and the last marks, and says so.

`--since` works in a git checkout of pricu. It finds the concepts that a change of the
dictionary, the source configurations or the callbacks affects, with all concepts derived from
them. Other code is not followed: after a change there, name the concepts with `--concepts`.
Both states read the tables as they are imported now. A change of the import itself does not
show, for example which columns of a raw file are used. Compare reports from before and after a
new import for this.
