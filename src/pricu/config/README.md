# Configuration

`concept_dict/` holds the concept dictionary and `data_sources/` the dataset
configurations, one folder per dataset (`data_sources/<name>/<name>.json`).

## Versions

A dataset folder holds the **base** `<name>.json` and one **overlay**
`v<token>.json` per supported version, the token being the version with `_`
for `.` (`miiv/v2_2.json`, `miiv/v3_1.json`). A version is digits separated by
dots (`3.1`, `1.0.6`, no leading zeros) and versions are ordered numerically.
The latest version is the default: the key `miiv` means `miiv@3.1`.

An overlay states its `version`, the `url` of that version and the `num_rows`
of every table that has a count, and whatever else differs from the base. The
row count below is illustrative.

```json
{
    "version": "2.2",
    "url": "https://physionet.org/files/mimiciv/2.2",
    "tables": {"admissions": {"num_rows": 123456}}
}
```

The resolved configuration of a version is the base without its `url` and
row counts, merged with the overlay: objects merge key by key, `null` deletes
a key, any other value (lists included) replaces it. The loader checks every
overlay against the base and fails on:

- keys that are not configuration fields, and `name` or `table_name`;
- new keys outside the maps of tables, columns and id levels;
- `null` for a key the base does not have (except `num_rows: null` for a new
  table);
- a missing `url` (if the base has one) or a missing count of a table the base
  counts;
- two versions with the same URL and row counts, or a base whose URL and
  counts match no version (the base stays a valid configuration of exactly one
  version, for tools that read it directly);
- table or column references that the overlay breaks.

A configuration directory of your own may keep a single `<name>.json` (flat or
in a folder) without overlays; such a source has no versions, and its data
lives in `<data_dir>/<name>/`.

In the concept dictionary, the items of a concept may be listed per version
under the key `"<name>@<version>"`. They replace the items under `"<name>"`
for that version only; an empty list makes the concept unavailable in that
version.

Data folders, markers and the import checks are described in the
[data guide](https://pricu.readthedocs.io/en/stable/data.html#versions).

Both are derived from the concept dictionary and dataset configurations of
[ricu](https://github.com/eth-mds/ricu) 0.6.3 (© the ricu authors, GPL-3), with
modifications and additions by pricu. The differences to ricu are described in
[ricu: differences and validation](https://pricu.readthedocs.io/en/stable/ricu.html).
