# %% [markdown]
# # One concept across three demos
#
# The per-stay median heart rate in the MIMIC-III, MIMIC-IV and eICU demos. pricu loads the
# same concept from each source with the same name and unit. Set `concept` to another numeric
# concept, e.g. `"temp"` or `"glu"`, to compare that instead.
#
# **Setup.** Install pricu with the example extras, `pip install "pricu[examples]"`, and run the
# notebook in Jupyter or an editor with notebook support. The cell below downloads the three demos
# from PhysioNet and imports them into Parquet; later runs skip both steps. Each demo goes to a
# folder of its own version, such as `miiv_demo/v2_2/`, in the pricu data folder:
# `$PRICU_DATA_PATH` if it is set, otherwise `~/.local/share/pricu` (Linux) or
# `~/Library/Application Support/pricu` (macOS).

# %%
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import pricu

# %%
concept = "hr"
sources = {"mimic_demo": "MIMIC-III demo", "miiv_demo": "MIMIC-IV demo", "eicu_demo": "eICU demo"}
for name in sources:
    pricu.download_src(name, verbose=False)  # raw files, first run only
    pricu.import_src(name, verbose=False)  # Parquet, first run only

# %%
medians: dict[str, np.ndarray] = {}
for name in sources:
    tbl = pricu.load_concept(concept, pricu.attach_src(name))
    per_stay = tbl.df.group_by(tbl.id_vars).agg(pl.col(concept).median())
    medians[name] = per_stay[concept].drop_nulls().to_numpy()
bins = np.histogram_bin_edges(np.concatenate(list(medians.values())), bins=40)

cfg = pricu.load_concept_cfg(concept)
unit = cfg.unit[0] if isinstance(cfg.unit, list) else cfg.unit

fig, ax = plt.subplots(figsize=(7, 4))
for name, title in sources.items():
    n = len(medians[name])
    ax.hist(medians[name], bins=bins, density=True, histtype="step", label=f"{title} ({n} stays)")
ax.set(xlabel=f"per-stay median {cfg.description} ({unit})", ylabel="density")
ax.legend()
plt.show()
