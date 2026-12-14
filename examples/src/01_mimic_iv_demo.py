# %% [markdown]
# # MIMIC-IV demo
#
# A first look at the open MIMIC-IV demo (`miiv_demo`, 100 patients, no account needed).
#
# **Setup.** Install pricu with the example extras, `pip install "pricu[examples]"`, and run the
# notebook in Jupyter or an editor with notebook support. The cell below downloads the demo from
# PhysioNet and imports it into Parquet; later runs skip both steps. The data go to
# `miiv_demo/v2_2/` (one folder per dataset version) in the pricu data folder: `$PRICU_DATA_PATH`
# if it is set, otherwise `~/.local/share/pricu` (Linux) or `~/Library/Application Support/pricu`
# (macOS).

# %%
from datetime import timedelta

import matplotlib.pyplot as plt
import polars as pl

import pricu

# %%
pricu.download_src("miiv_demo", verbose=False)  # raw files, first run only
pricu.import_src("miiv_demo", verbose=False)  # Parquet, first run only
src = pricu.attach_src("miiv_demo")

# %%


def label(concept: str) -> str:
    """Axis label from the concept dictionary, e.g. "heart rate (bpm)"."""
    cfg = pricu.load_concept_cfg(concept)
    unit = cfg.unit[0] if isinstance(cfg.unit, list) else cfg.unit
    return f"{cfg.description} ({unit})" if unit else cfg.description


# %% [markdown]
# ## One ICU stay
#
# Heart rate of the stay with the most measurements. Times are hours since ICU admission.

# %%
hr = pricu.load_concept("hr", src)
counts = hr.df.group_by("stay_id").len()
stay = counts.sort(["len", "stay_id"], descending=[True, False])["stay_id"][0]
one = hr.df.filter(pl.col("stay_id") == stay)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(one["time"].dt.total_hours(), one["hr"], marker=".")
ax.set(xlabel="hours since ICU admission", ylabel=label("hr"))
plt.show()

# %% [markdown]
# ## A distribution
#
# Hourly heart rate over all stays.

# %%
fig, ax = plt.subplots(figsize=(6, 3))
ax.hist(hr.df["hr"].to_numpy(), bins=60)
ax.set(xlabel=label("hr"), ylabel="stay-hours")
plt.show()

# %% [markdown]
# ## A multivariate time series
#
# `extract_ts` puts several concepts on one hourly grid per stay. Here: the first 48 hours of
# the same stay. Gaps are hours without a measurement.

# %%
concepts = ["hr", "sbp", "dbp", "resp", "temp"]
dyn, _ = pricu.extract_ts(concepts, src, patient_ids=[stay], max_len=timedelta(hours=48), clip=True)
hours = dyn.df["time"].dt.total_hours()

fig, axes = plt.subplots(len(concepts), 1, figsize=(8, 8), sharex=True)
for ax, concept in zip(axes, concepts, strict=True):
    ax.plot(hours, dyn.df[concept].to_numpy(), marker=".")
    ax.set_title(label(concept), loc="left", fontsize="medium")
axes[-1].set_xlabel("hours since ICU admission")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## A multivariate density
#
# Systolic and diastolic blood pressure in all hours with both measurements, with the marginal
# distributions.

# %%
bp = pricu.load_concepts(["sbp", "dbp"], src).df.drop_nulls(["sbp", "dbp"])
x, y = bp["sbp"].to_numpy(), bp["dbp"].to_numpy()

fig, axes = plt.subplots(
    2,
    2,
    figsize=(6, 6),
    sharex="col",
    sharey="row",
    gridspec_kw={"width_ratios": [4, 1], "height_ratios": [1, 4]},
)
axes[1, 0].hexbin(x, y, gridsize=40, bins="log", mincnt=1, cmap="Blues")
axes[1, 0].set(xlabel=label("sbp"), ylabel=label("dbp"))
axes[0, 0].hist(x, bins=60)
axes[1, 1].hist(y, bins=60, orientation="horizontal")
axes[0, 1].axis("off")
plt.show()
