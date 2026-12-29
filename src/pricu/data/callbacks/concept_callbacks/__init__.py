"""Concept-level callbacks for recursive concepts (rec_cncpt).

These callbacks operate on *loaded sub-concept tables* (the results of calling
``load_concept()`` for each sub-concept), rather than on raw item-level data.
They are grouped by clinical topic:

- ``_common``: helpers shared by several topic modules
- ``basic``: imputation, BMI and year correction
- ``treatment``: treatment indicators
- ``circulation``: vasopressors, circulatory failure, lactate
- ``respiratory``: oxygenation ratios, ventilation, oxygen support
- ``kidney``: urine output
- ``scores``: GCS, AVPU, SIRS, qSOFA, NEWS, MEWS
- ``sofa``: SOFA sub-components and composite scores
- ``sepsis``: suspected infection, Sepsis-3, antibiotic continuation

R equivalent: mostly ``R/callback-cncpt.R``.
"""

from __future__ import annotations

from pricu.data.callbacks.concept_callbacks._common import collect_dots
from pricu.data.callbacks.concept_callbacks.basic import (
    bmi,
    map_imputation,
    miiv_year_correction_callback,
)
from pricu.data.callbacks.concept_callbacks.circulation import (
    cf_treat_ind,
    norepi_equiv,
    vaso60,
    vaso_ind,
)
from pricu.data.callbacks.concept_callbacks.kidney import (
    rel_urine_rate,
    urine24,
)
from pricu.data.callbacks.concept_callbacks.respiratory import (
    o2sat_lab_first,
    pafi,
    pf_ratio,
    safi,
    supp_o2,
    vent_ind,
    vent_window,
)
from pricu.data.callbacks.concept_callbacks.scores import (
    avpu,
    gcs,
    mews_score,
    news_score,
    qsofa_score,
    qsofa_score4,
    sirs_score,
)
from pricu.data.callbacks.concept_callbacks.sepsis import (
    sep3,
    susp_inf,
)
from pricu.data.callbacks.concept_callbacks.sofa import (
    sofa_cardio,
    sofa_cns,
    sofa_coag,
    sofa_liver,
    sofa_renal,
    sofa_resp,
    sofa_score,
    sofa_score4,
)
from pricu.data.callbacks.concept_callbacks.treatment import (
    anti_coag_ind,
    blood_prod_ind,
    diur_ind,
    pain_killer_ind,
    sed_ind,
)

# Concept callback registry by name. Item callbacks use _NAMESPACE.
# Some entries are callables that need to be parsed from callback strings
# (e.g., miiv_year_correction_callback('_age', 'age')).
CONCEPT_CALLBACKS: dict[str, object] = {
    # Basic
    "map_imputation": map_imputation,
    "bmi": bmi,
    # Respiratory
    "pf_ratio": pf_ratio,
    "o2sat_lab_first": o2sat_lab_first,
    "vent_ind": vent_ind,
    "supp_o2": supp_o2,
    "vent_window": vent_window,
    "pafi": pafi,
    "safi": safi,
    # Kidney
    "rel_urine_rate": rel_urine_rate,
    "urine24": urine24,
    # Circulation
    "norepi_equiv": norepi_equiv,
    "cf_treat_ind": cf_treat_ind,
    "vaso_ind": vaso_ind,
    "vaso60": vaso60,
    # Treatment indicators
    "anti_coag_ind": anti_coag_ind,
    "sed_ind": sed_ind,
    "pain_killer_ind": pain_killer_ind,
    "diur_ind": diur_ind,
    "blood_prod_ind": blood_prod_ind,
    # SOFA
    "sofa_coag": sofa_coag,
    "sofa_liver": sofa_liver,
    "sofa_cns": sofa_cns,
    "sofa_resp": sofa_resp,
    "sofa_cardio": sofa_cardio,
    "sofa_renal": sofa_renal,
    "sofa_score": sofa_score,
    "sofa_score4": sofa_score4,
    # Clinical scores
    "avpu": avpu,
    "gcs": gcs,
    "sirs_score": sirs_score,
    "qsofa_score": qsofa_score,
    "qsofa_score4": qsofa_score4,
    "news_score": news_score,
    "mews_score": mews_score,
    # Sepsis
    "susp_inf": susp_inf,
    "sep3": sep3,
    # Factory: evaluating a callback string calls it to build the callback.
    "miiv_year_correction_callback": miiv_year_correction_callback,
}
