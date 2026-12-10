# ricu_patch_sic_windows.R -- source-scoped in-memory patches for CRAN ricu 0.6.3
# (sic): the SICdb time frame.
#
# Extends the registry of ricu_patches.R (`pricu_ricu_patches`) with entries of
# the same form (kind, name, stock_md5, fun). Only the sic wrapper embeds this
# file's md5, so only the sic reference cache key depends on it. Source it AFTER
# ricu_patches.R, together with ricu_patch_sic.R, whose sic_cfg gives the patient
# level the start `firstadmission` (origin 0) that these patches rely on.
#
# SICdb times are seconds since the case's first admission to a MetaVision ward,
# which can precede ICU admission (ICUOffset), e.g. by a surgery. TimeOfStay and
# OffsetOfDeath are offsets in the same frame. OffsetAfterFirstAdmission (OAFA)
# places each case on the timeline of its patient. Stock ricu 0.6.3 starts the
# ICU stay at ICUOffset but loads the data unshifted (data and stay windows are in
# different frames), adds ICUOffset a second time when moving to patient level,
# ignores OAFA (all stays of a patient start together) and returns several
# origins per patient. pricu applies the same rules as these patches
# (SicAdapter, _sic_id_win).
#
# Patches
# -------
# sic_win      R/data-utils.R `id_win_helper.sic_env`. Windows keyed on caseid
#              (its start is 0), computed in seconds and converted to minutes
#              once, rounding down:
#                base = OAFA (0 if missing); sta = base + ICUOffset
#                caseid_start    = 0
#                caseid_end      = floor((TimeOfStay - ICUOffset) / 60)
#                patientid_start = floor(-sta / 60)
#                patientid_end   = floor((dth - sta) / 60), dth the latest
#                                  base + OffsetOfDeath of the patient's cases
#                                  (missing if none is known)
#              Stock keys the windows on patientid with start 0 and gives the
#              case the start ICUOffset, everything truncated to minutes.
# sic_origin   R/data-load.R `load_difftime.sic_tbl`. Offsets are case-relative,
#              so a table with caseid is always loaded by caseid (ricu's
#              change_id then moves rows to patientid through the windows), and
#              every time column is shifted by the case's origin (ICUOffset,
#              id_origin) before the one conversion to minutes, rounding down:
#              floor((t - ICUOffset) / 60). Stock loads by the requested id
#              (medication and unitlog also carry patientid) and truncates the
#              unshifted seconds.
# sic_dur      R/callback-itm.R `sic_dur`. Stock gives one duration per stay:
#              first start to last end of all rows of the drug, across pauses.
#              SICdb ends a row and starts a new one at every rate change (there
#              is no infusion id). Patched: within each id (and grp_var), rows
#              ordered by start, a new infusion begins where the start is later
#              than every end before it; touching (start equal to the previous
#              end) and overlapping rows are one infusion. A missing end counts
#              as the row's start for this grouping. Then stock calc_dur per
#              infusion. The callback runs after ricu's conversion to the loading
#              interval, so start and end are compared at that resolution.

if (!exists("pricu_ricu_patches", inherits = FALSE)) {
  stop("source ricu_patches.R before ricu_patch_sic_windows.R")
}

pricu_ricu_patches$sic_win <- list(
  kind = "s3",
  generic = "id_win_helper",
  class = "sic_env",
  stock_md5 = "de64cf81ae7f04e3b19444a2f4dfa7a1",
  fun = function(x) {

    fl <- function(s) min_as_mins(as.integer(floor(s / 60)))

    cfg <- as_id_cfg(x)
    if (!identical(sort(field(cfg, "id")), c("caseid", "patientid"))) {
      stop("ricu patch 'sic_win': expected the sic ids caseid and patientid")
    }

    res <- load_src(as_src_tbl(x, "cases"),
                    cols = c("caseid", "patientid", "icuoffset", "timeofstay",
                             "offsetofdeath", "offsetafterfirstadmission"))

    icu <- as.numeric(res[["icuoffset"]])
    sta <- data.table::fcoalesce(as.numeric(res[["offsetafterfirstadmission"]]), 0) + icu
    dth <- data.table::fcoalesce(as.numeric(res[["offsetafterfirstadmission"]]), 0) +
      as.numeric(res[["offsetofdeath"]])
    dth <- stats::ave(dth, res[["patientid"]], FUN = function(d) {
      if (all(is.na(d))) rep(NA_real_, length(d)) else rep(max(d, na.rm = TRUE), length(d))
    })

    res <- data.table::data.table(
      caseid = res[["caseid"]],
      patientid = res[["patientid"]],
      caseid_start = min_as_mins(rep(0L, nrow(res))),
      patientid_start = fl(-sta),
      caseid_end = fl(as.numeric(res[["timeofstay"]]) - icu),
      patientid_end = fl(dth - sta)
    )

    as_id_tbl(res, "caseid", by_ref = TRUE)
  }
)

pricu_ricu_patches$sic_origin <- list(
  kind = "s3",
  generic = "load_difftime",
  class = "sic_tbl",
  stock_md5 = "0841cf1a0ec978459569abaf15726a9f",
  fun = function(x, rows, cols = colnames(x), id_hint = id_vars(x),
                 time_vars = ricu::time_vars(x), ...) {

    warn_dots(...)

    # Offsets are case-relative: always load by caseid where the table has it.
    if ("caseid" %in% colnames(x)) {
      id_hint <- "caseid"
    }

    # Same row/column/id handling as stock; keep the raw seconds (identity).
    dat <- load_eiau(x, {{ rows }}, cols, id_hint, time_vars, identity)

    tvs <- intersect(time_vars, colnames(dat))
    if (length(tvs)) {
      id_col <- id_vars(dat)
      ori <- id_origin(x, id_col, origin_name = "pricu_origin")
      off <- as.numeric(ori[["pricu_origin"]])[match(dat[[id_col]], ori[[id_col]])]
      to_min <- function(t) min_as_mins(as.integer(floor((as.numeric(t) - off) / 60)))
      dat <- dat[, c(tvs) := lapply(.SD, to_min), .SDcols = tvs]
    }

    dat
  }
)

pricu_ricu_patches$sic_dur <- list(
  kind = "function",
  name = "sic_dur",
  stock_md5 = "a564737b77db579fcd5b810bfa3d25b2",
  fun = function(x, val_var, stop_var, grp_var = NULL, ...) {

    idx <- index_var(x)

    if (nrow(x) == 0L) {
      return(calc_dur(x, val_var, idx, stop_var, grp_var))
    }

    # sic_dur: one duration per infusion (see the file header).
    new_inf <- function(lwr, upr) {
      unt <- units(lwr)
      lwr <- as.double(lwr)
      upr <- as.double(upr, units = unt)
      upr <- ifelse(is.na(upr), lwr, upr)
      c(TRUE, lwr[-1L] > cummax(upr)[-length(upr)])
    }

    x <- copy(x)
    x <- sort(x, by = c(id_vars(x), grp_var, idx, stop_var), by_ref = TRUE)
    inf <- new_names(x)
    x <- x[, c(inf) := cumsum(new_inf(get(idx), get(stop_var))),
           by = c(id_vars(x), grp_var)]

    res <- calc_dur(x, val_var, idx, stop_var, c(grp_var, inf))
    rm_cols(res, inf, by_ref = TRUE)
  }
)
