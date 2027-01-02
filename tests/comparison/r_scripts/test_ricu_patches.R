#!/usr/bin/env Rscript
#
# Self-test for ricu_patches.R on synthetic data only (no credentialed data).
#
#   Rscript test_ricu_patches.R            # from tests/comparison/r_scripts/
#
# Exits non-zero on the first failed check. Checks:
#   1. stock ricu shows the trunc_time bug (documents it; abort if ricu changed)
#   2. patched trunc_time caps create_intervals at max_len (1 h and 30 min grids);
#      stock create_intervals drops rates at steps longer than they last, patched they
#      last one step at least (1 to 8 h grids)
#   3. patched aumc load_difftime subtracts the per-id origin (mocked inputs)
#   4. both patches are live in the namespace / S3 table; other load_difftime
#      methods are untouched
#   5. the installed ricu package files are byte-identical before and after
#   6. a generated source-override wrapper applies the patches end to end
#   7. vaso_ind (ricu_patch_vaso_ind.R): stock takes the duration as the end and fails
#      when a *_dur sub-concept has no items for the source (hirid: dopa_dur); patched
#      ends an administration at start plus duration and uses the durations present;
#      every wrapper applies it
#   8. urine24: stock passes limits = collapse(res) to fill_gaps(), so its grid
#      runs min..(max - min) per stay (late starts truncated, max < 2 * min
#      dropped, data before 0 extended); patched grids run min..max per stay and
#      do not depend on the other stays in the table
#   9. mg_eicu (source-scoped, ricu_patch_mg_eicu.R): stock eicu/eicu_demo `mg`
#      items divide mEq/L by 1.215 (2 mEq/L -> 1.65 mg/dL); patched
#      read_dictionary() multiplies (2 mEq/L -> 2.43 mg/dL) and changes nothing
#      else; only the eicu and eicu_demo wrappers apply it
#  10. sic (source-scoped, ricu_patch_sic.R and ricu_patch_sic_windows.R):
#      test_ricu_patches_sic.R in its own R process (sic_dict and mg_eicu both
#      patch read_dictionary); only the sic wrapper applies them
#  11. ricu_patch_definitions.R: stock refuses a second full definition of a concept, an hourly
#      vent_ind in sofa_resp, a time step for a single input of a derived concept, and in
#      vaso60 a rate and a duration at different time steps; patched, the later definition
#      replaces the earlier one, a sources-only entry still only adds sources, one with
#      limits changes these and keeps the rest, sofa_resp caps the score at 2 in hours
#      without ventilation, sofa_cardio gives ricu's score from the `_*60` rates, the other
#      inputs are loaded at the time step of the caller, but not at a longer one than
#      `max_interval`, and vaso60 takes the rate by the hour with the duration by the minute;
#      functions of ricu_patch_ext.R that are pricu's own: a weight by sex only
#      without a weight and never for a rate per kg, the weight of the stay for an infusion
#      without one, the limits of `map` and `age`, and the aggregate median_low
#  12. norepi_equiv: stock takes the median of the drugs, patched adds them up; a step
#      without any rate stays missing
#  13. ricu can read every derived concept of the whole dictionary
#  14. id_value: if the value is an id of the source, stock loses the id or the rows, patched
#      gives every id with its value; other columns load as in stock
#  15. HiRID rates (id_value too): stock divides a dose by the time step, patched by the time
#      since the previous record

this_file <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
here <- dirname(this_file)
patch_file <- file.path(here, "ricu_patches.R")
vaso_patch_file <- file.path(here, "ricu_patch_vaso_ind.R")
mg_patch_file <- file.path(here, "ricu_patch_mg_eicu.R")
def_patch_file <- file.path(here, "ricu_patch_definitions.R")

Sys.setenv(RICU_DATA_PATH = file.path(tempdir(), "ricu_empty"))
dir.create(Sys.getenv("RICU_DATA_PATH"), showWarnings = FALSE)
suppressPackageStartupMessages(library(ricu))
ns <- asNamespace("ricu")

n_ok <- 0L
check <- function(cond, what) {
  if (!isTRUE(cond)) stop("FAILED: ", what, call. = FALSE)
  n_ok <<- n_ok + 1L
  cat("ok  ", what, "\n")
}

pkg_files <- file.path(system.file(package = "ricu"), "R", c("ricu.rdb", "ricu.rdx"))
pkg_md5_before <- tools::md5sum(pkg_files)

seg_hours <- function(x, max_len = hours(6L)) {
  r <- ns$create_intervals(data.table::copy(x), overhang = hours(1L), max_len = max_len,
                           end_var = "endtime")
  as.numeric(r$endtime - r$time, units = "hours")
}
x1h <- ts_tbl(id = rep(1L, 4L), time = hours(c(0, 1, 10, 11)), val = 1:4, interval = hours(1L))
x30 <- change_interval(x1h, mins(30L))

other_methods <- c("eicu_tbl", "mimic_tbl", "hirid_tbl", "miiv_tbl")
fp <- function(f) as.character(openssl::md5(paste(deparse(f), collapse = "\n")))
other_before <- vapply(other_methods,
                       function(k) fp(utils::getS3method("load_difftime", k, envir = ns)), "")

# 1. stock behaviour ---------------------------------------------------------
check(identical(seg_hours(x1h), c(0, 8, 0, 0)),
      "stock trunc_time ignores max_len (9 h gap -> 8 h segment, bug present)")

# Rates of the infusions `grp`, on the grid of `step` hours. Gives "infusion step rate".
rates <- function(x, step) {
  n <- length(x$hour)
  # rate + 0 is a copy: ts_tbl() sorts the columns it is given in place
  tbl <- ts_tbl(id = rep(1L, n), time = hours(floor(x$hour / step) * step), rate = x$rate + 0,
                grp = rep_len(x$grp, n), index_var = "time", interval = hours(step))
  res <- ns$expand_intervals(tbl, c("rate", "grp"), "grp")
  sort(paste(res$grp, as.numeric(res$time, units = "hours"), res$rate))
}
ci_one <- list(hour = c(0, 3, 5, 9), rate = 1:4, grp = "a")
check(identical(rates(ci_one, 2), paste("a", c(0, 2, 4, 6), c(1, 2, 3, 3))),
      "stock create_intervals drops the last rate at a step longer than an hour")

mk_mr <- function() ts_tbl(id = rep(1L, 3L), time = mins(c(0, 25, 45)), end = mins(c(30, 50, 120)),
                           interval = mins(1L), index_var = "time")
mk_fg <- function() ts_tbl(id = c(1L, 1L), time = hours(c(2, 4)), val = c(1, 2), interval = hours(1L))
s_mr <- ns$merge_ranges(mk_mr(), "time", "end", mins(5L))
check(nrow(s_mr) == 2L && identical(as.numeric(s_mr$end), c(50, 120)),
      "stock merge_ranges is not transitive ([0,30],[25,50],[45,120] -> 2 overlapping windows)")
s_fg <- tryCatch(as.numeric(ns$fill_gaps(mk_fg())$time), error = function(e) "error")
check(!identical(s_fg, c(2, 3, 4)), "stock fill_gaps does not give the 2..4 h grid (duration used as end)")

# 8a. stock urine24 ---------------------------------------------------------
# Synthetic hourly stays: 1 starts at 0, 2 starts late (2 h), 3 has data before
# admission (-2 h), 4 has max < 2 * min (12..20 h).
u24_stay <- function(id, h) {
  ts_tbl(id = rep(as.integer(id), length(h)), time = hours(h), urine = rep(5, length(h)),
         interval = hours(1L))
}
u24_stays <- list(u24_stay(1, 0:40), u24_stay(2, 2:60), u24_stay(3, -2:30), u24_stay(4, 12:20))
u24_run <- function(fun, ids) {
  tbl <- do.call(rbind, u24_stays[ids])
  res <- fun(urine = tbl, interval = hours(1L))
  as.data.frame(res[, list(n = .N, lo = as.numeric(min(time)), hi = as.numeric(max(time))),
                    by = id])
}
stock_u24 <- get("urine24", envir = ns)
stock_u24_fp <- fp(stock_u24)
s_u24 <- u24_run(stock_u24, 1:4)
check(identical(s_u24$id, 1:3) &&
        identical(s_u24$lo, c(0, 2, -2)) && identical(s_u24$hi, c(40, 58, 32)),
      "stock urine24: grid min..(max - min): late start truncated (2..58), data before 0 extended (-2..32), max < 2 * min dropped")

# 7a. stock vaso_ind --------------------------------------------------------
# Sub-concept tables as ricu passes them to the callback: ts_tbls with a duration
# value column (calc_dur), hirid pharma index "givenat".
vi_tbl <- function(nm, id, st, du, idx = "givenat") {
  a <- list(as.integer(id), hours(st), hours(du))
  names(a) <- c("patientid", idx, nm)
  do.call(ts_tbl, c(a, list(index_var = idx, interval = hours(1L))))
}
vi_args <- function(dopa = c("data", "redundant", "empty", "placeholder", "absent")) {
  a <- list(norepi_dur = vi_tbl("norepi_dur", c(1, 2), c(0, 3), c(2, 1)),
            dobu_dur   = vi_tbl("dobu_dur",   c(1, 2), c(1, 5), c(3, 0)),
            epi_dur    = vi_tbl("epi_dur",    c(1, 2), c(0, 0), c(1, 1)))
  d <- switch(match.arg(dopa),
              data = vi_tbl("dopa_dur", c(1, 3), c(6, 2), c(1, 2)),
              # same key as a norepi_dur row, smaller value: changes no pmax
              redundant = vi_tbl("dopa_dur", 1, 0, 1),
              empty = vi_tbl("dopa_dur", integer(), numeric(), numeric()),
              placeholder = data.table::copy(vi_placeholder),
              absent = NULL)
  c(if (!is.null(d)) list(dopa_dur = d), a, list(interval = hours(1L)))
}
same_tbl <- function(a, b) {
  identical(class(a), class(b)) && identical(meta_vars(a), meta_vars(b)) &&
    identical(interval(a), interval(b)) && identical(as.list(a), as.list(b))
}
run_vi <- function(f, dopa) tryCatch(do.call(f, vi_args(dopa)), error = function(e) e)

vi_cnc <- c("dopa_dur", "norepi_dur", "dobu_dur", "epi_dur")
dict <- ns$read_dictionary("concept-dict")
vi_others <- c("mimic", "mimic_demo", "miiv", "eicu", "eicu_demo", "aumc")
check(all(vapply(vi_cnc, function(cn) all(vi_others %in% names(dict[[cn]]$sources)), TRUE)) &&
        !("hirid" %in% names(dict$dopa_dur$sources)) &&
        all(vapply(vi_cnc[-1L], function(cn) "hirid" %in% names(dict[[cn]]$sources), TRUE)),
      "CRAN dict: all four *_dur mapped for mimic/eicu/miiv/aumc (+demos); hirid lacks dopa_dur only")

# hirid dopa_dur through the stock loader (load_concepts.rec_cncpt -> load_one_concept_helper);
# only the id lookup of the nul_itm loader (needs real data) is mocked.
dopa_h <- ns$parse_dictionary(dict, "hirid", "dopa_dur")[["dopa_dur"]]
real_id_map <- get("id_map", envir = ns)
unlockBinding("id_map", ns)
assign("id_map", function(x, id_var, win_var, ...) {
  d <- data.table::data.table(integer(0L))
  data.table::setnames(d, id_var)
  as_id_tbl(d, id_vars = id_var)
}, envir = ns)
vi_placeholder <- tryCatch(
  suppressMessages(ns$load_one_concept_helper(dopa_h, "dopa_dur", "max", patient_ids = NULL,
                                              id_type = "icustay", interval = hours(1L),
                                              progress = NULL)),
  finally = { assign("id_map", real_id_map, envir = ns); lockBinding("id_map", ns) })
check(all(vapply(dopa_h$items, inherits, TRUE, "nul_itm")) && is_ts_tbl(vi_placeholder) &&
        !is_win_tbl(vi_placeholder) && nrow(vi_placeholder) == 0L &&
        identical(index_var(vi_placeholder), "index_var") && is.numeric(vi_placeholder$dopa_dur),
      "stock: hirid dopa_dur (nul_itm) loads as an empty ts_tbl indexed by 'index_var'")

stock_vi <- get("vaso_ind", envir = ns)
stock_vi_fp <- fp(stock_vi)
s_ph <- run_vi(stock_vi, "placeholder")
cat("     stock vaso_ind, hirid placeholder:", conditionMessage(s_ph), "\n")
check(inherits(s_ph, "error"),
      "stock vaso_ind errors on the hirid dopa_dur placeholder (collect_dots merge) -> no vaso_ind")
s_ab <- run_vi(stock_vi, "absent")
check(inherits(s_ab, "error") && grepl("setequal", conditionMessage(s_ab)),
      "stock vaso_ind errors when dopa_dur is not passed (collect_dots setequal)")
s_emp <- run_vi(stock_vi, "empty")
check(inherits(s_emp, "error") && identical(conditionMessage(s_ph), conditionMessage(s_emp)),
      "stock vaso_ind: any empty dopa_dur (first table of the merge) fails the same way")
# Stock: expand() takes the pmax duration column as the absolute END time, so
# (1,0h,2h) -> 0..2 h, (1,1h,3h) -> 1..3 h, (2,3h,1h) -> nothing.
s_all <- run_vi(stock_vi, "data")
s_red <- run_vi(stock_vi, "redundant")
check(is_ts_tbl(s_all) && nrow(s_all) == 7L && is_ts_tbl(s_red) && nrow(s_red) == 6L,
      "stock vaso_ind with all four present (7 rows) / redundant dopa_dur (6 rows)")

# 9a. stock mg_eicu ------------------------------------------------------------
MG_SRCS <- c("eicu", "eicu_demo")
MG_STOCK <- "convert_unit(binary_op(`/`, 1.215), 'mg/dL', 'mEq/L')"
MG_FIXED <- "convert_unit(binary_op(`*`, 1.215), 'mg/dL', 'mEq/L')"
mg_cbs <- function(dict) {
  vapply(MG_SRCS, function(s) dict$mg$sources[[s]][[1L]]$callback, character(1L))
}
mg_convert <- function(cb_text) {
  cb <- eval(parse(text = cb_text), envir = ns)
  x <- data.table::data.table(val = c(2, 1.6, 2), unit = c("mEq/L", "mEq/L", "mg/dL"))
  cb(x, val_var = "val", unit_var = "unit")
}
stock_rd_fp <- fp(get("read_dictionary", envir = ns))
stock_dict <- ns$read_dictionary("concept-dict")
check(all(mg_cbs(stock_dict) == MG_STOCK),
      "stock dictionary: eicu/eicu_demo mg items divide mEq/L by 1.215")
check(isTRUE(all.equal(mg_convert(MG_STOCK)$val, c(2 / 1.215, 1.6 / 1.215, 2))),
      "stock mg callback: 2 mEq/L -> 1.65 mg/dL")

# 11a. stock dict_replace, sofa_resp ---------------------------------------------
def_dir <- tempfile("cfg")
dir.create(def_dir)
new_map <- list(concepts = c("sbp", "dbp"), class = "rec_cncpt", callback = "map_new")
new_hr <- list(list(ids = "x", table = "lab", sub_var = "labname"))
new_part <- list(na = list(max = 200L),
                 temp = list(min = 28L, unit = c("C", "F"), sources = list(eicu = new_hr)))
jsonlite::write_json(c(list(map = new_map, hr = list(sources = list(eicu = new_hr))), new_part),
                     file.path(def_dir, "concept-dict.json"), auto_unbox = TRUE)
check(inherits(tryCatch(ns$read_dictionary("concept-dict", def_dir), error = function(e) e),
               "extend_dict_err"),
      "stock read_dictionary() refuses a second full definition")
sr_pafi <- ts_tbl(id = rep(1L, 4L), time = hours(0:3), pafi = c(150, 150, 150, 350),
                  interval = hours(1L))
sr_vent <- ts_tbl(id = rep(1L, 4L), time = hours(c(0, 1, 3, 4)),
                  vent_ind = c(TRUE, FALSE, TRUE, TRUE), interval = hours(1L))
sr_run <- function() {
  get("sofa_resp", envir = ns)(pafi = data.table::copy(sr_pafi),
                               vent_ind = data.table::copy(sr_vent), interval = hours(1L))
}
check(inherits(tryCatch(sr_run(), error = function(e) e), "error"),
      "stock sofa_resp needs ventilation windows")
sc_dat <- list(c(80, 60, 80, 80, 80, 80), dopa60 = c(NA, NA, NA, NA, 16, 3),
               norepi60 = c(NA, NA, 0.05, 0.2, NA, NA), dobu60 = c(1, rep(NA, 5L)),
               epi60 = rep(NA_real_, 6L))
names(sc_dat)[1L] <- "map"
sc_run <- function(prefix) {
  dat <- Map(function(val, name) {
    if (name != "map") name <- paste0(prefix, name)
    setNames(ts_tbl(id = 1:6, time = hours(rep(0, 6L)), val = val, interval = hours(1L)),
             c("id", "time", name))
  }, sc_dat, names(sc_dat))
  names(dat) <- vapply(dat, data_vars, character(1L))
  do.call(get("sofa_cardio", envir = ns), c(dat, list(interval = hours(1L))))
}
v60_rate <- ts_tbl(id = rep(1:5, each = 4L), time = hours(rep(0:3, 5L)),
                   norepi_rate = as.numeric(1:20), interval = hours(1L))
# 1 long enough, 2 not, 3 in two parts five minutes apart, 4 further apart, 5 in three parts that
# together last long enough
v60_dur <- as_ts_tbl(data.table::data.table(id = c(1L, 2L, 3L, 3L, 4L, 4L, 5L, 5L, 5L),
                                            time = mins(c(50, 50, 0, 44, 0, 46, 0, 24, 48)),
                                            norepi_dur = mins(c(90, 59, 39, 45, 39, 43, 20, 20, 20))),
                     "id", "time", mins(1L))
v60_run <- function(rate, dur, interval = hours(1L)) {
  get("vaso60", envir = ns)(norepi_rate = data.table::copy(rate),
                            norepi_dur = data.table::copy(dur), interval = interval)
}
check(inherits(tryCatch(v60_run(v60_rate, v60_dur), error = function(e) e), "error"),
      "stock vaso60 needs the rate and the duration at the same time step")
# dopa60 with this `interval` and `max_interval`, loaded with `load` for its inputs. hirid has no
# items for them, so no data is needed.
v60_dict <- stock_dict[c("dopa60", "dopa_rate", "dopa_dur")]
v60_load <- function(own, interval, load, most = NULL, fails = FALSE) {
  v60_dict$dopa60$interval <- own
  v60_dict$dopa60$max_interval <- most
  cncpt <- ns$parse_dictionary(v60_dict, "hirid", "dopa60")[["dopa60"]]
  real <- get("load_one_concept_helper", envir = ns)
  put <- function(f) {
    unlockBinding("load_one_concept_helper", ns)
    assign("load_one_concept_helper", f, envir = ns)
    lockBinding("load_one_concept_helper", ns)
  }
  put(load)
  on.exit(put(real))
  if (fails) {
    try(ns$load_concepts(cncpt, interval = interval), silent = TRUE)
  } else {
    ns$load_concepts(cncpt, interval = interval)
  }
}
# The minutes of the time steps that the inputs of dopa60 are loaded at.
v60_steps <- function(own, interval = hours(1L), most = NULL) {
  steps <- list()
  v60_load(own, interval, function(x, name, aggregate, ..., interval, progress) {
    steps[[name]] <<- as.numeric(interval, units = "mins")
    data.frame()  # the callback fails, its result is not looked at
  }, most, fails = TRUE)
  unlist(steps)
}
stock_steps <- v60_steps("00:01:00")
check(identical(stock_steps, c(dopa_rate = 1, dopa_dur = 1)),
      "stock: `interval` holds for all inputs of a derived concept")
check(inherits(tryCatch(v60_steps(list(dopa_dur = "00:01:00")), error = function(e) e), "error"),
      "stock: `interval` cannot name an input")
stock_sc <- sc_run("")
check(identical(stock_sc$sofa_cardio, c(2L, 1L, 3L, 4L, 4L, 2L)), "stock sofa_cardio: score")

# 12. norepi_equiv -----------------------------------------------------------
# Hourly rates of stay 1, NA is a recorded step without a value. Gives the total per hour.
ne_drugs <- c("epi", "norepi", "dopa", "adh", "phn")
ne_run <- function(...) {
  given <- list(...)
  args <- lapply(ne_drugs, function(drug) {
    rate <- as.numeric(given[[drug]])
    cols <- list(id = rep(1L, length(rate)), time = hours(seq_along(rate) - 1), rate = rate)
    names(cols)[3L] <- paste0(drug, "_rate")
    do.call(ts_tbl, c(cols, list(index_var = "time", interval = hours(1L))))
  })
  names(args) <- paste0(ne_drugs, "_rate")
  res <- do.call(get("norepi_equiv", envir = ns), c(args, list(interval = hours(1L))))
  round(res$norepi_equiv[order(res$time)], 9)
}
ne_three <- list(norepi = c(0.3, 0.3, 0.3), epi = c(NA, 0.1, 0.1), adh = c(NA, NA, 0.02))
check(identical(do.call(ne_run, ne_three), c(0.3, 0.2, 0.1)),
      "stock norepi_equiv takes the median of the drugs")
stock_ne_src <- deparse(get("norepi_equiv", envir = ns))

# 14. id_value ---------------------------------------------------------------
# Patient 1 has the admissions 10 (stays 100 and 101) and 11 (no stay), patient 2 has the
# admission 20 (stay 200). Gives "id value" of a concept that reads one column, or the
# columns if the id or the value is missing.
id_dir <- file.path(tempdir(), "mimic_ids")
dir.create(id_dir)
at <- function(h) as.POSIXct("2100-01-01", tz = "UTC") + 3600 * h
write_tbl <- function(name, ...) {
  fst::write_fst(data.frame(...), file.path(id_dir, paste0(name, ".fst")))
}
write_tbl("patients", subject_id = 1:2, dob = at(c(-1e5, -2e5)), dod = at(c(NA, NA)))
write_tbl("admissions", subject_id = c(1L, 1L, 2L), hadm_id = c(10L, 11L, 20L),
          admittime = at(c(0, 100, 0)), dischtime = at(c(10, 110, 10)))
write_tbl("icustays", subject_id = c(1L, 1L, 2L), hadm_id = c(10L, 10L, 20L),
          icustay_id = c(100L, 101L, 200L), intime = at(c(1, 5, 2)), outtime = at(c(4, 9, 8)),
          los = c(3, 4, 6))
attach_src("mimic", data_dir = id_dir)
one_column <- function(table, val_var, id_type = "icustay", callback = "identity_callback",
                       ids = NULL) {
  itm <- item("mimic", table = table, val_var = val_var, callback = callback, class = "col_itm")
  res <- load_concepts(concept("own", itm, target = "id_tbl"), id_type = id_type,
                       patient_ids = ids, verbose = FALSE)
  if (ncol(res) != 2L) return(names(res))
  sort(paste(res[[id_var(res)]], res$own))
}
set_one <- "transform_fun(set_val(1))"
check(length(one_column("admissions", "hadm_id")) == 0L &&
        identical(one_column("icustays", "icustay_id"), "own") &&
        identical(one_column("icustays", "icustay_id", callback = set_one), "own"),
      "stock load_concepts loses the id or the rows if the value is an id")
no_id <- one_column("icustays", "los")

# 15. HiRID rates ------------------------------------------------------------
# Records of stay 1, which weighs 50 kg: minute, dose, infusion, status and unit. Gives
# "minute rate" of a concept with one item.
hirid_dir <- file.path(tempdir(), "hirid_rates")
dir.create(hirid_dir)
hirid_rates <- function(step, callback, at, dose, infusion = 1, status = 520, unit = "\u00b5g") {
  midnight <- as.POSIXct("2100-01-01", tz = "UTC")
  n <- length(at)
  part <- function(name, ...) {
    dir.create(file.path(hirid_dir, name), showWarnings = FALSE)
    for (k in 1:3) {  # the second and third part have no rows
      x <- data.frame(..., stringsAsFactors = FALSE)
      fst::write_fst(x[if (k == 1L) TRUE else 0L, ], file.path(hirid_dir, name, paste0(k, ".fst")))
    }
  }
  fst::write_fst(data.frame(patientid = 1L, admissiontime = midnight, sex = "F", age = 60L,
                            discharge_status = "alive"), file.path(hirid_dir, "general.fst"))
  part("pharma", patientid = rep(1L, n), pharmaid = rep(1L, n), givenat = midnight + 60 * at,
       enteredentryat = midnight + 60 * at, givendose = dose, cumulativedose = dose,
       fluidamount_calc = dose, cumulfluidamount_calc = dose, doseunit = rep_len(unit, n),
       route = rep("iv", n), infusionid = as.integer(rep_len(infusion, n)), typeid = rep(1L, n),
       subtypeid = rep(1L, n), recordstatus = as.integer(rep_len(status, n)))
  attach_src("hirid", data_dir = hirid_dir)
  weight <- ns$as_id_tbl(data.table::data.table(patientid = 1L, weight = 50), "patientid")
  key <- ns$digest("weight", "hirid", "icustay", mins(step), NULL)
  assign(key, weight, envir = ns$add_concept_env)
  on.exit(rm(list = key, envir = ns$add_concept_env))
  itm <- item("hirid", table = "pharma", sub_var = "pharmaid", ids = 1L, grp_var = "infusionid",
              callback = callback, class = "sel_itm")
  res <- load_concepts(concept("own", itm), interval = mins(step), aggregate = FALSE,
                       verbose = FALSE)
  res <- res[order(res[[index_var(res)]]), ]
  paste(as.numeric(res[[index_var(res)]], units = "mins"), round(res$own, 3))
}
by_hour <- function() {
  c(hirid_rates(60, "hirid_rate", c(0, 10, 75), c(0, 20, 130)),
    hirid_rates(60, "hirid_rate_kg", c(0, 10, 75), c(0, 20, 130)))
}
check(identical(by_hour(), c("0 0.333", "60 2.167", "0 0.007", "60 0.043")) &&
        identical(hirid_rates(5, "hirid_rate", c(0, 10), c(0, 20))[1:3], c("0 0", "5 0", "10 4")),
      "stock hirid_rate divides a dose by the time step")

# 2./3./4. patched -----------------------------------------------------------
source(patch_file)
source(vaso_patch_file)
source(mg_patch_file)
source(def_patch_file)
for (p in c("dict_replace", "sofa_resp", "sofa_cardio", "rec_cncpt_init", "rec_cncpt_load",
            "vaso60")) {
  check(identical(.pricu_fingerprint(.pricu_current(pricu_ricu_patches[[p]], ns)),
                  pricu_ricu_patches[[p]]$stock_md5),
        sprintf("stock fingerprint of %s matches the pinned stock_md5", p))
}
check(identical(stock_rd_fp, pricu_ricu_patches$mg_eicu$stock_md5),
      "stock read_dictionary fingerprint matches the pinned stock_md5")
stock_aumc <- utils::getS3method("load_difftime", "aumc_tbl", envir = ns)
check(identical(stock_vi_fp, pricu_ricu_patches$vaso_ind$stock_md5),
      "stock vaso_ind fingerprint matches the pinned stock_md5")
check(identical(stock_u24_fp, pricu_ricu_patches$urine24$stock_md5),
      "stock urine24 fingerprint matches the pinned stock_md5")
ALL <- c("trunc_time", "create_intervals", "aumc_origin", "merge_ranges", "fill_gaps", "urine24",
         "vaso_ind", "norepi_equiv", "id_value", "mg_eicu", "dict_replace", "sofa_resp", "sofa_cardio",
         "rec_cncpt_init", "rec_cncpt_load", "vaso60")
pricu_register_ricu_patches(ALL)
pricu_register_ricu_patches(ALL)  # idempotent
check(isTRUE(pricu_assert_ricu_patches(ALL)),
      "all patches active after (repeated) registration")

check(identical(seg_hours(x1h), c(0, 5, 0, 0)), "patched: 1 h grid capped at 6 h")
check(identical(seg_hours(x30), c(0.5, 5.5, 0.5, 0.5)), "patched: 30 min grid capped at 6 h")
ci_gap <- list(hour = c(1, 20), rate = 1:2, grp = "a")
ci_same <- list(hour = c(0, 0.25, 0.5, 1), rate = 1:4, grp = "a")
ci_two <- list(hour = c(0, 8, 0, 2), rate = c(1, 2, 10, 20), grp = c("a", "a", "b", "b"))
for (w in list(
  list("one infusion", ci_one, 1, paste("a", 0:9, rep(1:4, c(3, 2, 4, 1)))),
  list("one infusion", ci_one, 2, paste("a", c(0, 2, 4, 6, 8), c(1, 2, 3, 3, 4))),
  list("one infusion", ci_one, 4, paste("a", c(0, 4, 8), c(2, 3, 4))),
  list("one infusion", ci_one, 6, paste("a", c(0, 6), c(3, 4))),
  list("one infusion", ci_one, 8, paste("a", c(0, 8), c(3, 4))),
  list("a gap above six hours", ci_gap, 1, paste("a", c(1:6, 20), rep(1:2, c(6, 1)))),
  list("a gap above six hours", ci_gap, 2, paste("a", c(0, 2, 4, 20), c(1, 1, 1, 2))),
  list("a gap above six hours", ci_gap, 8, paste("a", c(0, 16), 1:2)),
  list("several records in one step", ci_same, 1, paste("a", 0:1, 3:4)),
  list("several records in one step", ci_same, 2, "a 0 4"),
  list("two infusions at once", ci_two, 2,
       c(paste("a", c(0, 2, 4, 8), c(1, 1, 1, 2)), "b 0 10", "b 2 20")),
  list("two infusions at once", ci_two, 8, c("a 0 1", "a 8 2", "b 0 20"))
)) {
  check(identical(rates(w[[2L]], w[[3L]]), sort(w[[4L]])),
        sprintf("patched create_intervals at %g h: %s", w[[3L]], w[[1L]]))
}
check(identical(seg_hours(x1h, max_len = hours(24L)), c(0, 8, 0, 0)),
      "patched: gaps below max_len unchanged")
tt <- get("trunc_time", envir = ns)
check(identical(as.numeric(tt(hours(c(-2, 3, 9)), 0L, hours(6L)), units = "hours"), c(0, 3, 6)),
      "patched trunc_time clamps to [min, max]")

p_mr <- ns$merge_ranges(mk_mr(), "time", "end", mins(5L))
check(nrow(p_mr) == 1L && identical(as.numeric(p_mr$time), 0) && identical(as.numeric(p_mr$end), 120),
      "patched merge_ranges merges the chain transitively -> [0,120]")
sep <- ts_tbl(id = c(1L, 1L), time = mins(c(0, 40)), end = mins(c(30, 60)), interval = mins(1L),
              index_var = "time")
check(nrow(ns$merge_ranges(sep, "time", "end", mins(5L))) == 2L,
      "patched merge_ranges keeps episodes further apart than max_gap separate")
p_fg <- ns$fill_gaps(mk_fg())
check(identical(as.numeric(p_fg$time), c(2, 3, 4)) && identical(sum(!is.na(p_fg$val)), 2L),
      "patched fill_gaps grid spans min..max (2,3,4 h) and keeps both observations")

# 8b. patched urine24 -------------------------------------------------------
pat_u24 <- get("urine24", envir = ns)
check(!identical(fp(pat_u24), stock_u24_fp) && identical(names(formals(pat_u24)), names(formals(stock_u24))),
      "patched urine24 live in the namespace, same signature")
# identical to stock except the single collapse() call: full formals and deparsed body
u24_call <- "limits <- collapse(res)"
stock_u24_src <- deparse(stock_u24)
check(sum(grepl(u24_call, stock_u24_src, fixed = TRUE)) == 1L,
      "stock urine24 has exactly one 'limits <- collapse(res)' line")
check(identical(formals(pat_u24), formals(stock_u24)) &&
        identical(deparse(pat_u24),
                  sub(u24_call, "limits <- collapse(res, as_win_tbl = FALSE)", stock_u24_src,
                      fixed = TRUE)),
      "patched urine24 == stock urine24 with only that collapse() call changed (formals and body)")
p_u24 <- u24_run(pat_u24, 1:4)
check(identical(p_u24$id, 1:4) && identical(p_u24$lo, c(0, 2, -2, 12)) &&
        identical(p_u24$hi, c(40, 60, 30, 20)) && identical(p_u24$n, c(41L, 59L, 33L, 9L)),
      "patched urine24 grid spans min..max per stay (late start kept, no overhang, short stay kept)")
check(isTRUE(all.equal(u24_run(pat_u24, c(1L, 3L)), p_u24[p_u24$id %in% c(1L, 3L), ],
                       check.attributes = FALSE)),
      "patched urine24: a stay's grid does not depend on the other stays in the table")
p_val <- pat_u24(urine = do.call(rbind, u24_stays[1:2]), interval = hours(1L))
check(isTRUE(all.equal(p_val[id == 1L & time == hours(40)]$urine24, 5 * 24)),
      "patched urine24: constant 5 ml/h gives 120 ml/24 h at the last grid point")

check(identical(vapply(other_methods,
                       function(k) fp(utils::getS3method("load_difftime", k, envir = ns)), ""),
                other_before),
      "load_difftime methods of eicu/mimic/hirid/miiv untouched")

# aumc_origin with mocked loaders: ids 1 (origin 0 ms) and 2 (origin 90500 ms)
mock <- function(fun, id_col, origins) {
  env <- new.env(parent = ns)
  env$warn_dots <- function(...) invisible(NULL)
  env$load_eiau <- function(x, rows, cols, id_hint, time_vars, mins_fun) {
    dat <- data.table::data.table(id = c(1L, 1L, 2L, 2L, 2L),
                                  measuredat = mins_fun(c(0, 60000, 90500, 150500, 30500)),
                                  value = 1:5)
    data.table::setnames(dat, "id", id_col)
    as_id_tbl(dat, id_vars = id_col)
  }
  env$id_origin <- function(x, id, origin_name = NULL, copy = TRUE) {
    res <- data.table::data.table(id = c(1L, 2L), o = origins)
    data.table::setnames(res, c(id, origin_name))
    as_id_tbl(res, id_vars = id)
  }
  environment(fun) <- env
  fun(structure(list(), class = "aumc_tbl"), cols = c("measuredat", "value"),
      id_hint = id_col, time_vars = "measuredat")
}
pat <- mock(pricu_ricu_patches$aumc_origin$fun, "admissionid", c(0, 90500))
check(identical(as.numeric(pat$measuredat, units = "mins"), c(0, 1, 0, 1, -1)),
      "patched aumc: minutes relative to admittedat, floored (0 1 0 1 -1)")
check(identical(units(pat$measuredat), "mins") && identical(pat$value, 1:5),
      "patched aumc: difftime mins, row order and values kept")
sto <- mock(stock_aumc, "admissionid", c(0, 90500))
check(identical(as.numeric(sto$measuredat, units = "mins"), c(0, 1, 1, 2, 0)),
      "stock aumc: minutes relative to first admission (0 1 1 2 0)")
pid <- mock(pricu_ricu_patches$aumc_origin$fun, "patientid", c(0, 0))
check(identical(as.numeric(pid$measuredat, units = "mins"), c(0, 1, 1, 2, 0)),
      "patched aumc, patientid (origin 0): floor(ms / 60000)")

# 12b. patched norepi_equiv --------------------------------------------------
check(identical(deparse(get("norepi_equiv", envir = ns)),
                append(sub("aggregate(res)", "aggregate(res, total)", stock_ne_src, fixed = TRUE),
                       "    total <- agg_or_na(sum)", length(stock_ne_src) - 2L)),
      "patched norepi_equiv == stock norepi_equiv with only the aggregation changed")
check(identical(do.call(ne_run, ne_three), c(0.3, 0.4, 0.45)),
      "patched norepi_equiv adds up the drugs")
check(identical(ne_run(dopa = 15, phn = 1), 0.2), "patched norepi_equiv keeps the factors")
check(identical(ne_run(norepi = c(NA, 0.1), epi = c(NA, NaN)), c(NA, 0.1)),
      "patched norepi_equiv is missing only if every rate is")

# 14b. patched id_value ------------------------------------------------------
stays <- c(100, 101, 200)
check(identical(one_column("admissions", "hadm_id"), paste(stays, c(10, 10, 20))) &&
        identical(one_column("icustays", "hadm_id"), paste(stays, c(10, 10, 20))) &&
        identical(one_column("patients", "subject_id"), paste(stays, c(1, 1, 2))) &&
        identical(one_column("icustays", "icustay_id"), paste(stays, stays)),
      "load_concepts gives every stay the id of its admission, patient and stay")
check(identical(one_column("admissions", "hadm_id", "hadm"), paste(c(10, 11, 20), c(10, 11, 20))) &&
        identical(one_column("patients", "subject_id", "patient"), paste(1:2, 1:2)),
      "load_concepts keeps the id next to the value if they are the same")
check(identical(one_column("icustays", "icustay_id", callback = set_one), paste(stays, 1)) &&
        identical(one_column("admissions", "hadm_id", callback = set_one), paste(stays, 1)),
      "a callback changes the value and not the id")
check(identical(one_column("admissions", "hadm_id", ids = c(101L, 200L)), c("101 10", "200 20")),
      "load_concepts keeps to the chosen stays")
check(identical(one_column("icustays", "los"), no_id) && identical(no_id, paste(stays, c(3, 4, 6))),
      "load_concepts gives ricu's result if the value is no id")

# 15b. patched HiRID rates --------------------------------------------------
check(identical(by_hour(), c("0 2", "60 2", "0 0.04", "60 0.04")),
      "a HiRID rate by the hour goes by the time since the previous record")
run <- list(at = c(0, 10, 15), dose = c(0, 20, 5))
per_kg <- hirid_rates(5, "hirid_rate_kg", run$at, run$dose)
check(identical(hirid_rates(5, "hirid_rate", run$at, run$dose), c("0 2", "5 2", "10 1")) &&
        identical(hirid_rates(15, "hirid_rate", run$at, run$dose), "0 1.667") &&
        identical(per_kg, c("0 0.04", "5 0.04", "10 0.02")),
      "a HiRID rate at shorter steps goes by the same time")
check(identical(hirid_rates(60, "hirid_rate", c(0, 10, 20, 30), c(0, 20, 0, 10)), "0 1.5"),
      "a pause does not lower a HiRID rate")
check(identical(hirid_rates(10, "hirid_rate", c(0, 10), c(10, 10)), "0 2"),
      "a HiRID dose at the start counts with the next record")
single <- function(step, ...) hirid_rates(step, "hirid_rate", c(10, 20, 130), c(60, 120, 30), ...)
check(identical(single(60, status = 780), c("0 3", "120 0.5")) &&
        identical(single(5, status = 780), c("10 12", "20 24", "130 6")) &&
        identical(single(60, infusion = NA), single(60, status = 780)) &&
        identical(single(60, infusion = 1:3), single(60, status = 780)),
      "a single HiRID dose counts in its own step")
check(identical(hirid_rates(10, "hirid_rate", c(4, 5), c(0, 20)), "0 2"),
      "a HiRID infusion of one minute is a single dose")
check(identical(hirid_rates(10, "hirid_rate", c(0, 10, 20, 30), c(0, 0, 10, 60),
                            infusion = c(1, 2, 1, 2)), c("0 0.5", "10 3.5", "20 3")) &&
        identical(hirid_rates(10, "hirid_rate", c(0, 2, 10), c(0, 20, 10), infusion = c(1, 2, 1),
                              status = c(520, 780, 520)), "0 3"),
      "HiRID rates at the same time are added up")
check(identical(hirid_rates(10, "hirid_rate", c(0, 10, 20), c(0, NA, 10)), "10 1") &&
        identical(hirid_rates(10, "hirid_rate", c(0, 10, 20), c(0, 7, 10),
                              unit = c("\u00b5g", "mg", "\u00b5g")), "10 1"),
      "a HiRID dose that is missing or in another unit ends the time before it")

# 7b. patched vaso_ind ------------------------------------------------------
pat_vi <- get("vaso_ind", envir = ns)
check(!identical(fp(pat_vi), stock_vi_fp) && identical(names(formals(pat_vi)), names(formals(stock_vi))),
      "patched vaso_ind live in the namespace, same signature")
vi_rows <- function(x) paste(x$patientid, as.numeric(x$givenat, units = "hours"))
p_ph <- run_vi(pat_vi, "placeholder")
check(is_ts_tbl(p_ph) && all(p_ph$vaso_ind) &&
        setequal(vi_rows(p_ph), c(paste(1, 0:4), paste(2, c(0, 1, 3, 4, 5)))) &&
        nrow(p_ph) == 10L,
      "patched vaso_ind, hirid placeholder: norepi/dobu/epi from start to start + duration")
for (dopa in c("absent", "empty", "redundant")) {
  check(same_tbl(run_vi(pat_vi, dopa), p_ph), sprintf("patched (dopa_dur %s) == same result", dopa))
}
p_all <- run_vi(pat_vi, "data")
check(setequal(vi_rows(p_all),
               c(paste(1, c(0:4, 6, 7)), paste(2, c(0, 1, 3, 4, 5)), paste(3, 2:4))) &&
        nrow(p_all) == 15L,
      "patched with all four present: one row per hour of the four drugs")

# 9b. patched mg_eicu -----------------------------------------------------------
pat_dict <- ns$read_dictionary("concept-dict")
check(all(mg_cbs(pat_dict) == MG_FIXED),
      "patched read_dictionary(): eicu/eicu_demo mg items multiply mEq/L by 1.215")
reverted <- pat_dict
for (s in MG_SRCS) reverted$mg$sources[[s]][[1L]]$callback <- MG_STOCK
check(identical(reverted, stock_dict), "patched read_dictionary(): nothing else changes")
p_mg <- mg_convert(MG_FIXED)
check(isTRUE(all.equal(p_mg$val, c(2.43, 1.944, 2))) && all(p_mg$unit == "mg/dL"),
      "patched mg callback: 2 mEq/L -> 2.43 mg/dL, 1.6 mEq/L -> 1.944 mg/dL, mg/dL kept")
odd <- tempfile("cfg")
dir.create(odd)
jsonlite::write_json(list(mg = list(sources = list(eicu = list(list(
  ids = "magnesium", table = "lab", sub_var = "labname", callback = "not_the_stock_callback"))))),
  file.path(odd, "concept-dict.json"), auto_unbox = TRUE)
err <- tryCatch(ns$read_dictionary("concept-dict", odd), error = function(e) e)
check(inherits(err, "error") && grepl("mg_eicu", conditionMessage(err)),
      "patched read_dictionary() stops when an eicu mg item lacks the stock callback")

# 11b. patched functions of ricu_patch_definitions.R ---------------------------------
def_dict <- ns$read_dictionary("concept-dict", def_dir)
check(identical(def_dict$map, new_map), "patched: the later full definition replaces ricu's")
check(identical(def_dict$hr$sources$eicu[[1L]]$ids, "x") &&
        identical(def_dict$hr[names(def_dict$hr) != "sources"],
                  pat_dict$hr[names(pat_dict$hr) != "sources"]) &&
        setequal(names(def_dict$hr$sources), names(pat_dict$hr$sources)),
      "patched: a sources-only entry still only changes these sources")
check(identical(def_dict$na, replace(pat_dict$na, "max", 200L)),
      "patched: an entry with a limit only changes this limit")
temp_rest <- setdiff(names(pat_dict$temp$sources), "eicu")
check(identical(def_dict$temp$min, 28L) && identical(def_dict$temp$unit, c("C", "F")) &&
        identical(def_dict$temp$max, pat_dict$temp$max) &&
        identical(def_dict$temp$sources$eicu[[1L]]$ids, "x") &&
        identical(def_dict$temp$sources[temp_rest], pat_dict$temp$sources[temp_rest]),
      "patched: an entry with limits, a unit and a source keeps the rest of the concept")
rest <- setdiff(names(pat_dict), c("map", "hr", "na", "temp"))
check(identical(def_dict[rest], pat_dict[rest]) && setequal(names(def_dict), names(pat_dict)),
      "patched: no other concept changes")
p_sr <- sr_run()
check(identical(as.numeric(p_sr$time), as.numeric(0:4)) &&
        identical(p_sr$sofa_resp, c(3L, 2L, 2L, 1L, 0L)),
      "patched sofa_resp: 3 points only in hours with ventilation, 0 without pafi")
check(identical(sc_run("_"), stock_sc), "patched sofa_cardio: the same score from the `_*60` rates")
check(identical(v60_steps("00:01:00"), stock_steps) &&
        identical(v60_steps(NULL, hours(2L)), c(dopa_rate = 120, dopa_dur = 120)),
      "patched: a plain `interval` and none still hold for all inputs")
check(identical(v60_steps(list(dopa_dur = "00:01:00")), c(dopa_rate = 60, dopa_dur = 1)),
      "patched: `interval` can name an input, the other follows the caller")
check(inherits(tryCatch(v60_steps(list(epi_dur = "00:01:00")), error = function(e) e), "error"),
      "patched: `interval` can only name inputs")
v60_own <- list(dopa_dur = "00:01:00")
check(identical(v60_steps(v60_own, hours(2L), "01:00:00"), c(dopa_rate = 60, dopa_dur = 1)) &&
        identical(v60_steps(v60_own, mins(30L), "01:00:00"), c(dopa_rate = 30, dopa_dur = 1)) &&
        identical(v60_steps("00:01:00", hours(2L), "01:00:00"), stock_steps),
      "patched: `max_interval` holds for the inputs without an `interval`, if the caller's is longer")
v60_max <- v60_dict
v60_max$dopa60$max <- 50
check(is.null(ns$parse_dictionary(v60_max, "hirid", "dopa60")[["dopa60"]][["max_interval"]]),
      "patched: the limit `max` of a derived concept is no `max_interval`")
# unequal hourly rates, a longer step takes their median
v60_hours <- function(x, name, aggregate, ..., interval, progress) {
  if (name == "dopa_dur") {
    return(ts_tbl(id = 1L, time = mins(0), dopa_dur = mins(230), index_var = "time",
                  interval = mins(1L)))
  }
  rate <- ts_tbl(id = rep(1L, 4L), time = hours(0:3), dopa_rate = c(1, 5, 2, 3),
                 interval = hours(1L))
  aggregate(change_interval(rate, interval), "median")
}
check(identical(v60_load(v60_own, hours(2L), v60_hours, "01:00:00")$dopa60, c(5, 3)) &&
        identical(v60_load(v60_own, hours(2L), v60_hours)$dopa60, c(3, 2.5)),
      "patched: with `max_interval`, vaso60 gives the highest hourly rate at a step of two hours")
check(identical(v60_run(v60_rate, v60_dur)$norepi60, c(1, 2, 3, 9, 10, 17, 18)),
      "patched vaso60: the rate of the hours of an administration of at least one hour")
minutes <- function(step, n) {
  ts_tbl(id = rep(1L, n), time = mins(step * (seq_len(n) - 1)),
         norepi_rate = as.numeric(seq_len(n) - 1), interval = mins(step))
}
check(identical(v60_run(minutes(1L, 240L), v60_dur)$norepi60, c(59, 119, 140)),
      "patched vaso60: with the rate by the minute as well, the highest one of the administration")
v60_break <- as_ts_tbl(data.table::data.table(id = 1L, time = mins(c(0, 69)),
                                              norepi_dur = mins(c(63, 70))),
                       "id", "time", mins(1L))
check(identical(v60_run(minutes(4L, 41L), v60_break, mins(4L))$norepi60, as.numeric(c(0:15, 17:34))),
      "patched vaso60: a break between two administrations stays")
v60_secs <- ts_tbl(id = rep(1L, 100L), time = secs(45 * (0:99)), norepi_rate = as.numeric(0:99),
                   interval = secs(45L))
v60_late <- as_ts_tbl(data.table::data.table(id = 1L, time = mins(1), norepi_dur = mins(69)),
                      "id", "time", mins(1L))
check(identical(v60_run(v60_secs, v60_late, secs(45L))$norepi60, as.numeric(1:93)),
      "patched vaso60: whole steps also below a minute")
# ricu's empty table of a concept without items holds a plain number
no_item <- as_ts_tbl(data.table::data.table(id = integer(0L), time = mins(integer(0L)),
                                            norepi_dur = numeric(0L)), "id", "time", mins(1L))
for (none in list(v60_dur[0L], no_item)) {
  p_none <- v60_run(v60_rate, none)
  check(is_ts_tbl(p_none) && nrow(p_none) == 0L && data_vars(p_none) == "norepi60",
        "patched vaso60: no administration")
}

# 11c. functions of ricu_patch_ext.R that are pricu's own ------------------------------
# 1 to 4 have no weight: female, male, another sex, no row of sex; 5 weighs 50 kg.
# The infusions of 2 and 5 record 60 kg, which counts for tables with such a weight only.
# 1 to 4 are no newborns: 1 has an age of 0, 2 is a month old, 3 and 4 have no age. 5 is a newborn
# with a weight.
ext <- new.env(parent = ns)
for (ex in parse(file.path(here, "ricu_patch_ext.R"), keep.source = FALSE)) {
  if (is.call(ex) && as.character(ex[[2L]])[1L] %in% c("pricu_ricu_ext_functions",
                                                       "pricu_ricu_ext_replace")) eval(ex, ext)
}
ext_fun <- function(name) {
  f <- ext$pricu_ricu_ext_functions[[name]]
  environment(f) <- ext
  f
}
known <- list(weight = id_tbl(id = 5L, weight = 50),
              `_infusion_weight` = id_tbl(id = c(2L, 5L), kg = c(60, 60)),
              sex = id_tbl(id = c(1:3, 5L), sex = c("Female", "Male", "Other", "Female")),
              `_age` = id_tbl(id = c(1:3, 5L), age = c(0, 1 / 12, NA, 0.01)))
ext$add_concept <- function(x, env, concept, var_name = concept) {
  merge(x, setNames(data.table::copy(known[[concept]]), c("id", var_name)), all.x = TRUE)
}
ext$add_weight <- ns$add_weight
environment(ext$add_weight) <- ext
rate <- function(callback, x, ...) {
  dat <- data.table::as.data.table(c(list(id = 1:5, time = hours(rep(0, 5L))), x))
  dat <- as_ts_tbl(dat, "id", "time", hours(1L))
  environment(callback) <- list2env(list(add_weight = ext$add_weight),
                                    parent = environment(callback))
  run <- function(f) {
    res <- f(data.table::copy(dat), val_var = "val", env = NULL, ...)
    res$val[match(1:5, res$id)]
  }
  list(stock = run(callback), assumed = run(ext_fun("with_assumed_weight")(callback)))
}
kg <- c(70, 80, 75, 75, 50)
stop <- hours(rep(0.5, 5L))
is_rate <- function(x, assumed, stock) {
  isTRUE(all.equal(x$assumed, assumed)) && isTRUE(all.equal(x$stock, stock))
}
need_kg <- function(x) replace(x, 1:4, NA)
aumc <- function(unit, per_kg) {
  rate(ns$aumc_rate_kg, list(val = rep(8.4, 5L), unit = unit, uom = "min", per_kg = per_kg,
                             stop = stop),
       unit_var = "unit", rel_weight = "per_kg", rate_uom = "uom", stop_var = "stop")
}
check(is_rate(aumc("mg", FALSE), 8400 / kg, need_kg(8400 / kg)) &&
        is_rate(aumc("mcg", TRUE), rep(8.4, 5L), rep(8.4, 5L)),
      "with_assumed_weight(aumc_rate_kg): by sex where it is missing, not for a rate per kg")
absolute <- function(per_kg, ...) {
  rate(ext_fun("aumc_rate_expand"), list(val = rep(8.4, 5L), unit = "mg", uom = "uur",
                                         per_kg = per_kg, stop = stop),
       unit_var = "unit", rate_uom = "uom", stop_var = "stop", ...)$stock
}
check(isTRUE(all.equal(absolute(TRUE, rel_weight = "per_kg"), need_kg(8.4 / 60 * kg))) &&
        isTRUE(all.equal(absolute(FALSE, rel_weight = "per_kg"), rep(8.4 / 60, 5L))) &&
        isTRUE(all.equal(absolute(TRUE), rep(8.4 / 60, 5L))),
      "aumc_rate_expand: a dose per kg times the weight, missing without a weight")
adm <- function(item, group) {
  x <- ts_tbl(id = seq_along(item), time = hours(0 * item), group = group, item = item,
              interval = hours(1L))
  ext_fun("hirid_admission_type")(x, "group", "item", NULL)$group
}
check(identical(adm(c(9990002, 9990004, 9990004, 1), c(98, 199, 999, 199)),
                c("Cardiovascular", "(Cardio)vascular surgical", "Other", "Other")) &&
        identical(adm(numeric(), numeric()), character()),
      "hirid_admission_type: the groups of both scores, another item, a source without a row")
hirid <- function(unit) {
  rate(ns$hirid_rate_kg, list(val = rep(504, 5L), unit = unit, grp = 1L),
       unit_var = "unit", grp_var = "grp")
}
check(is_rate(hirid("mg"), 8400 / kg, need_kg(8400 / kg)) &&
        is_rate(hirid("\u00b5g"), 8.4 / kg, need_kg(8.4 / kg)),
      "with_assumed_weight(hirid_rate_kg): by sex where it is missing")
eicu <- function(unit) {
  rate(ns$eicu_rate_kg(32), list(val = rep("8.4", 5L), drug = paste0("Drug (", unit, ")"),
                                 kg = NA_character_), sub_var = "drug", weight_var = "kg")
}
check(is_rate(eicu("mcg/min"), 8.4 / replace(kg, 2L, 60), 8.4 / replace(kg, 1:4, NA)) &&
        is_rate(eicu("mcg/kg/min"), rep(8.4, 5L), rep(8.4, 5L)),
      "with_assumed_weight(eicu_rate_kg(32)): of the stay's infusions, then by sex")
check(is_rate(rate(ns$sic_rate_kg, list(val = rep(8.4e-6, 5L), stop = stop), stop_var = "stop"),
              8.4 / kg, need_kg(8.4 / kg)),
      "with_assumed_weight(sic_rate_kg): by sex where it is missing")
check(is_rate(rate(ns$mimic_kg_rate, list(val = rep(8.4, 5L), unit = "mcgmin"), unit_var = "unit"),
              8.4 / kg, need_kg(8.4 / kg)),
      "with_assumed_weight(mimic_kg_rate): by sex where it is missing")
known$`_age` <- id_tbl(id = c(1L, 5L), age = c(0.08, 0.01))
check(is_rate(rate(ns$mimic_kg_rate, list(val = rep(8.4, 5L), unit = "mcgmin"), unit_var = "unit"),
              8.4 / replace(kg, 1L, 3), need_kg(8.4 / kg)),
      "with_assumed_weight(): 3 kg for a newborn without a weight")
# stay 5 weighs 50 kg, stay 4 has no weight; an infusion with its own weight takes that one
mv <- data.table::data.table(id = c(4L, 4L, 5L, 5L, 5L), time = hours(c(0, 2, 0, 2, 4)), val = 2,
                             unit = c(rep("mg/kg/hour", 4L), "mg/hour"), kg = c(80, NA, 80, NA, NA))
mv <- ext_fun("miiv_rate_no_weight")(as_ts_tbl(mv[, stop := time], "id", "time", hours(1L)),
                                     val_var = "val", unit_var = "unit", stop_var = "stop",
                                     weight_var = "kg", env = NULL)
mv <- mv[order(id, time)]
check(identical(mv$val, c(160, NA, 160, 100, 2)) && all(mv$unit == "mg/hour"),
      "miiv_rate_no_weight: the weight of the stay where the infusion has none")
# 1 has two records that overlap and tubes in the hours 1 and 3, 2 no tube, 3 only one before the
# start, 4 a record that ends before it starts
hourly <- function(id, time, ...) {
  as_ts_tbl(data.table::data.table(id = as.integer(id), time = hours(time), ...), "id", "time",
            hours(1L))
}
ext$repeat_until_stop <- ext_fun("repeat_until_stop")
ext$load_dictionary <- function(...) list(airway = list(items = lapply(1:4, function(i) list(ids = i))))
ext$load_concepts <- function(x, ...) {
  read_ids <<- unlist(x$airway$items)
  hourly(c(1, 1, 3), c(1, 3, 0), airway = c("a", "b", "a"))
}
ext$src_name <- ext$id_name_to_type <- function(...) NULL
records <- hourly(c(1, 1, 2, 3, 4), c(2, 0, 0, 1, 2), val = "other", stop = hours(c(5, 4, 0, NA, 1)))
tubes <- ext_fun("repeat_with_last")("airway", 2, 4)(records, val_var = "val", stop_var = "stop",
                                                     env = NULL)
tubes <- unique(tubes[order(id, time)], by = c("id", "time"))
check(identical(unname(read_ids), c(2L, 4L)),
      "repeat_with_last(): loads only the items with these ids")
check(identical(tubes$id, rep(1:3, c(6L, 1L, 1L))) &&
        identical(tubes$val, c("other", "a", "a", "b", "b", "b", "other", "other")),
      "repeat_with_last(): the last tube since the start, else the value of the record")
# infusion 1 has a start, an end and a dose, 2 no dose, 3 no end; 1 and 2 overlap; the last two rows
# have no id of an infusion
rows <- hourly(rep(1:2, c(6L, 3L)), c(0, 1, 2, 4, 7, 9, 3, 5, 8),
               val = c(NA, 0, 250, 0, 0, 90, 80, 60, 70),
               infusion = c(1L, 2L, 1L, 2L, 3L, 3L, 4L, NA, NA),
               status = c(524L, 524L, 776L, 776L, 524L, 520L, 776L, 524L, 776L))
spans <- ext_fun("hirid_until_end")(rows, val_var = "val", grp_var = "infusion", status_var = "status")
spans <- spans[order(infusion, time)]
check(identical(spans$infusion, rep(c(1:4, NA), c(3L, 4L, 2L, 1L, 2L))) &&
        identical(as.double(spans$time), c(0, 1, 2, 1, 2, 3, 4, 7, 9, 3, 5, 8)) &&
        identical(spans$val, c(250, 250, 250, 0, 0, 0, 0, 0, 90, 80, 60, 70)),
      "hirid_until_end(): the dose from the first to the last row, without an end the rows")
rates <- hourly(c(1, 1, 1, 1), 0:3, val = c(0, 2, NA, 5))
ext$drop_zeros <- ext_fun("drop_zeros")
limited <- ns$combine_callbacks(ext_fun("drop_zero_steps"), transform_fun(ext_fun("clip_upper")(3)))
check(identical(ext_fun("drop_zeros")(c(0, 2, NA, 5)), c(NA, 2, NA, 5)) &&
        identical(limited(rates, val_var = "val")$val, c(NA, 2, NA, 3)),
      "drop_zeros(), drop_zero_steps(): zeros are missing")
# 1 to 3 have an even, an odd and a single number of values, 4 an even number and a missing value
scores <- hourly(rep(1:4, c(4L, 3L, 1L, 3L)), rep(0, 11L),
                 rass = c(2, -4, -1, 1, 0, -3, -2, 4, 3, NA, 1))
gforce <- ext$pricu_ricu_ext_replace$dt_gforce$fun
environment(gforce) <- ns
by_fun <- function(f, fun) f(data.table::copy(scores), fun)$rass
check(identical(by_fun(gforce, "median_low"), c(-1, -2, 4, 1)) &&
        all(vapply(c("mean", "median", "min", "max", "sum", "prod", "var", "sd", "first", "last"),
                   function(fun) identical(by_fun(gforce, fun), by_fun(ns$dt_gforce, fun)), TRUE)),
      "dt_gforce: median_low is one of the values; the other aggregates as in ricu")
ext_ts <- function(name, val) {
  setNames(ts_tbl(id = 1:4, time = hours(rep(0, 4L)), val = val, interval = hours(1L)),
           c("id", "time", name))
}
p_map <- ext_fun("map_imputation")(sbp = ext_ts("sbp", c(120, 150, 400, NA)),
                                   dbp = ext_ts("dbp", c(60, NA, 400, NA)),
                                   map_raw = ext_ts("map_raw", c(NA, NA, NA, 75)),
                                   interval = hours(1L))
check(identical(p_map$id, c(1L, 4L)) && identical(p_map$map, c(80, 75)),
      "map: no rows without a value or above the limit")
p_age <- ext_fun("miiv_year_correction_callback")("_age", "age")(
  `_age` = id_tbl(id = 1:4, `_age` = c(50, 118, 119, 60)),
  `_admityear` = id_tbl(id = 1:3, `_admityear` = as.Date(rep("2152-06-01", 3L))),
  `_anchoryear` = id_tbl(id = 1:3, `_anchoryear` = rep(2150, 3L)))
check(identical(p_age$id, c(1L, 2L, 4L)) && identical(p_age$age, c(52, 120, 60)),
      "age: no rows above the limit")
# 5. package untouched -------------------------------------------------------
check(identical(unname(tools::md5sum(pkg_files)), unname(pkg_md5_before)),
      "installed ricu.rdb/.rdx unchanged")

# 6. wrapper end to end ------------------------------------------------------
wrapper <- file.path(here, "source_overrides", "mimic.R")
if (file.exists(wrapper)) {
  tgt <- tempfile(fileext = ".R")
  out <- file.path(tempdir(), "wrapper_out")
  writeLines(c(
    "a <- commandArgs(trailingOnly = TRUE)",
    "Sys.setenv(RICU_DATA_PATH = a[5])",
    "suppressPackageStartupMessages(library(ricu))",
    "tt <- get('trunc_time', envir = asNamespace('ricu'))",
    "cat('TARGET', as.numeric(tt(hours(9), 0L, hours(6L)), units = 'hours'), '\\n')",
    "u <- get('urine24', envir = asNamespace('ricu'))",
    "cat('URINE24', as.character(openssl::md5(paste(deparse(u), collapse = '\\n'))), '\\n')"
  ), tgt)
  rscript <- file.path(R.home("bin"), "Rscript")
  res <- system2(rscript, c(shQuote(wrapper), shQuote(tgt), "unused", "mimic", shQuote(out),
                            "1", shQuote(Sys.getenv("RICU_DATA_PATH"))),
                 stdout = TRUE, stderr = TRUE)
  check(any(grepl("^TARGET 6", res)), "wrapper: target script sees patched trunc_time")
  u24_wrapped <- sub("^URINE24 ([0-9a-f]+).*$", "\\1", grep("^URINE24 ", res, value = TRUE))
  check(identical(u24_wrapped, .pricu_fingerprint(.pricu_patched(pricu_ricu_patches$urine24))),
        "wrapper: target script sees patched urine24")
  check(file.exists(file.path(out, "mimic", sprintf("_ricu_patches_1h_%s.json",
                                                    sub("\\.R$", "", basename(tgt))))),
        "wrapper: provenance JSON written")
} else {
  cat("skip wrapper end-to-end (no source_overrides/mimic.R installed)\n")
}

# In a load hook R would go on after an error.
script <- tempfile(fileext = ".R")
writeLines(c(
  sprintf("source(%s)", deparse(file.path(here, "ricu_patches.R"))),
  "pricu_ricu_patches$fill_gaps$stock_md5 <- 'another'",
  "pricu_register_ricu_patches('fill_gaps')",
  "suppressPackageStartupMessages(library(ricu))",
  "cat('WENT ON\\n')"
), script)
res <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), shQuote(script),
                                stdout = TRUE, stderr = TRUE))
check(identical(attr(res, "status"), 1L) && any(grepl("fingerprint mismatch", res)) &&
        !any(grepl("WENT ON", res)),
      "another version of a function ends the process when ricu loads")

# vaso_ind is applied by every wrapper.
vi_wrap <- function(src) {
  wrapper <- file.path(here, "source_overrides", sprintf("%s.R", src))
  if (!file.exists(wrapper)) return(NULL)
  tgt <- tempfile(fileext = ".R")
  writeLines(c(
    "a <- commandArgs(trailingOnly = TRUE)",
    "Sys.setenv(RICU_DATA_PATH = a[5])",
    "suppressPackageStartupMessages(library(ricu))",
    "f <- get('vaso_ind', envir = asNamespace('ricu'))",
    "cat('VASO', as.character(openssl::md5(paste(deparse(f), collapse = '\\n'))), '\\n')"
  ), tgt)
  rscript <- file.path(R.home("bin"), "Rscript")
  res <- system2(rscript, c(shQuote(wrapper), shQuote(tgt), "unused", src,
                            shQuote(file.path(tempdir(), "wrapper_out")), "1",
                            shQuote(Sys.getenv("RICU_DATA_PATH"))),
                 stdout = TRUE, stderr = TRUE)
  sub("^VASO ([0-9a-f]+).*$", "\\1", grep("^VASO ", res, value = TRUE))
}
vi_patched_fp <- .pricu_fingerprint(.pricu_patched(pricu_ricu_patches$vaso_ind))
for (src in c("hirid", "mimic", "miiv")) {
  h <- vi_wrap(src)
  if (is.null(h)) {
    cat(sprintf("skip vaso_ind wrapper check (no source_overrides/%s.R installed)\n", src))
  } else {
    check(identical(h, vi_patched_fp),
          sprintf("%s wrapper: target script sees patched vaso_ind", src))
  }
}

# mg_eicu is applied by the eicu and eicu_demo wrappers only (source-scoped file).
mg_wrap <- function(src) {
  wrapper <- file.path(here, "source_overrides", sprintf("%s.R", src))
  if (!file.exists(wrapper)) return(NULL)
  tgt <- tempfile(fileext = ".R")
  writeLines(c(
    "a <- commandArgs(trailingOnly = TRUE)",
    "Sys.setenv(RICU_DATA_PATH = a[5])",
    "suppressPackageStartupMessages(library(ricu))",
    "d <- get('read_dictionary', envir = asNamespace('ricu'))('concept-dict')",
    "cat('MG', d$mg$sources$eicu[[1]]$callback, '\\n')"
  ), tgt)
  rscript <- file.path(R.home("bin"), "Rscript")
  res <- system2(rscript, c(shQuote(wrapper), shQuote(tgt), "unused", src,
                            shQuote(file.path(tempdir(), "wrapper_out")), "1",
                            shQuote(Sys.getenv("RICU_DATA_PATH"))),
                 stdout = TRUE, stderr = TRUE)
  sub("^MG (.*) $", "\\1", grep("^MG ", res, value = TRUE))
}
if (!is.null(mg_wrap("eicu"))) {
  for (s in MG_SRCS) {
    check(identical(mg_wrap(s), MG_FIXED), sprintf("%s wrapper: target script sees the fixed mg callback", s))
  }
  check(identical(mg_wrap("mimic"), MG_STOCK), "mimic wrapper: mg callbacks stay stock")
} else {
  cat("skip mg_eicu wrapper checks (no source_overrides/eicu.R installed)\n")
}

# 10. sic: own R process (stock namespace), synthetic SICdb source -------------
sic_res <- system2(file.path(R.home("bin"), "Rscript"),
                   shQuote(file.path(here, "test_ricu_patches_sic.R")),
                   stdout = TRUE, stderr = TRUE)
cat(paste0("     [sic] ", sic_res), sep = "\n")
check(any(grepl("^ricu_patches sic self-test: [0-9]+ checks passed", sic_res)),
      "sic self-test (test_ricu_patches_sic.R, own process) passed")

# The sic patches are applied by the sic wrapper only (source-scoped files).
sic_wrap <- function(src) {
  wrapper <- file.path(here, "source_overrides", sprintf("%s.R", src))
  if (!file.exists(wrapper)) return(NULL)
  tgt <- tempfile(fileext = ".R")
  writeLines(c(
    "a <- commandArgs(trailingOnly = TRUE)",
    "Sys.setenv(RICU_DATA_PATH = a[5])",
    "suppressPackageStartupMessages(library(ricu))",
    "ns <- asNamespace('ricu')",
    "h <- function(f) as.character(openssl::md5(paste(deparse(f), collapse = '\\n')))",
    "cat('SIC', h(utils::getS3method('id_win_helper', 'sic_env', envir = ns)),",
    "    h(utils::getS3method('load_difftime', 'sic_tbl', envir = ns)),",
    "    h(get('sic_dur', envir = ns)), h(get('qsofa_score', envir = ns)), '\\n')"
  ), tgt)
  res <- system2(file.path(R.home("bin"), "Rscript"),
                 c(shQuote(wrapper), shQuote(tgt), "unused", src,
                   shQuote(file.path(tempdir(), "wrapper_out")), "1",
                   shQuote(Sys.getenv("RICU_DATA_PATH"))),
                 stdout = TRUE, stderr = TRUE)
  strsplit(sub("^SIC (.*) $", "\\1", grep("^SIC ", res, value = TRUE)), " ")[[1L]]
}
if (!is.null(sic_wrap("sic"))) {
  source(file.path(here, "ricu_patch_sic.R"))
  source(file.path(here, "ricu_patch_sic_windows.R"))
  sic_fps <- function(state) {
    vapply(c("sic_win", "sic_origin", "sic_dur", "qsofa_empty"), function(p) {
      if (identical(state, "patched")) .pricu_fingerprint(.pricu_patched(pricu_ricu_patches[[p]]))
      else pricu_ricu_patches[[p]]$stock_md5
    }, "", USE.NAMES = FALSE)
  }
  check(identical(sic_wrap("sic"), sic_fps("patched")),
        "sic wrapper: target script sees patched sic_win, sic_origin, sic_dur, qsofa_score")
  check(identical(sic_wrap("mimic"), sic_fps("stock")),
        "mimic wrapper: sic time frame, sic_dur and qsofa_score stay stock")
} else {
  cat("skip sic wrapper checks (no source_overrides/sic.R installed)\n")
}

# 12. age without the MIMIC-IV parts, through a wrapper ---------------------------
wrapper <- file.path(here, "source_overrides", "eicu.R")
if (file.exists(wrapper)) {
  tgt <- tempfile(fileext = ".R")
  writeLines(c(
    "suppressPackageStartupMessages(library(ricu))",
    "none <- function(x) setNames(id_tbl(id_var = integer(), val = numeric()), c('id_var', x))",
    "dat <- list(`_admityear` = none('_admityear'), `_anchoryear` = none('_anchoryear'),",
    "            `_age` = id_tbl(stay = 1:2, `_age` = c(50, 61)))",
    "res <- miiv_year_correction_callback('_age', 'age')(dat, interval = hours(1L))",
    "cat('AGE', res$age, '\\n')"
  ), tgt)
  res <- system2(file.path(R.home("bin"), "Rscript"),
                 c(shQuote(wrapper), shQuote(tgt), "unused", "eicu",
                   shQuote(file.path(tempdir(), "wrapper_out")), "1",
                   shQuote(Sys.getenv("RICU_DATA_PATH"))),
                 stdout = TRUE, stderr = TRUE)
  check(any(grepl("^AGE 50 61", res)), "eicu wrapper: age loads where only _age has rows")
} else {
  cat("skip age wrapper check (no source_overrides/eicu.R installed)\n")
}

# 13. the whole dictionary, through a wrapper ---------------------------------------
wrapper <- file.path(here, "source_overrides", "mimic.R")
if (file.exists(wrapper)) {
  tgt <- tempfile(fileext = ".R")
  writeLines(c(
    "suppressPackageStartupMessages(library(ricu))",
    "ns <- asNamespace('ricu')",
    "dict <- ns$read_dictionary('concept-dict')",
    "derived <- names(Filter(function(x) identical(x$class, 'rec_cncpt'), dict))",
    "fails <- function(x) inherits(try(ns$parse_dictionary(dict, 'none', x), TRUE), 'try-error')",
    "cat('DERIVED', length(derived) > 0L, Filter(fails, derived), '\\n')"
  ), tgt)
  res <- system2(file.path(R.home("bin"), "Rscript"),
                 c(shQuote(wrapper), shQuote(tgt), "unused", "mimic",
                   shQuote(file.path(tempdir(), "wrapper_out")), "1",
                   shQuote(Sys.getenv("RICU_DATA_PATH"))),
                 stdout = TRUE, stderr = TRUE)
  read <- grep("^DERIVED ", res, value = TRUE)
  check(any(grepl("^DERIVED TRUE *$", read)),
        paste("wrapper: ricu can read every derived concept", sub("^DERIVED TRUE *", "", read)))
} else {
  cat("skip dictionary check (no source_overrides/mimic.R installed)\n")
}

cat(sprintf("ricu_patches self-test: %d checks passed\n", n_ok))
