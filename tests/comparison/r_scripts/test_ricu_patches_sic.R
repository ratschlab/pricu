#!/usr/bin/env Rscript
#
# Self-test for the sic patches (ricu_patch_sic.R, ricu_patch_sic_windows.R) on
# SYNTHETIC data only (no credentialed data). Run by test_ricu_patches.R in its
# own R process, so that ricu's namespace starts stock (sic_dict and mg_eicu both
# patch read_dictionary and are never active together).
#
#   Rscript test_ricu_patches_sic.R            # from tests/comparison/r_scripts/
#
# Exits non-zero on the first failed check. Checks:
#   1. stock fingerprints match the pinned stock_md5 values
#   2. stock sic_dur gives one duration per stay across pauses; stock qsofa_score
#      fails when gcs has no rows (sic maps no gcs)
#   3. patched sic_dur / qsofa_score on synthetic tables
#   4. a synthetic SICdb source (tiny CSVs with SICdb's column names, written by
#      this script) imported and attached under the patches: config (names,
#      FieldID, rawdata not imported, patient start), id_windows, id_origin,
#      stay_windows, concept times at icustay and patient level, norepi_dur,
#      qsofa; items of one SICdb version
#   5. other load_difftime / id_win_helper methods untouched, package files
#      unchanged

this_file <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
here <- dirname(this_file)

Sys.setenv(RICU_DATA_PATH = file.path(tempdir(), "ricu_empty_sic"))
dir.create(Sys.getenv("RICU_DATA_PATH"), showWarnings = FALSE)
suppressPackageStartupMessages(library(ricu))
ns <- asNamespace("ricu")

n_ok <- 0L
check <- function(cond, what) {
  if (!isTRUE(cond)) stop("FAILED: ", what, call. = FALSE)
  n_ok <<- n_ok + 1L
  cat("ok  ", what, "\n")
}
fp <- function(f) as.character(openssl::md5(paste(deparse(f), collapse = "\n")))
num <- function(x) as.numeric(x, units = "mins")

pkg_files <- file.path(system.file(package = "ricu"), "R", c("ricu.rdb", "ricu.rdx"))
pkg_md5_before <- tools::md5sum(pkg_files)
other_ld <- c("eicu_tbl", "mimic_tbl", "hirid_tbl", "miiv_tbl", "aumc_tbl")
other_win <- c("eicu_env", "mimic_env", "hirid_env", "miiv_env", "aumc_env")
ld_before <- vapply(other_ld, function(k) fp(utils::getS3method("load_difftime", k, envir = ns)), "")
win_before <- vapply(other_win, function(k) fp(utils::getS3method("id_win_helper", k, envir = ns)), "")

source(file.path(here, "ricu_patches.R"))
source(file.path(here, "ricu_patch_sic.R"))
source(file.path(here, "ricu_patch_sic_windows.R"))
SIC <- c("sic_cfg", "sic_dict", "sic_import", "qsofa_empty", "sic_win", "sic_origin", "sic_dur")

# 1. stock fingerprints ---------------------------------------------------------
for (p in SIC) {
  check(identical(.pricu_fingerprint(.pricu_current(pricu_ricu_patches[[p]], ns)),
                  pricu_ricu_patches[[p]]$stock_md5),
        sprintf("stock fingerprint of %s matches the pinned stock_md5", p))
}

# 2. stock sic_dur / qsofa_score --------------------------------------------------
# norepi segments of one stay in minutes (after time conversion): three touching
# rate segments, a pause, two overlapping ones, a pause, one more.
dur_tbl <- function(stop_last = 51) {
  ts_tbl(caseid = rep(11L, 6L), offset = mins(c(0, 10, 20, 35, 38, 50)),
         offsetdrugend = mins(c(10, 20, 30, 40, 45, stop_last)), index_var = "offset",
         interval = mins(1L))
}
stock_dur <- get("sic_dur", envir = ns)
s_dur <- stock_dur(dur_tbl(), "norepi_dur", "offsetdrugend")
check(nrow(s_dur) == 1L && identical(num(s_dur$offset), 0) && identical(num(s_dur$norepi_dur), 51),
      "stock sic_dur: one duration per stay across pauses (0 -> 51 min)")

q_tbl <- function(nm, id, t, v) {
  a <- list(as.integer(id), hours(t), as.numeric(v))
  names(a) <- c("caseid", "offset", nm)
  do.call(ts_tbl, c(a, list(index_var = "offset", interval = hours(1L))))
}
# gcs as the nul_itm loader returns it: no rows, index column "index_var"
gcs_empty <- as_ts_tbl(data.table::data.table(caseid = integer(), index_var = hours(integer()),
                                             gcs = numeric()),
                       id_vars = "caseid", index_var = "index_var", interval = hours(1L))
q_args <- function(gcs) {
  list(gcs = gcs, sbp = q_tbl("sbp", c(1, 1, 2), c(0, 1, 0), c(90, 120, 130)),
       resp = q_tbl("resp", c(1, 2, 2), c(0, 0, 3), c(25, 10, 30)), interval = hours(1L))
}
# gcs rows at keys sbp/resp have anyway, above 13: no new row, no criterion met
gcs_neutral <- q_tbl("gcs", c(1, 2), c(0, 0), c(15, 15))
stock_q <- get("qsofa_score", envir = ns)
s_q <- tryCatch(do.call(stock_q, q_args(gcs_empty)), error = function(e) e)
cat("     stock qsofa_score, empty gcs:", conditionMessage(s_q), "\n")
check(inherits(s_q, "error"), "stock qsofa_score errors when gcs has no rows (merge of an empty table)")
s_q_ref <- do.call(stock_q, q_args(gcs_neutral))
check(is_ts_tbl(s_q_ref) && nrow(s_q_ref) > 0L, "stock qsofa_score with a neutral gcs table works")

# 3. register and test the patched callbacks ---------------------------------------
pricu_register_ricu_patches(c("merge_ranges", "fill_gaps", "urine24", SIC))
pricu_register_ricu_patches(SIC)  # idempotent
check(isTRUE(pricu_assert_ricu_patches(SIC)), "sic patches active after (repeated) registration")

pat_dur <- get("sic_dur", envir = ns)
p_dur <- pat_dur(dur_tbl(), "norepi_dur", "offsetdrugend")
check(identical(num(p_dur$offset), c(0, 35, 50)) && identical(num(p_dur$norepi_dur), c(30, 10, 1)),
      "patched sic_dur: touching rows merge (0..30), overlapping merge (35..45), pause splits (50..51)")
p_na <- pat_dur(dur_tbl(NA), "norepi_dur", "offsetdrugend")
check(identical(num(p_na$offset), c(0, 35, 50)) && identical(num(p_na$norepi_dur)[1:2], c(30, 10)) &&
        is.na(p_na$norepi_dur[3L]),
      "patched sic_dur: a missing end starts no merge and gives a missing duration (as calc_dur)")
shuffled <- dur_tbl()[c(6, 2, 4, 1, 5, 3), ]
check(identical(num(pat_dur(shuffled, "norepi_dur", "offsetdrugend")$norepi_dur), c(30, 10, 1)),
      "patched sic_dur: result independent of row order")
two <- rbind(dur_tbl(), ts_tbl(caseid = 12L, offset = mins(5), offsetdrugend = mins(7),
                                index_var = "offset", interval = mins(1L)))
p_two <- pat_dur(two, "norepi_dur", "offsetdrugend")
check(identical(p_two$caseid, c(11L, 11L, 11L, 12L)) && identical(num(p_two$norepi_dur), c(30, 10, 1, 2)),
      "patched sic_dur: infusions are formed per stay")
grp <- ts_tbl(caseid = rep(11L, 3L), drug = c(1L, 2L, 1L), offset = mins(c(0, 10, 10)),
              offsetdrugend = mins(c(10, 20, 15)), index_var = "offset", interval = mins(1L))
p_grp <- pat_dur(grp, "dur", "offsetdrugend", grp_var = "drug")
check(identical(p_grp$drug, c(1L, 2L)) && identical(num(p_grp$dur), c(15, 10)),
      "patched sic_dur: grp_var keeps groups apart (drug 1: 0..15, drug 2: 10..20)")
p_empty <- pat_dur(dur_tbl()[0L, ], "norepi_dur", "offsetdrugend")
check(nrow(p_empty) == 0L && "norepi_dur" %in% colnames(p_empty), "patched sic_dur: no rows -> no rows")

pat_q <- get("qsofa_score", envir = ns)
p_q <- do.call(pat_q, q_args(gcs_empty))
check(is_ts_tbl(p_q) && identical(as.list(p_q), as.list(s_q_ref)) &&
        identical(meta_vars(p_q), meta_vars(s_q_ref)),
      "patched qsofa_score, empty gcs == stock with a neutral gcs table")
check(identical(p_q[caseid == 1L & offset == hours(0)]$qsofa, 2),
      "patched qsofa_score: sbp <= 100 and resp >= 22 give 2")
check(identical(as.list(do.call(pat_q, q_args(gcs_neutral))), as.list(s_q_ref)),
      "patched qsofa_score with all three non-empty == stock")

# 4. synthetic SICdb source ------------------------------------------------------
cfg <- ns$read_src_cfg("sic")[["sic"]]
check(identical(cfg$id_cfg$patient$start, "firstadmission") &&
        identical(cfg$id_cfg$icustay$start, "icuoffset") &&
        identical(cfg$id_cfg$icustay$end, "timeofstay") &&
        identical(cfg$id_cfg$patient$end, "offsetofdeath") &&
        identical(cfg$id_cfg$icustay$id, "caseid"),
      "sic_cfg: ricu names; patient start firstadmission, case icuoffset..timeofstay")
check(identical(cfg$tables$data_float_h$cols$rawdata$spec, "col_skip") &&
        identical(cfg$tables$data_ref$cols$fieldid$name, "FieldID") &&
        is.null(cfg$tables$data_ref$cols$customfieldid),
      "sic_cfg: rawdata col_skip, data_ref FieldID")
dct <- ns$read_dictionary("concept-dict")
check(identical(dct$norepi_dur$sources$sic[[1L]]$stop_var, "offsetdrugend") &&
        identical(dct$hr$sources$sic[[1L]]$sub_var, "dataid"),
      "sic_dict: sic items use ricu names")
check(is.null(dct$pt$sources$sic) && is.null(dct$rdw$sources$sic) &&
        !is.null(dct$pt$sources$mimic) && !is.null(dct$rdw$sources$mimic),
      "sic_dict: pt and rdw have no sic items, other sources keep theirs")

# Items of one version replace the plain ones when the raw files are of that version.
local({
  old <- Sys.getenv(c("RICU_CONFIG_PATH", "RICU_DATA_PATH"), unset = NA)
  on.exit(for (v in names(old)) {
    if (is.na(old[[v]])) Sys.unsetenv(v) else do.call(Sys.setenv, as.list(old[v]))
  })
  base <- file.path(tempdir(), "sic_versions")
  dir.create(file.path(base, "cfg"), recursive = TRUE)
  writeLines(paste0('{"hr": {"sources": {"sic@1.0.8": [{"ids": 9999, "table": "data_float_h", ',
                    '"sub_var": "DataID"}]}}}'), file.path(base, "cfg", "concept-dict.json"))
  Sys.setenv(RICU_CONFIG_PATH = file.path(base, "cfg"))
  hr_of <- function(version, header) {
    Sys.setenv(RICU_DATA_PATH = file.path(base, version))
    raw <- file.path(base, version, "sic")
    dir.create(raw, recursive = TRUE)
    con <- gzfile(file.path(raw, "cases.csv.gz"), "w")
    writeLines(header, con)
    close(con)
    ns$read_dictionary("concept-dict")$hr$sources
  }
  v6 <- hr_of("1.0.6", "CaseID,PatientID")
  v8 <- hr_of("1.0.8", "CaseID,HospitalStayDays")
  check(identical(v6$sic, dct$hr$sources$sic) && identical(v8$sic[[1L]]$ids, 9999L) &&
          identical(v8$sic[[1L]]$sub_var, "dataid") &&
          !any(grepl("@", c(names(v6), names(v8)), fixed = TRUE)),
        "sic_dict: items of 1.0.8 only with files of 1.0.8")
})

csv_cols <- function(tbl) vapply(cfg$tables[[tbl]]$cols, `[[`, character(1L), "name")
write_tbl <- function(dir, tbl, rows) {
  cols <- csv_cols(tbl)
  dat <- as.data.frame(stats::setNames(rep(list(NA), length(cols)), cols))[rep(1L, nrow(rows)), , drop = FALSE]
  for (cn in names(rows)) dat[[cn]] <- rows[[cn]]
  out <- file.path(dir, cfg$tables[[tbl]]$files)
  con <- gzfile(out, "w")
  utils::write.csv(dat, con, row.names = FALSE, na = "")
  close(con)
}
dd <- file.path(tempdir(), "sic_synth")
dir.create(dd, showWarnings = FALSE)
# Seconds since the case's first admission to a MetaVision ward. Patient 1 has a
# readmission one day (and 30 s) later, patient 2 two cases with the same
# OffsetAfterFirstAdmission and different death offsets, case 31 an ICUOffset
# after its TimeOfStay. Patient 4: case 41 reports a death but lacks ICUOffset,
# case 42 has ICUOffset and no death; the death still reaches case 42.
cases <- data.frame(
  CaseID = c(11L, 12L, 21L, 22L, 31L, 41L, 42L), PatientID = c(1L, 1L, 2L, 2L, 3L, 4L, 4L),
  OffsetAfterFirstAdmission = c(0, 86430, 0, 0, 0, 0, 0),
  ICUOffset = c(600, 0, 120, 0, 3000, NA, 120),
  TimeOfStay = c(7200, 3600, 3000, 1000, 1200, 3000, 3000),
  OffsetOfDeath = c(NA, 5000, 4000, 3000, NA, 5000, NA), WeightOnAdmission = 80000)
write_tbl(dd, "cases", cases)
med <- data.frame(
  id = 1:9, CaseID = c(rep(11L, 7L), 21L, 21L), PatientID = c(rep(1L, 7L), 2L, 2L),
  DrugID = c(rep(1562L, 7L), 1562L, 1L),
  Offset = c(600, 1200, 1800, 2700, 2900, 3600, NA, 100, 100),
  OffsetDrugEnd = c(1200, 1800, 2400, 3000, 3300, 3660, NA, 160, 160),
  IsSingleDose = 0L, Amount = 1, AmountPerMinute = 1e-6)
med <- med[!is.na(med$Offset), ]
write_tbl(dd, "medication", med)
brk <- cfg$tables$data_float_h$partitioning$breaks
fill_ids <- c(1L, setdiff(brk, c(708L, 719L)))   # one row in every other partition
dfh <- data.frame(
  CaseID = c(11L, 11L, 11L, 12L, 11L, 11L, rep(31L, length(fill_ids))),
  DataID = c(708L, 708L, 708L, 708L, 701L, 719L, fill_ids),
  Offset = c(30, 659, 6000, 90, 600, 600, rep(3000, length(fill_ids))),
  Val = c(80, 81, 82, 83, 90, 25, rep(1, length(fill_ids))))
dfh$id <- seq_len(nrow(dfh))
dfh$cnt <- 1L
dfh$RawData <- "0000803f"
write_tbl(dd, "data_float_h", dfh)
# ricu needs every table to count the source as available: one row each.
for (tb in setdiff(names(cfg$tables), c("cases", "medication", "data_float_h"))) {
  one <- data.frame(id = 1L)
  if ("CaseID" %in% csv_cols(tb)) one$CaseID <- 31L
  write_tbl(dd, tb, one[, intersect(names(one), csv_cols(tb)), drop = FALSE])
}
check(all(c("RawData", "Val") %in% names(utils::read.csv(gzfile(file.path(dd, "data_float_h.csv.gz")), nrows = 1L))),
      "synthetic data_float_h.csv.gz carries RawData")

imp <- tryCatch(suppressWarnings(import_src("sic", data_dir = dd, verbose = FALSE)),
                error = function(e) e)
check(!inherits(imp, "error"), paste("synthetic sic import under the patches:",
                                     if (inherits(imp, "error")) conditionMessage(imp) else "ok"))
attach_src("sic", data_dir = dd)
dfh_tbl <- as_src_tbl(as_src_env("sic"), "data_float_h")
check(!("rawdata" %in% colnames(dfh_tbl)) && "val" %in% colnames(dfh_tbl),
      "rawdata not imported, val kept")

win <- id_windows("sic")
data.table::setorderv(win, "caseid")
check(identical(id_vars(win), "caseid"), "id_windows keyed on caseid")
check(identical(num(win$caseid_start), rep(0, 7L)) &&
        identical(num(win$caseid_end), c(110, 60, 48, 16, -30, NA, 48)),
      "id_windows: case 0..floor((TimeOfStay - ICUOffset) / 60), missing without ICUOffset")
check(identical(num(win$patientid_start), c(-10, -1441, -2, 0, -50, NA, -2)),
      "id_windows: patient start floor(-(OAFA + ICUOffset) / 60), missing without ICUOffset")
check(identical(num(win$patientid_end), c(1513, 83, 64, 66, NA, NA, 81)),
      "id_windows: patient end at the latest death of the patient")
check(identical(num(win$patientid_end[win$caseid == 42L]), 81),
      "id_windows: a death reported by a case without ICUOffset still reaches its patient")

o_case <- id_origin("sic", "caseid")
data.table::setorderv(o_case, "caseid")
check(identical(as.numeric(o_case$icuoffset), c(600, 0, 120, 0, 3000, NA, 120)),
      "id_origin(caseid): ICUOffset in seconds")
o_pat <- id_origin("sic", "patientid")
check(nrow(o_pat) == 4L && anyDuplicated(o_pat$patientid) == 0L && all(o_pat[[2L]] == 0),
      "id_origin(patientid): one row per patient, origin 0")

sw <- stay_windows("sic", id_type = "patient", win_type = "icustay", interval = mins(1L))
data.table::setorderv(sw, "caseid")
check(identical(num(sw$start), c(10, 1441, 2, 0, 50, NA, 2)) &&
        identical(num(sw$end), c(120, 1501, 50, 16, 20, NA, 50)),
      "stay_windows(patient, icustay): each stay placed by OAFA + ICUOffset")

hr <- load_concepts("hr", "sic", interval = mins(1L), verbose = FALSE)
data.table::setorderv(hr, c("caseid", "offset"))
check(identical(hr$caseid, c(11L, 11L, 11L, 12L)) && identical(num(hr$offset), c(-10, 0, 90, 1)),
      "hr (icustay): floor((Offset - ICUOffset) / 60): 30 s -> -10, 659 s -> 0, 6000 s -> 90")
hr_p <- suppressWarnings(load_concepts("hr", "sic", interval = mins(1L), id_type = "patient",
                                       verbose = FALSE))
data.table::setorderv(hr_p, c("patientid", "offset"))
check(identical(hr_p$patientid, rep(1L, 4L)) && identical(num(hr_p$offset), c(0, 10, 100, 1442)) &&
        identical(as.numeric(hr_p$hr), c(80, 81, 82, 83)),
      "hr (patient): through the case onto the patient timeline (readmission at 1442)")

nd <- load_concepts("norepi_dur", "sic", interval = mins(1L), verbose = FALSE)
data.table::setorderv(nd, c("caseid", "offset"))
check(identical(nd$caseid, c(11L, 11L, 11L, 21L)) && identical(num(nd$offset), c(0, 35, 50, -1)) &&
        identical(num(nd$norepi_dur), c(30, 10, 1, 1)),
      "norepi_dur (icustay): one duration per infusion; rows before ICU admission round down")
nd_p <- suppressWarnings(load_concepts("norepi_dur", "sic", interval = mins(1L),
                                       id_type = "patient", verbose = FALSE))
data.table::setorderv(nd_p, c("patientid", "offset"))
check(identical(nd_p$patientid, c(1L, 1L, 1L, 2L)) && identical(num(nd_p$offset), c(10, 45, 60, 1)) &&
        identical(num(nd_p$norepi_dur), c(30, 10, 1, 1)),
      "norepi_dur (patient): medication attributed through caseid, not its PatientID column")

qs <- load_concepts("qsofa", "sic", interval = mins(1L), verbose = FALSE)
check(is_ts_tbl(qs) && identical(qs[caseid == 11L & offset == mins(0L)]$qsofa, 2),
      "qsofa on sic (no gcs mapping) loads: case 11 at 0 has qsofa 2")

# 5. untouched -----------------------------------------------------------------
check(identical(vapply(other_ld, function(k) fp(utils::getS3method("load_difftime", k, envir = ns)), ""),
                ld_before) &&
        identical(vapply(other_win, function(k) fp(utils::getS3method("id_win_helper", k, envir = ns)), ""),
                  win_before),
      "load_difftime / id_win_helper methods of the other sources untouched")
check(identical(unname(tools::md5sum(pkg_files)), unname(pkg_md5_before)),
      "installed ricu.rdb/.rdx unchanged")

cat(sprintf("ricu_patches sic self-test: %d checks passed\n", n_ok))
