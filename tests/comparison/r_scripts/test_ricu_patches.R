#!/usr/bin/env Rscript
#
# Self-test for ricu_patches.R on synthetic data only (no credentialed data).
#
#   Rscript test_ricu_patches.R            # from tests/comparison/r_scripts/
#
# Exits non-zero on the first failed check. Checks:
#   1. stock ricu shows the trunc_time bug (documents it; abort if ricu changed)
#   2. patched trunc_time caps create_intervals at max_len (1 h and 30 min grids)
#   3. patched aumc load_difftime subtracts the per-id origin (mocked inputs)
#   4. both patches are live in the namespace / S3 table; other load_difftime
#      methods are untouched
#   5. the installed ricu package files are byte-identical before and after
#   6. a generated source-override wrapper applies the patches end to end
#   7. vaso_ind (source-scoped, ricu_patch_vaso_ind.R): stock fails when a *_dur
#      sub-concept has no items for the source (hirid: dopa_dur); patched uses
#      the durations present and equals stock when all four are present; only
#      the hirid wrapper applies it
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

this_file <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
here <- dirname(this_file)
patch_file <- file.path(here, "ricu_patches.R")
vaso_patch_file <- file.path(here, "ricu_patch_vaso_ind.R")
mg_patch_file <- file.path(here, "ricu_patch_mg_eicu.R")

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
# Stock semantics kept by the patch: expand() takes the pmax duration column as the
# absolute END time (pricu's vaso_ind reproduces this), so (1,0h,2h) -> 0..2 h,
# (1,1h,3h) -> 1..3 h, (2,3h,1h) -> nothing.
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

# 2./3./4. patched -----------------------------------------------------------
source(patch_file)
source(vaso_patch_file)
source(mg_patch_file)
check(identical(stock_rd_fp, pricu_ricu_patches$mg_eicu$stock_md5),
      "stock read_dictionary fingerprint matches the pinned stock_md5")
stock_aumc <- utils::getS3method("load_difftime", "aumc_tbl", envir = ns)
check(identical(stock_vi_fp, pricu_ricu_patches$vaso_ind$stock_md5),
      "stock vaso_ind fingerprint matches the pinned stock_md5")
check(identical(stock_u24_fp, pricu_ricu_patches$urine24$stock_md5),
      "stock urine24 fingerprint matches the pinned stock_md5")
ALL <- c("trunc_time", "aumc_origin", "merge_ranges", "fill_gaps", "urine24", "vaso_ind",
         "mg_eicu")
pricu_register_ricu_patches(ALL)
pricu_register_ricu_patches(ALL)  # idempotent
check(isTRUE(pricu_assert_ricu_patches(ALL)),
      "all patches active after (repeated) registration")

check(identical(seg_hours(x1h), c(0, 5, 0, 0)), "patched: 1 h grid capped at 6 h")
check(identical(seg_hours(x30), c(0.5, 5.5, 0.5, 0.5)), "patched: 30 min grid capped at 6 h")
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

# 7b. patched vaso_ind ------------------------------------------------------
pat_vi <- get("vaso_ind", envir = ns)
check(!identical(fp(pat_vi), stock_vi_fp) && identical(names(formals(pat_vi)), names(formals(stock_vi))),
      "patched vaso_ind live in the namespace, same signature")
p_ph <- run_vi(pat_vi, "placeholder")
check(is_ts_tbl(p_ph) && nrow(p_ph) == 6L && identical(as.integer(table(p_ph$patientid)), c(4L, 2L)) &&
        identical(as.numeric(p_ph$givenat), c(0, 1, 2, 3, 0, 1)) && all(p_ph$vaso_ind),
      "patched vaso_ind, hirid placeholder: indicator from norepi/dobu/epi (6 rows, 2 stays)")
check(same_tbl(p_ph, s_red), "patched (placeholder) == stock with a dopa_dur that changes no pmax")
check(same_tbl(run_vi(pat_vi, "absent"), s_red), "patched (dopa_dur not passed) == same result")
check(same_tbl(run_vi(pat_vi, "empty"), s_red), "patched (empty dopa_dur) == same result")
check(same_tbl(run_vi(pat_vi, "data"), s_all) && same_tbl(run_vi(pat_vi, "redundant"), s_red),
      "patched with all four present == stock (identical tables)")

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

# vaso_ind is applied by the hirid wrapper only (source-scoped patch file).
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
h <- vi_wrap("hirid")
if (!is.null(h)) {
  check(identical(h, vi_patched_fp), "hirid wrapper: target script sees patched vaso_ind")
  check(identical(vi_wrap("mimic"), stock_vi_fp), "mimic wrapper: vaso_ind stays stock")
} else {
  cat("skip vaso_ind wrapper checks (no source_overrides/hirid.R installed)\n")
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

cat(sprintf("ricu_patches self-test: %d checks passed\n", n_ok))
