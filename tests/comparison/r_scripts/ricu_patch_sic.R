# ricu_patch_sic.R -- source-scoped in-memory patches for CRAN ricu 0.6.3 (sic).
#
# Extends the registry of ricu_patches.R (`pricu_ricu_patches`) with entries of
# the same form (kind, name, stock_md5, fun). Only the sic wrapper embeds this
# file's md5, so only the sic reference cache key depends on it. Source it AFTER
# ricu_patches.R. The time frame of SICdb (id windows, time origin, durations) is
# in ricu_patch_sic_windows.R.
#
# Patches
# -------
# sic_cfg      R/config-class.R `read_src_cfg`. Stock code unchanged, then in the
#              sic entry (other sources are returned as read):
#              (a) CRAN's sic config names columns by their CSV spelling (CaseID,
#                  ICUOffset, Offset, Val, ...) in id_cfg and in the table
#                  defaults, but the import renames every column to its ricu name
#                  (the `cols` key, lower case), so nothing can be loaded. Every
#                  such reference is replaced by the ricu name of that table's
#                  column.
#              (b) data_ref: CRAN declares `CustomFieldID`; SICdb 1.0.6 ships
#                  `FieldID`.
#              (c) data_float_h `rawdata` (packed per-minute values as text) is
#                  declared `col_double`: readr records one parse problem per row,
#                  ricu's report_problems() then builds a message longer than R's
#                  string limit and the stock import stops. No concept reads the
#                  column, so it is declared `col_skip` and not imported (pricu
#                  skips it too; the hourly `Val` stays the value column). See
#                  sic_import for the rename step.
#              (d) CRAN's data_float_h partition breaks leave a partition without
#                  rows on SICdb 1.0.6 and merge_fst_chunks() then fails; the
#                  breaks of pricu's config are used (layout only).
#              (e) Time frame: the patient level starts at the patient's first
#                  admission, a start column the table lacks (`firstadmission`),
#                  so id_origin(patientid) is 0 with one row per patient. Stock
#                  gives it the start ICUOffset (one row per case). The case keeps
#                  start ICUOffset and end TimeOfStay, the patient end
#                  OffsetOfDeath. pricu's own configuration contains (a)-(e).
# sic_dict     R/concept-utils.R `read_dictionary`. The sic concept items have the
#              same naming problem (sub_var DataID, val_var AgeOnAdmission,
#              stop_var OffsetDrugEnd, ...). Stock code unchanged, then each
#              column field of a sic item is replaced by the ricu name from the
#              item's table. pricu's dictionary uses these names as
#              well. Items of one SICdb version (source key `sic@1.0.8`, see
#              ricu_ext_config/concept-dict.json) replace the plain ones when the
#              raw files are of that version, as in pricu; ricu has no versions.
#              The version is read from the header of cases.csv.gz.
#              The sic items of `pt` (598, the thrombin time) and `rdw` (3319, not
#              in SICdb's reference table) are left out, as in pricu.
#              The installed JSON files are not modified. (mg_eicu patches the
#              same function; the two are never active in one process.)
# sic_import   R/setup-import.R `merge_fst_chunks`. A `col_skip` column is absent
#              from what readr returns, but the stock rename of the merged chunks
#              expects every configured column and stops. Patched: the rename
#              skips absent columns (skip_absent = TRUE); otherwise stock. Only
#              partitioned tables pass through it; on sic that is data_float_h.
# qsofa_empty  R/callback-scores.R `qsofa_score`. CRAN maps no gcs item for sic,
#              so the gcs sub-concept loads as an EMPTY ts_tbl (nul_itm, index
#              column literally "index_var"), and collect_dots(merge_dat = TRUE)
#              fails on the merge whose first table is empty ("Can't assign 4
#              names to a 3-column data.table"): no qsofa at all. Patched: the
#              sub-concepts without rows are left out of the merge and added as
#              all-NA columns, so their criterion is never met (as in stock for a
#              missing value); with all three non-empty (or all empty) the stock
#              code runs unchanged. An empty table only adds NA cells to a full
#              outer merge, so the rows are those stock would build. pricu
#              computes qsofa this way.

if (!exists("pricu_ricu_patches", inherits = FALSE)) {
  stop("source ricu_patches.R before ricu_patch_sic.R")
}

pricu_ricu_patches$sic_cfg <- list(
  kind = "function",
  name = "read_src_cfg",
  stock_md5 = "fbf8553a9b3c5b146c4b667fac3c0cd8",
  fun = function(src = NULL, name = "data-sources", cfg_dirs = NULL) {

    raw_to_ricu <- function(tables) {
      lapply(tables, function(tbl) {
        cols <- tbl[["cols"]]
        if (is.null(cols)) return(character())
        stats::setNames(names(cols), vapply(cols, `[[`, character(1L), "name"))
      })
    }
    fix <- function(map, value) {
      if (is.null(value) || !is.character(value)) return(value)
      hit <- value %in% names(map)
      value[hit] <- unname(map[value[hit]])
      value
    }

    combine_srcs <- function(x, y) {

      if (not_null(y)) {

        names(y) <- chr_xtr(y, "name")

        if (not_null(x)) {
          y <- y[setdiff(names(y), names(x))]
        }
      }

      c(x, y)
    }

    res <- get_config(name, unique(c(cfg_dirs, config_paths())), combine_srcs)

    # sic_cfg: see the file header.
    if ("sic" %in% names(res)) {
      sic <- res[["sic"]]
      # (b) data_ref FieldID
      dref <- sic[["tables"]][["data_ref"]][["cols"]]
      if (!is.null(dref) && "customfieldid" %in% names(dref)) {
        dref[["customfieldid"]] <- NULL
        dref[["fieldid"]] <- list(name = "FieldID", spec = "col_integer")
        sic[["tables"]][["data_ref"]][["cols"]] <- dref
      }
      # (d) partition breaks (layout only)
      sic[["tables"]][["data_float_h"]][["partitioning"]][["breaks"]] <-
        c(702L, 703L, 705L, 708L, 709L, 710L, 715L, 717L, 719L, 724L, 725L, 731L,
          773L, 2018L, 2274L, 2278L, 2280L, 2283L, 2290L, 3056L, 3059L, 3071L)
      # (c) rawdata is not imported
      if (!is.null(sic[["tables"]][["data_float_h"]][["cols"]][["rawdata"]])) {
        sic[["tables"]][["data_float_h"]][["cols"]][["rawdata"]][["spec"]] <- "col_skip"
      }
      # (a) column references -> ricu names
      maps <- raw_to_ricu(sic[["tables"]])
      for (lvl in names(sic[["id_cfg"]])) {
        tb <- sic[["id_cfg"]][[lvl]][["table"]]
        for (fld in c("id", "start", "end")) {
          sic[["id_cfg"]][[lvl]][[fld]] <- fix(maps[[tb]], sic[["id_cfg"]][[lvl]][[fld]])
        }
      }
      for (tb in names(sic[["tables"]])) {
        def <- sic[["tables"]][[tb]][["defaults"]]
        if (is.list(def) && length(def)) {
          for (fld in names(def)) def[[fld]] <- fix(maps[[tb]], def[[fld]])
          sic[["tables"]][[tb]][["defaults"]] <- def
        }
      }
      # (e) time frame: patient timeline from the first admission
      idc <- sic[["id_cfg"]]
      want <- list(icustay = c(id = "caseid", start = "icuoffset", end = "timeofstay"),
                   patient = c(id = "patientid", end = "offsetofdeath"))
      for (lvl in names(want)) {
        got <- unlist(idc[[lvl]][names(want[[lvl]])])
        if (!identical(unname(got), unname(want[[lvl]])) ||
            !identical(idc[[lvl]][["table"]], "cases")) {
          stop("ricu patch 'sic_cfg': unexpected sic id_cfg for level ", lvl)
        }
      }
      sic[["id_cfg"]][["patient"]][["start"]] <- "firstadmission"
      res[["sic"]] <- sic
    }

    if (not_null(src)) {

      assert_that(are_in(src, names(res)))
      res[src]

    } else {

      assert_that(has_length(res))
      res
    }
  }
)

pricu_ricu_patches$sic_dict <- list(
  kind = "function",
  name = "read_dictionary",
  stock_md5 = "6584f0173c6449f3afad1a012a273950",
  fun = function(name, cfg_dirs = NULL) {

    raw_to_ricu <- function(tables) {
      lapply(tables, function(tbl) {
        cols <- tbl[["cols"]]
        if (is.null(cols)) return(character())
        stats::setNames(names(cols), vapply(cols, `[[`, character(1L), "name"))
      })
    }
    fix <- function(map, value) {
      if (is.null(value) || !is.character(value)) return(value)
      hit <- value %in% names(map)
      value[hit] <- unname(map[value[hit]])
      value
    }

    combine_sources <- function(x, y, nme) {

      if (identical(x[["class"]], "rec_cncpt")) {
        stop_ricu("Cannot merge recursive concept `{nme}`", "extend_dict_err")
      }

      if (is.null(names(y[["sources"]])) || length(y) != 1L ||
          !has_name(y, "sources") || !is.list(y[["sources"]])) {

        stop_ricu("Cannot merge concept `{nme}` due to malformed `sources`
                   entry", "extend_dict_err")
      }

      new_sources    <- c(y[["sources"]], x[["sources"]])
      x[["sources"]] <- new_sources[!duplicated(names(new_sources))]

      x
    }

    combine_concepts <- function(x, y) {

      assert_that(is.list(y), not_null(names(y)))

      if (is.null(x)) {
        return(y)
      } else if (is.null(y)) {
        return(x)
      }

      dups <- intersect(names(x), names(y))

      if (has_length(dups)) {
        x[dups] <- map(combine_sources, x[dups], y[dups], dups)
        y[dups] <- NULL
      }

      c(x, y)
    }

    res <- get_config(name, unique(c(rev(config_paths()), cfg_dirs)),
                      combine_concepts)

    # sic_dict: items that do not match the concept (see the file header).
    for (cn in intersect(c("pt", "rdw"), names(res))) {
      res[[cn]][["sources"]][["sic"]] <- NULL
    }

    # sic_dict: items of the version of the raw files (see the file header).
    raw <- file.path(src_data_dir("sic"), "cases.csv.gz")
    version <- "1.0.6"
    if (file.exists(raw)) {
      con <- gzfile(raw, "r")
      if (grepl("HospitalStayDays", readLines(con, n = 1L), fixed = TRUE)) version <- "1.0.8"
      close(con)
    }
    for (cn in names(res)) {
      srcs <- res[[cn]][["sources"]]
      scoped <- startsWith(as.character(names(srcs)), "sic@")
      if (!any(scoped)) next
      hit <- srcs[[paste0("sic@", version)]]
      srcs <- srcs[!scoped]
      if (!is.null(hit)) srcs[["sic"]] <- hit
      res[[cn]][["sources"]] <- srcs
    }

    # sic_dict: sic item column fields -> ricu names (see the file header).
    maps <- raw_to_ricu(read_src_cfg("sic")[["sic"]][["tables"]])
    flds <- c("sub_var", "val_var", "unit_var", "index_var", "stop_var",
              "dur_var", "grp_var", "adm_time", "rate_var", "amount_var", "auc_var")
    for (cn in names(res)) {
      items <- res[[cn]][["sources"]][["sic"]]
      if (is.null(items)) next
      for (i in seq_along(items)) {
        tb <- items[[i]][["table"]]
        if (is.null(tb) || is.null(maps[[tb]])) next
        for (fld in intersect(flds, names(items[[i]]))) {
          items[[i]][[fld]] <- fix(maps[[tb]], items[[i]][[fld]])
        }
      }
      res[[cn]][["sources"]][["sic"]] <- items
    }

    res
  }
)

pricu_ricu_patches$sic_import <- list(
  kind = "function",
  name = "merge_fst_chunks",
  stock_md5 = "4b019a04c45b4b5483f7da4be3005849",
  fun = function(src, targ, new, old, sort_col, prog, nme, tick) {

    files <- list.files(src, full.names = TRUE)
    sort_ind <- order(as.integer(sub("^chunk_", "", sub("\\.fst$", "",
                                                         basename(files)))))

    dat <- lapply(files[sort_ind], fst::read_fst, as.data.table = TRUE)
    dat <- rbindlist(dat)
    dat <- setorderv(dat, sort_col)
    # sic_import: col_skip columns are absent (see the file header).
    dat <- rename_cols(dat, new, old, skip_absent = TRUE)

    part_no <- sub("part_", "", basename(src))
    new_file <- file.path(ensure_dirs(targ), paste0(part_no, ".fst"))
    fst::write_fst(dat, new_file, compress = 100L)

    progress_tick(paste(nme, "part", part_no), prog,
                  coalesce(tick, floor(nrow(dat) / 2)))

    invisible(NULL)
  }
)

pricu_ricu_patches$qsofa_empty <- list(
  kind = "function",
  name = "qsofa_score",
  stock_md5 = "8fc80e45cbf0b49fcfa3a6192d0ad9ec",
  fun = function(..., win_length = hours(24L), keep_components = FALSE,
                 interval = NULL) {

    gte <- function(x, val) is_true(x >= val)
    lte <- function(x, val) is_true(x <= val)

    win_length <- as_interval(win_length)

    assert_that(is.flag(keep_components))

    cnc <- c("gcs", "sbp", "resp")

    # qsofa_empty: leave sub-concepts without rows out of the merge (see the
    # file header). Same argument conventions as collect_dots().
    dots <- list(...)
    if (length(dots) == 1L && !is.data.frame(dots[[1L]])) {
      dots <- dots[[1L]]
    }
    if (is.null(names(dots))) {
      names(dots) <- cnc[seq_along(dots)]
    }
    use <- cnc[cnc %in% names(dots)]
    use <- use[vapply(dots[use], function(d) nrow(d) > 0L, logical(1L))]

    if (length(use) == 0L || length(use) == length(cnc)) {
      res <- collect_dots(cnc, interval, ..., merge_dat = TRUE)
    } else {
      res <- do.call(collect_dots, c(list(use, interval), dots[use],
                                     list(merge_dat = TRUE)))
      if (length(use) == 1L) {
        res <- copy(res)  # collect_dots returns a single table as is
      }
      res <- res[, c(setdiff(cnc, use)) := NA_real_]
    }

    exp <- substitute(lapply(.SD, fun), list(fun = locf))
    res <- slide(res, !!exp, before = win_length, .SDcols = cnc)

    res <- res[, c(cnc) := list(lte(get("gcs"), 13), lte(get("sbp"), 100),
                                gte(get("resp"), 22))]
    res <- res[, c("qsofa") := rowSums(.SD, na.rm = TRUE), .SDcols = cnc]

    if (isTRUE(keep_components)) {
      res <- rename_cols(res, paste0(cnc, "_comp"), cnc, by_ref = TRUE)
    } else {
      res <- rm_cols(res, cnc, by_ref = TRUE)
    }

    res
  }
)
