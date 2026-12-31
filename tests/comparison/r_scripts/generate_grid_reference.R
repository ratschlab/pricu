#!/usr/bin/env Rscript
#
# Generate R ricu reference data for grid / cohort comparison testing.
#
# Produces references for the multivariate-loading feature:
#   * stay_windows  — ricu::stay_windows(src, id_type="icustay")
#   * merged        — load_concepts(c(...), src, merge_data = TRUE)  [wide]
#
# Usage:
#   Rscript generate_grid_reference.R <data_dir> <source_name> <output_dir> \
#       <interval_hours> <r_import_dir> <concept1> [concept2] ...
#
# Output:
#   <output_dir>/<source_name>/<interval>h/stay_windows.parquet
#   <output_dir>/<source_name>/<interval>h/merged.parquet
#   <output_dir>/<source_name>/<interval>h/_grid_metadata.json

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) {
  cat("Usage: Rscript generate_grid_reference.R <data_dir> <source_name> ",
      "<output_dir> <interval_hours> <r_import_dir> <concept1> ...\n")
  quit(status = 1)
}

data_dir       <- args[1]
source_name    <- args[2]
output_dir     <- args[3]
interval_hours <- as.numeric(args[4])
r_import_dir   <- args[5]
concepts       <- args[6:length(args)]

# The merged (unclipped, wide) smoke test stays on a small set of simple ts
# concepts; the recurrent / grid-heavy concepts are validated through the
# clipped-grid path instead (see clipped__* below).
MERGED_CONCEPTS <- c("hr", "map", "glu")

# --- Persistent import dir set up BEFORE loading ricu (auto-attach) ---
if (!dir.exists(r_import_dir)) dir.create(r_import_dir, recursive = TRUE)
Sys.setenv(RICU_DATA_PATH = r_import_dir)

src_data <- file.path(data_dir, source_name)
if (!dir.exists(src_data)) {
  stop(sprintf("Source data directory not found: %s", src_data))
}
import_src_dir <- file.path(r_import_dir, source_name)
if (!dir.exists(import_src_dir)) dir.create(import_src_dir, recursive = TRUE)
for (f in list.files(src_data, full.names = TRUE)) {
  target <- file.path(import_src_dir, basename(f))
  if (!file.exists(target)) file.symlink(f, target)
}

suppressPackageStartupMessages({
  library(ricu)
  library(arrow)
  library(jsonlite)
  library(data.table)
})

canonical_dir <- src_data_dir(source_name)
if (normalizePath(canonical_dir, mustWork = FALSE) !=
    normalizePath(import_src_dir, mustWork = FALSE)) {
  if (!dir.exists(canonical_dir)) dir.create(canonical_dir, recursive = TRUE)
  for (f in list.files(src_data, full.names = TRUE)) {
    target <- file.path(canonical_dir, basename(f))
    if (!file.exists(target)) file.symlink(f, target)
  }
}

import_src(source_name, data_dir = canonical_dir, force = FALSE, verbose = FALSE)
attach_src(source_name, data_dir = canonical_dir, assign_env = globalenv())

out_src_dir <- file.path(output_dir, source_name, sprintf("%sh", interval_hours))
dir.create(out_src_dir, recursive = TRUE, showWarnings = FALSE)
interval_dt <- as.difftime(interval_hours, units = "hours")

# Convert difftime columns to numeric minutes (Arrow portability), sort, write.
write_ref <- function(dt, fname, sort_cols) {
  dt <- as.data.table(dt)
  for (cn in names(dt)) {
    if (inherits(dt[[cn]], "difftime")) {
      dt[[cn]] <- as.numeric(dt[[cn]], units = "mins")
    }
  }
  sort_cols <- sort_cols[sort_cols %in% names(dt)]
  if (length(sort_cols) > 0) setorderv(dt, sort_cols)
  # A file that cannot be written is no fault of the concept, so it ends the script.
  tryCatch(write_parquet(dt, file.path(out_src_dir, fname)), error = function(e) {
    message("cannot write ", fname, ": ", conditionMessage(e))
    quit(save = "no", status = 1L)
  })
  dt
}

# Idempotent: load any existing metadata so a re-run only generates MISSING
# references (e.g. adding mv_dyn/mv_sta later) without recomputing the expensive
# per-concept clipped grids already on disk.
meta_path <- file.path(out_src_dir, "_grid_metadata.json")
metadata <- if (file.exists(meta_path)) {
  tryCatch(jsonlite::fromJSON(meta_path, simplifyVector = FALSE),
           error = function(e) list())
} else {
  list()
}
have_ref <- function(key, fname) {
  key %in% names(metadata) && file.exists(file.path(out_src_dir, fname))
}

# --- 1. stay_windows ---
cat("stay_windows ... ")
if (!have_ref("stay_windows", "stay_windows.parquet")) tryCatch({
  sw <- stay_windows(source_name, id_type = "icustay", interval = interval_dt)
  idv <- id_vars(sw)
  dt <- write_ref(sw, "stay_windows.parquet", idv)
  metadata[["stay_windows"]] <- list(
    file = "stay_windows.parquet", columns = names(dt),
    id_var = idv, index_var = NULL, nrows = nrow(dt)
  )
  cat(sprintf("OK (%d rows)\n", nrow(dt)))
}, error = function(e) cat(sprintf("ERROR: %s\n", conditionMessage(e))))

# --- 2. merged load_concepts (wide, unclipped) ---
# Always the same concepts, whichever grids are asked for.
cat(sprintf("merged load_concepts [%s] ... ", paste(MERGED_CONCEPTS, collapse = ",")))
if (!have_ref("merged", "merged.parquet")) tryCatch({
  merged <- load_concepts(MERGED_CONCEPTS, source_name, interval = interval_dt,
                          merge_data = TRUE, verbose = FALSE)
  idv <- id_vars(merged)
  ixv <- tryCatch(index_var(merged), error = function(e) NULL)
  dt <- write_ref(merged, "merged.parquet", c(idv, ixv))
  metadata[["merged"]] <- list(
    file = "merged.parquet", columns = names(dt),
    id_var = idv, index_var = ixv, nrows = nrow(dt),
    concepts = MERGED_CONCEPTS
  )
  cat(sprintf("OK (%d rows, %d cols)\n", nrow(dt), ncol(dt)))
}, error = function(e) cat(sprintf("ERROR: %s\n", conditionMessage(e))))

# --- 3. clipped per-concept grids (map_to_grid) ---
# patients = stay-window grid as a win_tbl [start, dur=end]; expand to the dense
# per-stay grid, then left-join each concept onto it. Mirrors Python's
# extract_ts(clip=True): row count == grid (exact), values sampled at grid points.
cat("clipped grids ... ")
tryCatch({
  sw <- stay_windows(source_name, id_type = "icustay", interval = interval_dt)
  patients <- as_win_tbl(sw, index_var = "start", dur_var = "end",
                         interval = interval_dt)
  grid <- ricu::expand(patients)
  for (concept in concepts) {
    if (have_ref(paste0("clipped__", concept), sprintf("clipped__%s.parquet", concept))) {
      next  # already generated — preserve it (idempotent re-run)
    }
    tryCatch({
      x <- load_concepts(concept, source_name, interval = interval_dt,
                         verbose = FALSE)
      # A window concept (win_tbl: start + duration, e.g. dex, ett_gcs,
      # mech_vent, vent_ind) cannot be merged onto the ts grid. Turn it into a
      # ts_tbl exactly as ricu does when it merges a win_tbl with other
      # concepts (load_concepts.concept: Map(expand, res[wn], aggregate =
      # aggregate[wn]), default NULL): one row per covered step, window end
      # inclusive, overlapping windows aggregated per (id, step) by ricu's type
      # default (numeric median, logical any, character first).
      win <- is_win_tbl(x)
      if (win) x <- ricu::expand(x, aggregate = NULL)
      mapped <- merge(grid, x, all.x = TRUE)
      idv <- id_vars(mapped)
      ixv <- tryCatch(index_var(mapped), error = function(e) NULL)
      fname <- sprintf("clipped__%s.parquet", concept)
      dt <- write_ref(mapped, fname, c(idv, ixv))
      metadata[[paste0("clipped__", concept)]] <- list(
        file = fname, columns = names(dt), id_var = idv, index_var = ixv,
        nrows = nrow(dt), grid_rows = nrow(grid), concept = concept,
        expanded_win_tbl = win
      )
      # Written after each concept for runs by hand. The tests only keep the
      # metadata of a script that ends well.
      write_json(metadata, file.path(out_src_dir, "_grid_metadata.json"),
                 pretty = TRUE, auto_unbox = TRUE)
    }, error = function(e)
      # One line per concept: the Python harness surfaces it in the skip reason.
      cat(sprintf("\n  clipped__%s ERROR: %s\n", concept,
                  gsub("\\s*\n\\s*", " ", conditionMessage(e)))))
  }

  # --- 4. end-to-end multivariate extraction ---
  # As in a ricu-based cohort-extraction pipeline:
  # dyn = map_to_grid(load_step(dynamic_vars)), i.e. the WIDE multi-variable
  # table mapped onto the clipped grid in one go;
  # static vars loaded separately (one row per stay).  These sets MUST match
  # _MV_DYNAMIC / _MV_STATIC in test_grid_comparison.py.
  # mv (end-to-end multivariate dyn + sta) is validated at 1h only.
  # A win_tbl in a multi-concept merge_data = TRUE load is already expanded and
  # aggregated by ricu itself (load_concepts.concept), so dyn_wide is a ts_tbl.
  mv_dynamic <- c("hr", "map", "glu", "lact", "crea", "sofa")
  mv_static <- c("age", "sex")
  if (abs(interval_hours - 1.0) < 1e-9 && !have_ref("mv_dyn", "mv_dyn.parquet")) tryCatch({
    dyn_wide <- load_concepts(mv_dynamic, source_name, interval = interval_dt,
                              merge_data = TRUE, verbose = FALSE)
    dyn <- merge(grid, dyn_wide, all.x = TRUE)
    idv <- id_vars(dyn)
    ixv <- tryCatch(index_var(dyn), error = function(e) NULL)
    dt <- write_ref(dyn, "mv_dyn.parquet", c(idv, ixv))
    metadata[["mv_dyn"]] <- list(
      file = "mv_dyn.parquet", columns = names(dt), id_var = idv,
      index_var = ixv, nrows = nrow(dt), concepts = mv_dynamic
    )
    write_json(metadata, file.path(out_src_dir, "_grid_metadata.json"),
               pretty = TRUE, auto_unbox = TRUE)
  }, error = function(e) cat(sprintf("\n  mv_dyn ERROR: %s", conditionMessage(e))))
  if (abs(interval_hours - 1.0) < 1e-9 && !have_ref("mv_sta", "mv_sta.parquet")) tryCatch({
    sta <- load_concepts(mv_static, source_name, merge_data = TRUE, verbose = FALSE)
    idv <- id_vars(sta)
    # Restrict to the cohort (stay-window stays), matching Python's
    # extract_ts(static=...), which loads statics with patient_ids = windows.
    # (stay_windows can exclude stays lacking valid in/out times that a bare
    # load_concepts(static) would still return.)
    sta <- sta[get(idv) %in% unique(sw[[idv]])]
    dt <- write_ref(sta, "mv_sta.parquet", idv)
    metadata[["mv_sta"]] <- list(
      file = "mv_sta.parquet", columns = names(dt), id_var = idv,
      index_var = NULL, nrows = nrow(dt), concepts = mv_static
    )
    write_json(metadata, file.path(out_src_dir, "_grid_metadata.json"),
               pretty = TRUE, auto_unbox = TRUE)
  }, error = function(e) cat(sprintf("\n  mv_sta ERROR: %s", conditionMessage(e))))

  cat(sprintf("OK (grid=%d rows)\n", nrow(grid)))
}, error = function(e) cat(sprintf("ERROR: %s\n", conditionMessage(e))))

write_json(metadata, file.path(out_src_dir, "_grid_metadata.json"),
           pretty = TRUE, auto_unbox = TRUE)
cat("Done.\n")
