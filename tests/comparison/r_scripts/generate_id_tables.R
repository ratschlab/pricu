#!/usr/bin/env Rscript
#
# Generate R ricu reference id_windows() and id_origin() tables for one source.
#
# Output layout (separate from per-concept refs in generate_reference.R):
#
#   <output_dir>/<source_name>/id_windows.parquet
#   <output_dir>/<source_name>/id_origin_<id_var>.parquet     (per id level)
#   <output_dir>/<source_name>/_metadata.json
#
# The output directory is intentionally distinct from the concept-reference
# tree (concept refs live under <cache>/<source>/<interval>h/...).  This
# avoids any conflict with generate_reference.R's metadata schema and lets
# the id-table cache evolve independently.
#
# Idempotence / cacheability:
#
# The generator writes a content hash (sha256 of this script + the source's
# id_cfg) to <output_dir>/<source>/_cache_hash and skips regeneration when
# the existing hash matches.  Delete the source subdirectory to force a
# full regeneration.
#
# Usage:
#   Rscript generate_id_tables.R <data_dir> <source_name> <output_dir> <r_import_dir>

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  cat("Usage: Rscript generate_id_tables.R <data_dir> <source_name> <output_dir> <r_import_dir>\n")
  quit(status = 1)
}

data_dir     <- args[1]
source_name  <- args[2]
output_dir   <- args[3]
r_import_dir <- args[4]
# Optional 5th arg: cache hash from the orchestrator.  When supplied and the
# existing _cache_hash matches, regeneration is skipped.  Computing the hash
# Python-side keeps the script free of extra R dependencies.
content_hash <- if (length(args) >= 5) args[5] else ""

# --- 1. Set RICU_DATA_PATH so ricu auto-attaches sources at load ---
if (!dir.exists(r_import_dir)) {
  dir.create(r_import_dir, recursive = TRUE)
}
Sys.setenv(RICU_DATA_PATH = r_import_dir)

src_data <- file.path(data_dir, source_name)
if (!dir.exists(src_data)) {
  stop(sprintf("Source data directory not found: %s", src_data))
}

import_src_dir <- file.path(r_import_dir, source_name)
if (!dir.exists(import_src_dir)) {
  dir.create(import_src_dir, recursive = TRUE)
}
for (f in list.files(src_data, full.names = TRUE)) {
  target <- file.path(import_src_dir, basename(f))
  if (!file.exists(target)) {
    file.symlink(f, target)
  }
}

suppressPackageStartupMessages({
  library(ricu)
  library(arrow)
  library(jsonlite)
  library(data.table)
})

cat(sprintf("Source: %s\n", source_name))
cat(sprintf("Output dir: %s\n", output_dir))

canonical_dir <- src_data_dir(source_name)
cat(sprintf("R src_data_dir: %s\n", canonical_dir))

if (normalizePath(canonical_dir, mustWork = FALSE) != normalizePath(import_src_dir, mustWork = FALSE)) {
  if (!dir.exists(canonical_dir)) {
    dir.create(canonical_dir, recursive = TRUE)
  }
  for (f in list.files(src_data, full.names = TRUE)) {
    target <- file.path(canonical_dir, basename(f))
    if (!file.exists(target)) {
      file.symlink(f, target)
    }
  }
}

# --- 2. Idempotence: skip when supplied content hash matches the cached one ---
out_src_dir <- file.path(output_dir, source_name)
dir.create(out_src_dir, recursive = TRUE, showWarnings = FALSE)

hash_path <- file.path(out_src_dir, "_cache_hash")
meta_path <- file.path(out_src_dir, "_metadata.json")

if (nzchar(content_hash) &&
    file.exists(hash_path) &&
    file.exists(meta_path) &&
    identical(trimws(readLines(hash_path, warn = FALSE)[1]), content_hash)) {
  cat(sprintf("Cache hit (hash=%s); skipping regeneration.\n", content_hash))
  cat("Done.\n")
  quit(status = 0)
}

# Stale cache -- wipe parquets so a partial previous run doesn't bleed through.
for (f in list.files(out_src_dir, pattern = "\\.parquet$", full.names = TRUE)) {
  file.remove(f)
}
if (file.exists(meta_path)) file.remove(meta_path)

# --- 3. Import source (CSV -> FST) ---
cat("Importing source data...\n")
import_src(source_name, data_dir = canonical_dir, force = FALSE, verbose = FALSE)
attach_src(source_name, data_dir = canonical_dir, assign_env = globalenv())

src_env <- get(source_name, envir = globalenv())

# --- 4. Helper: difftime -> integer minutes (matches generate_reference.R) ---
.dt_to_min <- function(dt) {
  for (col_name in names(dt)) {
    if (inherits(dt[[col_name]], "difftime")) {
      dt[[col_name]] <- as.numeric(dt[[col_name]], units = "mins")
    }
  }
  dt
}

# --- 5. id_windows ---
cat("Computing id_windows(src)...\n")
win <- tryCatch(
  as.data.table(id_windows(src_env)),
  error = function(e) {
    cat(sprintf("ERROR id_windows: %s\n", conditionMessage(e)))
    NULL
  }
)

metadata <- list()
if (!is.null(win) && nrow(win) > 0) {
  win <- .dt_to_min(win)
  # Sort by all id columns for determinism.
  id_cols <- intersect(names(win), id_var_opts(src_env))
  if (length(id_cols)) setorderv(win, id_cols)
  out_path <- file.path(out_src_dir, "id_windows.parquet")
  write_parquet(win, out_path)
  metadata$id_windows <- list(
    file    = "id_windows.parquet",
    columns = names(win),
    id_vars = id_cols,
    nrows   = nrow(win)
  )
  cat(sprintf("  OK: id_windows (%d rows, %d cols)\n", nrow(win), ncol(win)))
} else {
  metadata$id_windows <- list(file = NA, empty = TRUE)
}

# --- 6. id_origin per id level ---
id_levels <- id_var_opts(src_env)
metadata$id_origin <- list()
for (lvl in id_levels) {
  cat(sprintf("Computing id_origin(src, '%s')...\n", lvl))
  orig <- tryCatch(
    as.data.table(id_origin(src_env, lvl)),
    error = function(e) {
      cat(sprintf("ERROR id_origin(%s): %s\n", lvl, conditionMessage(e)))
      NULL
    }
  )
  if (is.null(orig) || nrow(orig) == 0) {
    metadata$id_origin[[lvl]] <- list(file = NA, empty = TRUE)
    next
  }
  orig <- .dt_to_min(orig)
  if (lvl %in% names(orig)) setorderv(orig, lvl)
  fname <- sprintf("id_origin_%s.parquet", lvl)
  write_parquet(orig, file.path(out_src_dir, fname))
  metadata$id_origin[[lvl]] <- list(
    file    = fname,
    columns = names(orig),
    id_var  = lvl,
    nrows   = nrow(orig)
  )
  cat(sprintf("  OK: id_origin(%s) (%d rows, %d cols)\n", lvl, nrow(orig), ncol(orig)))
}

# --- 7. Write metadata + cache hash ---
write_json(metadata, meta_path, pretty = TRUE, auto_unbox = TRUE)
if (nzchar(content_hash)) {
  writeLines(content_hash, hash_path)
}
cat(sprintf("Metadata written to: %s\n", meta_path))
cat("Done.\n")
