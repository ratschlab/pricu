#!/usr/bin/env Rscript
#
# Generate R ricu reference data for comparison testing.
#
# Usage:
#   Rscript generate_reference.R <data_dir> <source_name> <output_dir> <interval_hours> <r_import_dir> <concept1> [concept2] ...
#
# Arguments:
#   data_dir       : Directory containing raw CSV data (e.g., /path/to/pricu_data)
#   source_name    : Source name (e.g., "miiv_demo", "eicu_demo")
#   output_dir     : Where to write Parquet files
#   interval_hours : Interval in hours (e.g., 1, 0.25 for 15 min)
#   r_import_dir   : Persistent directory for R FST imports (reused across runs)
#   concept1 ...   : One or more concept names (e.g., "hr", "temp", "glu")
#
# Output:
#   <output_dir>/<source_name>/<interval>h/<concept>_<interval>h.parquet  for each concept
#   <output_dir>/<source_name>/<interval>h/_metadata.json                 with column info
#   A concept without data gets an entry with `empty: true` and no file, so it counts as cached.
#
# Example:
#   Rscript generate_reference.R /data miiv_demo /tmp/ref 1 /tmp/r_import hr temp glu

# --- 0. Parse args BEFORE loading ricu ---
# We need RICU_DATA_PATH set before library(ricu) so that ricu auto-attaches
# the source at load time. load_dictionary() only sees attached sources.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) {
  cat("Usage: Rscript generate_reference.R <data_dir> <source_name> <output_dir> <interval_hours> <r_import_dir> <concept1> [concept2] ...\n")
  quit(status = 1)
}

data_dir       <- args[1]
source_name    <- args[2]
output_dir     <- args[3]
interval_hours <- as.numeric(args[4])
r_import_dir   <- args[5]
concepts       <- args[6:length(args)]

# --- 1. Set up persistent import directory BEFORE loading ricu ---
# R's ricu resolves data paths via:
#   Sys.getenv("RICU_DATA_PATH") → data_dir() → src_data_dir()
# load_dictionary() only sees sources where is_data_avail() is TRUE,
# determined at library(ricu) load time via attached_srcs().
# Use a persistent directory so FST files survive across invocations.
if (!dir.exists(r_import_dir)) {
  dir.create(r_import_dir, recursive = TRUE)
}
Sys.setenv(RICU_DATA_PATH = r_import_dir)

src_data <- file.path(data_dir, source_name)
if (!dir.exists(src_data)) {
  stop(sprintf("Source data directory not found: %s", src_data))
}

# Create source subdir in import directory
import_src_dir <- file.path(r_import_dir, source_name)
if (!dir.exists(import_src_dir)) {
  dir.create(import_src_dir, recursive = TRUE)
}

# Symlink all files/dirs from the real data directory (idempotent)
for (f in list.files(src_data, full.names = TRUE)) {
  target <- file.path(import_src_dir, basename(f))
  if (!file.exists(target)) {
    file.symlink(f, target)
  }
}

# --- Now load ricu (will auto-attach sources found under RICU_DATA_PATH) ---
suppressPackageStartupMessages({
  library(ricu)
  library(arrow)
  library(jsonlite)
  library(data.table)
})

cat(sprintf("Source: %s\n", source_name))
cat(sprintf("Data dir: %s\n", data_dir))
cat(sprintf("Output dir: %s\n", output_dir))
cat(sprintf("Interval: %s hours\n", interval_hours))
cat(sprintf("Concepts: %s\n", paste(concepts, collapse = ", ")))

# Use ricu's own src_data_dir() to find where it expects the data.
# For demo datasets with an installed R package (eicu.demo, mimic.demo),
# this returns the package extdata path; for others, RICU_DATA_PATH/<source>.
canonical_dir <- src_data_dir(source_name)
cat(sprintf("R src_data_dir: %s\n", canonical_dir))

# If canonical_dir differs from import_src_dir (e.g., R package extdata), symlink there too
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

# --- 2. Import source (CSV → FST) ---
cat("Importing source data...\n")

# Import using the canonical path; skip if FST files already exist
import_src(source_name, data_dir = canonical_dir, force = FALSE, verbose = FALSE)

cat("Import complete.\n")

# Attach the source so load_concepts can find it
attach_src(source_name, data_dir = canonical_dir, assign_env = globalenv())

# --- 3. Load concepts and write Parquet ---
out_src_dir <- file.path(output_dir, source_name, sprintf("%sh", interval_hours))
dir.create(out_src_dir, recursive = TRUE, showWarnings = FALSE)

interval_dt <- as.difftime(interval_hours, units = "hours")

# Load existing metadata to preserve already-cached concepts
meta_path <- file.path(out_src_dir, "_metadata.json")
if (file.exists(meta_path)) {
  existing_meta <- read_json(meta_path, simplifyVector = FALSE)
  # R's jsonlite may read empty named list as empty list
  if (is.list(existing_meta) && !is.null(names(existing_meta))) {
    metadata <- existing_meta
  } else {
    metadata <- list()
  }
} else {
  metadata <- list()
}

for (concept_name in concepts) {
  # Skip concepts already in metadata (from a previous run)
  if (concept_name %in% names(metadata)) {
    cat(sprintf("  Loading concept: %s ... CACHED (skipped)\n", concept_name))
    next
  }

  cat(sprintf("  Loading concept: %s ... ", concept_name))

  tryCatch({
    result <- load_concepts(concept_name, source_name,
                            interval = interval_dt, verbose = FALSE)

    if (is.null(result) || nrow(result) == 0) {
      metadata[[concept_name]] <- list(
        concept        = concept_name,
        empty          = TRUE,
        nrows          = 0L,
        interval_hours = interval_hours
      )
      cat("EMPTY\n")
      next
    }

    # result is a data.table; extract column info
    id_var    <- id_vars(result)
    index_var <- tryCatch(index_var(result), error = function(e) NULL)
    # R renames val_var → concept name; the value column IS concept_name
    val_var   <- concept_name

    # Convert difftime columns to numeric minutes for Parquet portability
    # (R difftime doesn't map cleanly to Arrow Duration)
    dt <- as.data.table(result)
    for (col_name in names(dt)) {
      if (inherits(dt[[col_name]], "difftime")) {
        dt[[col_name]] <- as.numeric(dt[[col_name]], units = "mins")
      }
    }

    # Sort by id + time for deterministic comparison
    sort_cols <- c(id_var, index_var)
    sort_cols <- sort_cols[sort_cols %in% names(dt)]
    if (length(sort_cols) > 0) {
      setorderv(dt, sort_cols)
    }

    # Write Parquet
    fname <- sprintf("%s_%sh.parquet", concept_name, interval_hours)
    out_path <- file.path(out_src_dir, fname)
    write_parquet(dt, out_path)

    # Record metadata
    metadata[[concept_name]] <- list(
      concept   = concept_name,
      file      = fname,
      columns   = names(dt),
      id_var    = id_var,
      index_var = index_var,
      val_var   = val_var,
      nrows     = nrow(dt),
      interval_hours = interval_hours
    )

    cat(sprintf("OK (%d rows, %d cols)\n", nrow(dt), ncol(dt)))

  }, error = function(e) {
    cat(sprintf("ERROR: %s\n", conditionMessage(e)))
  })

  # Free memory between concepts to reduce peak usage
  gc()
}

# --- 4. Write metadata JSON (merge with any existing metadata) ---
meta_path <- file.path(out_src_dir, "_metadata.json")
if (file.exists(meta_path)) {
  existing_meta <- tryCatch(
    fromJSON(meta_path, simplifyVector = FALSE),
    error = function(e) list()
  )
  if (is.list(existing_meta) && !is.null(names(existing_meta))) {
    for (key in names(existing_meta)) {
      if (!(key %in% names(metadata))) {
        metadata[[key]] <- existing_meta[[key]]
      }
    }
  }
}
write_json(metadata, meta_path, pretty = TRUE, auto_unbox = TRUE)
cat(sprintf("Metadata written to: %s\n", meta_path))

cat("Done.\n")
