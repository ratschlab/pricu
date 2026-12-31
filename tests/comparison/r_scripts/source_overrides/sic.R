#!/usr/bin/env Rscript
#
# Generated file -- do not edit.
#
# Source override for sic R reference generation: applies the in-memory
# CRAN ricu 0.6.3 bug patches in ../ricu_patches.R, then runs the unmodified
# target script. The installed ricu package is never modified.
#
# Usage (built by tests/comparison/r_commands.py::rscript_command):
#   Rscript sic.R <target_script.R> <data_dir> <source_name> <output_dir>
#                      <interval_hours> <r_import_dir> <concept1> ...

PATCHES <- c("merge_ranges", "fill_gaps", "urine24", "vaso_ind", "norepi_equiv", "id_value", "dict_replace", "sofa_resp", "sofa_cardio", "rec_cncpt_init", "rec_cncpt_load", "vaso60", "sic_cfg", "sic_dict", "sic_import", "qsofa_empty", "sic_win", "sic_origin", "sic_dur", "ext")

all_args <- commandArgs(trailingOnly = TRUE)
if (length(all_args) < 6L) {
  stop("Usage: Rscript sic.R <target_script.R> <data_dir> <source_name> ",
       "<output_dir> <interval_hours> <r_import_dir> [concepts ...]")
}
target_script <- normalizePath(all_args[1L], mustWork = TRUE)
target_args <- all_args[-1L]
if (!identical(target_args[2L], "sic")) {
  stop("sic.R override called for source ", target_args[2L])
}
output_dir <- target_args[3L]

this_file <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
r_scripts <- dirname(dirname(this_file))
source(file.path(r_scripts, "ricu_patches.R"))
# Source-scoped patches: registry entries in their own files, so only the cache
# keys of the sources using them depend on them.
SCOPED_PATCH_FILES <- c("ricu_patch_vaso_ind.R", "ricu_patch_definitions.R", "ricu_patch_sic.R", "ricu_patch_sic_windows.R", "ricu_patch_ext.R")
for (scoped_file in SCOPED_PATCH_FILES) {
  source(file.path(r_scripts, scoped_file))
}
scoped_md5 <- tools::md5sum(file.path(r_scripts, SCOPED_PATCH_FILES))
names(scoped_md5) <- SCOPED_PATCH_FILES
.pricu_base_provenance <- pricu_ricu_patch_provenance
pricu_ricu_patch_provenance <- function(names, patch_file) {
  c(.pricu_base_provenance(names, patch_file),
    list(scoped_patch_file_md5 = as.list(scoped_md5)))
}
pricu_register_ricu_patches(PATCHES)

commandArgs <- function(trailingOnly = FALSE) {
  if (trailingOnly) target_args else c(base::commandArgs(FALSE)[1L], target_args)
}
source(target_script)

pricu_assert_ricu_patches(PATCHES)
prov_dir <- file.path(output_dir, "sic")
dir.create(prov_dir, recursive = TRUE, showWarnings = FALSE)
jsonlite::write_json(
  c(list(source = "sic", target_script = basename(target_script)),
    pricu_ricu_patch_provenance(PATCHES, file.path(r_scripts, "ricu_patches.R"))),
  # Reference scripts take the interval in hours as 4th argument; the id-table
  # script has none (its 4th argument is the import directory).
  file.path(prov_dir, sprintf("_ricu_patches_%s%s.json",
                              if (grepl("^[0-9.]+$", target_args[4L])) paste0(target_args[4L], "h_") else "",
                              sub("\\.R$", "", basename(target_script)))),
  auto_unbox = TRUE, pretty = TRUE
)
cat(sprintf("ricu patches active for sic: %s\n", paste(PATCHES, collapse = ", ")))
