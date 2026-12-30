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
#
# PATCHES_MD5 is the md5 of ricu_patches.R at install time. It is embedded so a
# change to the patch file changes this wrapper's bytes and therefore this
# source's reference cache hash (r_commands.override_hash), and so a stale
# patch file is caught here instead of producing mislabelled references.

PATCHES <- c("merge_ranges", "fill_gaps", "urine24", "vaso_ind", "norepi_equiv", "dict_replace", "sofa_resp", "sofa_cardio", "rec_cncpt_init", "rec_cncpt_load", "vaso60", "sic_cfg", "sic_dict", "sic_import", "qsofa_empty", "sic_win", "sic_origin", "sic_dur", "ext")
PATCHES_MD5 <- "32e5fd20044ec650d9a40ce3366718c1"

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
patch_file <- file.path(dirname(dirname(this_file)), "ricu_patches.R")
if (!identical(unname(tools::md5sum(patch_file)), PATCHES_MD5)) {
  stop("ricu_patches.R md5 differs from the one this wrapper was generated for; ",
       "regenerate the source overrides")
}
source(patch_file)
# Source-scoped patches: registry entries in their own files, md5 pinned here, so
# only the cache keys of the sources using them depend on them.
SCOPED_PATCH_FILES <- c("ricu_patch_vaso_ind.R" = "81f8627e752443093169218cb79c4cd8", "ricu_patch_definitions.R" = "e8e6805acf04169f64ba4bbf172e5880", "ricu_patch_sic.R" = "fd6aeddb303d86f6aefc4b60479c7b4c", "ricu_patch_sic_windows.R" = "16da3fc6323da5a6b4c48d691e833c0e", "ricu_patch_ext.R" = "0eb97ebf9478f462b7d7159268cd3ce6")
for (scoped_file in names(SCOPED_PATCH_FILES)) {
  scoped_path <- file.path(dirname(patch_file), scoped_file)
  if (!identical(unname(tools::md5sum(scoped_path)), SCOPED_PATCH_FILES[[scoped_file]])) {
    stop(scoped_file, " md5 differs from the one this wrapper was generated for; ",
         "regenerate the source overrides")
  }
  source(scoped_path)
}
.pricu_base_provenance <- pricu_ricu_patch_provenance
pricu_ricu_patch_provenance <- function(names, patch_file) {
  c(.pricu_base_provenance(names, patch_file),
    list(scoped_patch_file_md5 = as.list(SCOPED_PATCH_FILES)))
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
    pricu_ricu_patch_provenance(PATCHES, patch_file)),
  # Reference scripts take the interval in hours as 4th argument; the id-table
  # script has none (its 4th argument is the import directory).
  file.path(prov_dir, sprintf("_ricu_patches_%s%s.json",
                              if (grepl("^[0-9.]+$", target_args[4L])) paste0(target_args[4L], "h_") else "",
                              sub("\\.R$", "", basename(target_script)))),
  auto_unbox = TRUE, pretty = TRUE
)
cat(sprintf("ricu patches active for sic: %s\n", paste(PATCHES, collapse = ", ")))
