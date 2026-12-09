# ricu_patch_mg_eicu.R -- source-scoped in-memory patch for CRAN ricu 0.6.3.
#
# Extends the registry of ricu_patches.R (`pricu_ricu_patches`) with one more
# entry of the same form (kind, name, stock_md5, fun); it is applied, asserted
# and recorded in the provenance JSON by the same machinery. It lives in its own
# file only for cache-key scoping: only the wrappers of eicu and eicu_demo embed
# this file's md5, so only their reference cache keys depend on it. Source it
# AFTER ricu_patches.R.
#
# Patch
# -----
# mg_eicu      inst/extdata/config/concept-dict.json. `mg` targets mg/dL. On eicu
#              and eicu_demo, rows in mEq/L are converted with
#              convert_unit(binary_op(`/`, 1.215), 'mg/dL', 'mEq/L'), i.e. divided
#              by 1.215. Magnesium is divalent (24.305 g/mol): 1 mEq/L = 0.5 mmol/L
#              = 1.215 mg/dL, so the conversion must multiply
#              (https://github.com/eth-mds/ricu/issues/81). pricu's dictionary
#              multiplies. Patched: R/concept-utils.R `read_dictionary`, stock code
#              unchanged, then the callback of these two items is rewritten from the
#              stock text to the multiplying one. Every other concept and source is
#              returned as read. If either item does not carry the stock callback,
#              the patched function stops instead of comparing on a different
#              footing. The installed JSON files are not modified.

if (!exists("pricu_ricu_patches", inherits = FALSE)) {
  stop("source ricu_patches.R before ricu_patch_mg_eicu.R")
}

pricu_ricu_patches$mg_eicu <- list(
  kind = "function",
  name = "read_dictionary",
  stock_md5 = "6584f0173c6449f3afad1a012a273950",
  fun = function(name, cfg_dirs = NULL) {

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

    # mg_eicu: mEq/L -> mg/dL multiplies by 1.215 (see the file header).
    stock_cb <- "convert_unit(binary_op(`/`, 1.215), 'mg/dL', 'mEq/L')"
    fixed_cb <- "convert_unit(binary_op(`*`, 1.215), 'mg/dL', 'mEq/L')"
    srcs <- res[["mg"]][["sources"]]
    for (src in intersect(c("eicu", "eicu_demo"), names(srcs))) {
      cbs <- vapply(srcs[[src]], function(it) {
        cb <- it[["callback"]]
        if (is.character(cb) && length(cb) == 1L) cb else NA_character_
      }, character(1L))
      hit <- which(cbs == stock_cb)
      if (length(hit) != 1L) {
        stop("ricu patch 'mg_eicu': expected one mg item for ", src,
             " with callback ", stock_cb, ", found ", length(hit))
      }
      res[["mg"]][["sources"]][[src]][[hit]][["callback"]] <- fixed_cb
    }

    res
  }
)
