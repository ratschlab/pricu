# ricu_patch_vaso_ind.R -- source-scoped in-memory patch for CRAN ricu 0.6.3.
#
# Extends the registry of ricu_patches.R (`pricu_ricu_patches`) with one more
# entry of the same form (kind, name, stock_md5, fun); it is applied, asserted
# and recorded in the provenance JSON by the same machinery. It lives in its own
# file only for cache-key scoping: every source wrapper embeds the md5 of
# ricu_patches.R, so adding the entry there would change the reference cache key
# of every source, whereas only the wrappers of the sources that use this patch
# (their SCOPED_PATCH_FILES) embed this file's md5. Source
# it AFTER ricu_patches.R.
#
# Patch
# -----
# vaso_ind     R/callback-cncpt.R. Stock ricu hard-codes the four sub-concepts
#              dopa_dur, norepi_dur, dobu_dur, epi_dur and merges them with
#              collect_dots(merge_dat = TRUE), i.e. reduce(merge, all = TRUE)
#              starting from dopa_dur. A sub-concept without items for the
#              source (hirid has no dopa_dur) does not error when loaded: a
#              `nul_itm` placeholder yields an EMPTY ts_tbl (index column
#              literally "index_var"). The merge then fails, because ricu's
#              merge.id_tbl -> data.table::merge.data.table(all = TRUE) errors
#              when its first (x) ts_tbl has zero rows ("Can't assign 4 names to
#              a 3-column data.table"); generate_reference.R catches the error
#              and records nothing, hence "no data in R" for hirid. (A
#              sub-concept missing from the arguments altogether fails
#              collect_dots' setequal() check.) Patched: use only the duration
#              sub-concepts present with at least one row (all four if none
#              is), otherwise the stock code: collect_dots / as.difftime /
#              pmax(na.rm = TRUE) / expand / unique, including stock expand()'s
#              reading of the pmax column as the absolute end time. An empty
#              table only adds NA cells to a full outer merge, which pmax(na.rm =
#              TRUE) ignores, so dropping it changes no rows; with all four
#              non-empty the patched code computes exactly the stock result.
#              Scoped to hirid: every other source maps all four durations
#              (CRAN concept-dict.json), where the patch is a no-op.

if (!exists("pricu_ricu_patches", inherits = FALSE)) {
  stop("source ricu_patches.R before ricu_patch_vaso_ind.R")
}

pricu_ricu_patches$vaso_ind <- list(
  kind = "function",
  name = "vaso_ind",
  stock_md5 = "fec553f7898ec88f0805e8feb45e6d67",
  fun = function(..., interval = NULL) {

    cnc <- c("dopa_dur", "norepi_dur", "dobu_dur", "epi_dur")
    # Same argument conventions as collect_dots(): one list of tables, or
    # tables passed unnamed in `cnc` order.
    dots <- list(...)
    if (length(dots) == 1L && !is.data.frame(dots[[1L]])) {
      dots <- dots[[1L]]
    }
    if (is.null(names(dots))) {
      names(dots) <- cnc[seq_along(dots)]
    }
    use <- cnc[cnc %in% names(dots)]
    use <- use[vapply(dots[use], function(d) nrow(d) > 0L, logical(1L))]
    if (length(use) == 0L) {
      use <- cnc  # nothing present: keep the stock behaviour
    }
    cnc <- use

    res <- do.call(collect_dots, c(list(cnc, interval), dots[cnc],
                                   list(merge_dat = TRUE)))
    if (length(cnc) == 1L) {
      res <- copy(res)  # collect_dots returns a single table as is
    }
    unt <- time_unit(res)

    res <- res[, c(cnc) := lapply(.SD, as.difftime, units = unt), .SDcols = cnc]
    res <- res[, c("vaso_ind") := do.call(pmax, c(unname(as.list(.SD)),
                                                 list(na.rm = TRUE))),
               .SDcols = cnc]
    res <- res[, c(cnc) := NULL]

    res <- expand(res, index_var(res), "vaso_ind")
    res <- unique(res)
    res <- res[, c("vaso_ind") := TRUE]

    res
  }
)
