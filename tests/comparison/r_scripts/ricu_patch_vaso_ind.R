# ricu_patch_vaso_ind.R -- in-memory patch of vaso_ind() for CRAN ricu 0.6.3.
#
# Extends the registry of ricu_patches.R (`pricu_ricu_patches`) with one more
# entry of the same form (kind, name, stock_md5, fun); it is applied, asserted
# and recorded in the provenance JSON by the same machinery. The wrapper of every
# source uses it and embeds this file's md5. Source it AFTER ricu_patches.R.
#
# Patch
# -----
# vaso_ind     R/callback-cncpt.R. Two mistakes of stock ricu:
#              1. It passes the duration of an administration to expand(), which
#              takes it as the end. An administration that starts later than it
#              lasts gives no row, and one that starts after 0 ends too early.
#              Patched: the end is the start plus the duration. Drugs that start in
#              the same step share a row, where the longest duration covers the
#              others, so pmax() stays.
#              2. It fails when a sub-concept has no items for the source (hirid has
#              no dopa_dur). Such a sub-concept loads as a `nul_itm` placeholder, an
#              EMPTY ts_tbl (index column literally "index_var").
#              collect_dots(merge_dat = TRUE), i.e. reduce(merge, all = TRUE),
#              starts from dopa_dur, and ricu's merge.id_tbl ->
#              data.table::merge.data.table(all = TRUE) errors when its first (x)
#              ts_tbl has zero rows ("Can't assign 4 names to a 3-column
#              data.table"); generate_reference.R catches the error and records
#              nothing, hence "no data in R". (A sub-concept missing from the
#              arguments altogether fails collect_dots' setequal() check.) Patched:
#              use only the duration sub-concepts present with at least one row (all
#              four if none is). An empty table only adds NA cells to a full outer
#              merge, which pmax(na.rm = TRUE) ignores, so dropping it changes no
#              rows.
#              All sources.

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
    res <- res[, c("vaso_ind") := get(index_var(res)) + get("vaso_ind")]

    res <- expand(res, index_var(res), "vaso_ind")
    res <- unique(res)
    res <- res[, c("vaso_ind") := TRUE]

    res
  }
)
