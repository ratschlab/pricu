# ricu_patches.R -- in-memory patches for known CRAN ricu 0.6.3 bugs.
#
# Used ONLY by the pricu comparison harness when it generates R reference data
# (via the per-source wrappers in source_overrides/<source>.R). Nothing here
# modifies the installed ricu package: the patched functions are swapped into
# the loaded namespace of the current R process when ricu is loaded, and are
# gone when the process exits.
#
# Each patch pins an md5 fingerprint of the stock function it replaces, so a
# different ricu build fails loudly instead of being patched silently.
#
# Patches
# -------
# trunc_time   R/utils-ts.R. Stock ricu evaluates `replace(x, x < min, min)` and
#              `replace(x, x > max, max)` but discards both results, so the
#              `max_len` (6 h) cap of `expand()` / `create_intervals()` is never
#              applied. Patched: assign the results. Affects mimic, mimic_demo,
#              eicu, eicu_demo and hirid rate items (`expand_intervals`).
# aumc_origin  R/data-load.R `load_difftime.aumc_tbl`. Stock ricu converts raw
#              `measuredat` (ms since the patient's FIRST admission) to minutes
#              but labels rows with `admissionid`, whose id windows are
#              stay-relative. Patched: subtract the id's origin (`admittedat` for
#              admissionid, 0 for patientid) before converting, flooring to whole
#              minutes. pricu, like stock ricu (ms_as_mins), truncates towards
#              zero, so times before admission that are not whole minutes differ
#              by one minute (accepted difference, see the supplement).
# merge_ranges R/utils-ts.R. Stock ricu merges via foverlaps(x, x, mult = "first")
#              and groups by the first overlapping interval, so it is not
#              transitive: chains of overlapping episodes become overlapping
#              partial windows and vaso60 drops sub-windows < 1 h of continuous
#              infusions. Patched: gaps-and-islands union (closed intervals,
#              max_gap kept), as vaso60 documents. All sources (vaso60).
# fill_gaps    R/utils-ts.R. The default limits = collapse(x) is a win_tbl whose
#              duration column is named "end", which expand() takes as the
#              absolute end: grids end at max - min (truncated when data start
#              after 0, inflated when before). Patched default:
#              collapse(x, as_win_tbl = FALSE). All sources (sofa, ...).
# urine24      R/callback-cncpt.R. urine24 passes limits = collapse(res) to
#              fill_gaps() itself, so the fill_gaps default fix does not reach it:
#              the same duration-as-end grid applies (stays with max < 2 * min are
#              dropped, late-starting stays lose their last `min` of data, stays
#              with data before 0 get a grid past the last value). Patched:
#              limits <- collapse(res, as_win_tbl = FALSE); otherwise identical to
#              stock. All sources.
#
# API
# ---
# pricu_register_ricu_patches(names)  apply now if ricu is loaded, else on load.
# pricu_assert_ricu_patches(names)    stop unless every named patch is live.
# pricu_ricu_patch_provenance(names)  list for the _ricu_patches.json record.

PRICU_RICU_VERSION <- "0.6.3"

pricu_ricu_patches <- list(

  trunc_time = list(
    kind = "function",
    name = "trunc_time",
    stock_md5 = "e4e40bbe9557e641103caf43d70bc736",
    fun = function(x, min, max) {
      if (not_null(min)) {
        x <- replace(x, x < min, min)
      }
      if (not_null(max)) {
        x <- replace(x, x > max, max)
      }
      x
    }
  ),

  merge_ranges = list(
    kind = "function",
    name = "merge_ranges",
    stock_md5 = "ada8a2590278e92bb76e6b67a92c0310",
    fun = function(x, lwr_var = index_var(x), upr_var = data_vars(x),
                   max_gap = 0, by_ref = FALSE) {
      assert_that(is_dt(x), has_col(x, lwr_var), has_col(x, upr_var),
                  is_scalar(max_gap), max_gap == 0 || is_interval(max_gap))
      if (!isTRUE(by_ref)) {
        x <- copy(x)
      }
      if (max_gap != 0) {
        x <- x[, c(upr_var) := get(upr_var) + max_gap]
      }
      x <- sort(x, by = c(id_vars(x), lwr_var, upr_var), by_ref = TRUE)
      # Gaps and islands: a new range starts where lwr exceeds the running max
      # of all previous upr values of the same id (closed intervals).
      new_run <- function(lwr, upr) {
        lwr <- as.double(lwr, units = units(upr))
        upr <- as.double(upr)
        c(TRUE, lwr[-1L] > cummax(upr)[-length(upr)])
      }
      grp <- new_names(x, 1L)
      x <- x[, c(grp) := cumsum(new_run(get(lwr_var), get(upr_var))),
             by = c(id_vars(x))]
      expr <- quote(list(min(get(lwr_var)), max(get(upr_var))))
      names(expr) <- c("", lwr_var, upr_var)
      x <- x[, eval(expr), by = c(id_vars(x), grp)]
      x <- rm_cols(x, grp, by_ref = TRUE)
      if (max_gap != 0) {
        x <- x[, c(upr_var) := get(upr_var) - max_gap]
      }
      x
    }
  ),

  fill_gaps = list(
    kind = "function",
    name = "fill_gaps",
    stock_md5 = "d7faa261beda2f9819d18b8afb81ab9c",
    fun = function(x, limits = collapse(x, as_win_tbl = FALSE),
                   start_var = "start", end_var = "end") {
      assert_that(is_unique(x))
      if (is_difftime(limits)) {
        assert_that(has_length(limits, 2L))
        units(limits) <- time_unit(x)
        limits <- unique(x[, id_vars(x), with = FALSE])[,
          c(start_var, end_var) := as.list(limits)
        ]
      }
      if (is_id_tbl(limits)) {
        id_vars <- id_vars(limits)
      } else {
        id_vars <- id_vars(x)
      }
      join <- expand(limits, start_var, end_var, step_size = time_step(x),
                     new_index = index_var(x), keep_vars = id_vars)
      x[unique(join), on = paste(meta_vars(x), "==", meta_vars(join))]
    }
  ),

  urine24 = list(
    kind = "function",
    name = "urine24",
    stock_md5 = "1dbe9b29aa650e768990a7b0bb2d6ac3",
    fun = function(..., min_win = hours(12L), limits = NULL, start_var = "start",
                   end_var = "end", interval = NULL) {
      convert_dt <- function(x) as.double(x, units(interval))
      urine_sum <- function(x) {
        if (length(x) < min_steps) return(NA_real_)
        else sum(x, na.rm = TRUE) * step_factor / length(x)
      }
      res <- collect_dots("urine", interval, ...)
      interval <- check_interval(res)
      min_win <- as_interval(min_win)
      assert_that(min_win > interval, min_win <= hours(24L))
      if (nrow(res) == 0L) {
        res <- rename_cols(res, "urine24", "urine")
        return(res)
      }
      min_steps <- ceiling(convert_dt(min_win) / as.double(interval))
      step_factor <- convert_dt(hours(24L)) / as.double(interval)
      if (is.null(limits)) {
        limits <- collapse(res, as_win_tbl = FALSE)
      }
      res <- fill_gaps(res, limits = limits)
      expr <- substitute(list(urine24 = win_agg_fun(urine)),
                         list(win_agg_fun = urine_sum))
      slide(res, !!expr, hours(24L))
    }
  ),

  aumc_origin = list(
    kind = "s3",
    generic = "load_difftime",
    class = "aumc_tbl",
    stock_md5 = "b45597838ff6a15628bcd0c997e63139",
    fun = function(x, rows, cols = colnames(x), id_hint = id_vars(x),
                   time_vars = ricu::time_vars(x), ...) {
      warn_dots(...)
      # Same row/column/id handling as stock; keep the raw ms (identity).
      dat <- load_eiau(x, {{ rows }}, cols, id_hint, time_vars, identity)
      tvs <- intersect(time_vars, colnames(dat))
      if (length(tvs)) {
        id_col <- id_vars(dat)
        ori <- id_origin(x, id_col, origin_name = "pricu_origin")
        off <- as.numeric(ori[["pricu_origin"]])[match(dat[[id_col]], ori[[id_col]])]
        to_min <- function(t) min_as_mins(as.integer(floor((as.numeric(t) - off) / 6e4)))
        dat <- dat[, c(tvs) := lapply(.SD, to_min), .SDcols = tvs]
      }
      dat
    }
  )
)

.pricu_fingerprint <- function(f) {
  as.character(openssl::md5(paste(deparse(f), collapse = "\n")))
}

.pricu_current <- function(p, ns) {
  if (identical(p$kind, "s3")) {
    utils::getS3method(p$generic, p$class, envir = ns)
  } else {
    get(p$name, envir = ns, inherits = FALSE)
  }
}

.pricu_patched <- function(p) {
  f <- p$fun
  environment(f) <- asNamespace("ricu")
  f
}

.pricu_apply_ricu_patches <- function(names) {
  ver <- as.character(utils::packageVersion("ricu"))
  if (!identical(ver, PRICU_RICU_VERSION)) {
    stop("ricu_patches.R targets ricu ", PRICU_RICU_VERSION, ", found ", ver)
  }
  ns <- asNamespace("ricu")
  for (nm in names) {
    p <- pricu_ricu_patches[[nm]]
    if (is.null(p)) stop("unknown ricu patch: ", nm)
    new <- .pricu_patched(p)
    cur <- .pricu_current(p, ns)
    if (identical(.pricu_fingerprint(cur), .pricu_fingerprint(new))) next  # already applied
    if (!identical(.pricu_fingerprint(cur), p$stock_md5)) {
      stop("ricu patch '", nm, "': stock function fingerprint mismatch; refusing to patch")
    }
    if (identical(p$kind, "s3")) {
      registerS3method(p$generic, p$class, new, envir = ns)
      # Keep the namespace binding consistent with the S3 table.
      bnd <- paste(p$generic, p$class, sep = ".")
      if (exists(bnd, envir = ns, inherits = FALSE)) {
        unlockBinding(bnd, ns)
        assign(bnd, new, envir = ns)
        lockBinding(bnd, ns)
      }
    } else {
      unlockBinding(p$name, ns)
      assign(p$name, new, envir = ns)
      lockBinding(p$name, ns)
    }
  }
  invisible(names)
}

pricu_register_ricu_patches <- function(names) {
  if (isNamespaceLoaded("ricu")) {
    .pricu_apply_ricu_patches(names)
  } else {
    setHook(packageEvent("ricu", "onLoad"),
            function(...) .pricu_apply_ricu_patches(names))
  }
  invisible(names)
}

pricu_assert_ricu_patches <- function(names) {
  if (!isNamespaceLoaded("ricu")) stop("ricu was never loaded; patches not applied")
  ns <- asNamespace("ricu")
  for (nm in names) {
    p <- pricu_ricu_patches[[nm]]
    want <- .pricu_fingerprint(.pricu_patched(p))
    if (!identical(.pricu_fingerprint(.pricu_current(p, ns)), want)) {
      stop("ricu patch '", nm, "' is not active")
    }
    if (identical(p$kind, "s3")) {
      bnd <- paste(p$generic, p$class, sep = ".")
      if (exists(bnd, envir = ns, inherits = FALSE) &&
          !identical(.pricu_fingerprint(get(bnd, envir = ns)), want)) {
        stop("ricu patch '", nm, "': namespace binding not patched")
      }
    }
  }
  invisible(TRUE)
}

pricu_ricu_patch_provenance <- function(names, patch_file) {
  list(
    ricu_version = as.character(utils::packageVersion("ricu")),
    data_table_version = as.character(utils::packageVersion("data.table")),
    r_version = R.version.string,
    patches = as.list(names),
    patch_file_md5 = unname(tools::md5sum(patch_file)),
    stock_md5 = lapply(pricu_ricu_patches[names], `[[`, "stock_md5")
  )
}
