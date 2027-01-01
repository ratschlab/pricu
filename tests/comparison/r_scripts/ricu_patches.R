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
# create_intervals  R/utils-ts.R. The last recorded rate of an infusion lasts
#              `overhang` (1 h), the others `max_len` (6 h) at most, and one time step
#              is subtracted from that. At a longer step the end lies before the start
#              and expand() drops the rate. Patched: both limits are at least one step.
#              Several records in one step still leave only the last one. Same sources
#              as trunc_time.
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
# norepi_equiv R/callback-cncpt.R. aggregate() without a function takes the median of the
#              drugs of a time step, so a second drug can lower the dose.
#              Patched: the drugs are added up, and a step without any rate stays
#              missing. Each drug has one row per step here, as load_concepts() combines
#              its rows first unless aggregate is FALSE. All sources.
# id_value     R/concept-load.R `load_concepts.itm`. If the value of a concept is an id of
#              the source, as in `admission_id`, one column has two roles: the change of the
#              id or the callback then takes the id away or the rows. Patched: the value is
#              copied to a column of its own before the id changes, for items that read no
#              other column. ricu 0.6.3 has no such concept itself, the added ones do. All
#              sources.
#              The same method also gives the HiRID rates other callbacks. ricu divides a dose by
#              the time step. pricu divides it by the time since the previous record of the
#              infusion, adds up what runs at the same time, and lets a dose given at once count
#              in its own step only. pricu_hirid_rate() and pricu_hirid_rate_kg() do so for
#              records by the minute: they give each minute its rate, take the mean of the minutes
#              with a rate per step, and add the doses given at once.
#
# API
# ---
# pricu_register_ricu_patches(names)  apply now if ricu is loaded, else on load.
# pricu_assert_ricu_patches(names)    stop unless every named patch is live.
# pricu_ricu_patch_provenance(names)  list for the _ricu_patches.json record.

PRICU_RICU_VERSION <- "0.6.3"

# A HiRID rate gets the callback below. Other items stay as they are.
pricu_hirid_item <- function(x, interval) {
  if (any(grepl("hirid_rate", x[["callback"]], fixed = TRUE))) {
    own <- sprintf("pricu_hirid_rate\\1(%s)", as.double(interval, units = "mins"))
    x[["callback"]] <- gsub("hirid_rate(_kg)?", own, x[["callback"]])
    x[["data_vars"]][["status_var"]] <- "recordstatus"
  }
  x
}

pricu_hirid_rate <- function(step) {
  function(x, val_var, unit_var, grp_var, status_var, ...) {
    unit <- table(x[[unit_var]])
    unit <- names(unit)[which.max(unit)]
    pricu_hirid_by_step(x, val_var, unit_var, grp_var, status_var, unit, step)
  }
}

pricu_hirid_rate_kg <- function(step) {
  function(x, val_var, unit_var, grp_var, status_var, env, ...) {
    x <- x[get(unit_var) == "mg", c(val_var, unit_var) := list(1000 * get(val_var), "\u00b5g")]
    x <- pricu_hirid_by_step(x, val_var, unit_var, grp_var, status_var, "\u00b5g", step)
    x <- add_weight(x, env, "weight")
    x[, c(val_var, unit_var, "weight") := list(get(val_var) / get("weight"), "mcg/kg/min", NULL)]
  }
}

# Doses in `unit` of records by the minute, as one rate per minute for each step. A minute has the
# sum of its rates, and a step the mean of its minutes with a rate above 0. A dose given at once is
# divided by the step. A dose in another unit does not count, but the next one starts at its time.
# A rate has 12 digits, as the sum of parts of a dose can miss the last one.
pricu_hirid_by_step <- function(x, val_var, unit_var, grp_var, status_var, unit, step) {
  id <- id_vars(x)
  ind <- index_var(x)
  infusion <- c("id", "grp", "once")
  dose <- as.double(x[[val_var]])
  dose[!(x[[unit_var]] %in% unit | dose %in% 0)] <- NA_real_
  d <- data.table::data.table(
    id = x[[id]], grp = x[[grp_var]], at = as.double(x[[ind]], units = "mins"), dose = dose,
    once = is.na(x[[grp_var]]) | x[[status_var]] %in% c(544, 780)
  )
  d <- d[, list(dose = sum(dose, na.rm = TRUE), known = any(!is.na(dose))), by = c(infusion, "at")]
  data.table::setorderv(d, c(infusion, "at"))
  rows <- d[, list(n = .N), by = infusion][["n"]]
  row <- sequence(rows)
  rows <- rep(rows, rows)
  before <- function(y) c(NA_real_, y[-length(y)])[seq_along(y)]
  first <- !d$once & rows > 1L & row == 1L
  # a dose at the start of an infusion counts with the next record
  dose <- ifelse(d$known, d$dose, NA_real_) + ifelse(before(first) %in% 1, before(d$dose), 0)
  len <- d$at - before(d$at)
  once <- d$once | rows == 1L | (rows == 2L & row == 2L & len <= 1)
  counts <- !first & !is.na(dose)
  to_step <- function(at) floor(at / step) * step

  use <- which(counts & !once)
  row <- rep(use, len[use])
  minutes <- data.table::data.table(
    id = d$id[row], at = d$at[row] - len[row] + sequence(len[use]) - 1, rate = (dose / len)[row]
  )
  minutes <- minutes[, list(rate = sum(rate)), by = c("id", "at")]
  runs <- minutes[, c("at") := to_step(at)]
  runs <- runs[, list(rate = sum(rate) / max(1, sum(rate > 0))), by = c("id", "at")]
  use <- which(counts & once)
  spikes <- data.table::data.table(id = d$id[use], at = to_step(d$at[use]), rate = dose[use] / step)
  res <- rbind(runs, spikes)[, list(rate = signif(sum(rate), 12)), by = c("id", "at")]

  unit <- rep(paste0(unit, "/min"), nrow(res))
  res <- data.table::data.table(res$id, mins(res$at), res$rate, unit)
  data.table::setnames(res, c(id, ind, val_var, unit_var))
  as_ts_tbl(res, id, ind, mins(step))
}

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

  create_intervals = list(
    kind = "function",
    name = "create_intervals",
    stock_md5 = "9a74b9fa35ad392187326728702c78d3",
    fun = function(x, by_vars = id_vars(x), overhang = hours(1L),
                   max_len = hours(6L), end_var = "endtime") {
      assert_that(is_ts_tbl(x), has_cols(x, by_vars),
                  is_interval(overhang), is_scalar(overhang),
                  is_interval(max_len), is_scalar(max_len),
                  is.string(end_var), is_disjoint(end_var, colnames(x)))
      idx_var <- index_var(x)
      inteval <- interval(x)
      if (overhang < inteval) overhang <- inteval
      if (max_len < inteval) max_len <- inteval
      x <- x[, c(end_var) := padded_diff(get(idx_var), overhang), by = c(by_vars)]
      x <- x[, c(end_var) := `units<-`(
             trunc_time(get(end_var), 0L, max_len) - inteval, units(inteval))]
      x <- x[, c(end_var) := get(idx_var) + get(end_var)]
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

  norepi_equiv = list(
    kind = "function",
    name = "norepi_equiv",
    stock_md5 = "878cf9a29c8859e5e481191bd79d791d",
    fun = function(..., interval = NULL) {
      multiply_rename <- function(x, fact, col) {
        x <- x[, c(col) := get(col) * fact]
        x <- rename_cols(x, "norepi_equiv", col)
        x
      }
      cnc <- c("epi_rate", "norepi_rate", "dopa_rate", "adh_rate", "phn_rate")
      res <- collect_dots(cnc, interval, ...)
      res <- map(multiply_rename, res, 1 / c(1, 1, 150, 0.4, 10), cnc)
      res <- rbind_lst(res, fill = TRUE)
      total <- agg_or_na(sum)
      aggregate(res, total)
    }
  ),

  id_value = list(
    kind = "s3",
    generic = "load_concepts",
    class = "itm",
    stock_md5 = "4067960d09984414df5fa425bbbfa974",
    fun = function(x, patient_ids = NULL, id_type = "icustay", interval = hours(1L), ...) {
      warn_dots(..., ok_args = "keep_components")
      x <- pricu_hirid_item(x, interval)
      by_minute <- any(grepl("pricu_hirid", x[["callback"]], fixed = TRUE))
      val <- get_itm_var(x, "val_var")
      own_id <- isTRUE(val %in% id_var_opts(x)) && identical(colnames(x), val)
      if (own_id && identical(get_target(x), "id_tbl")) {
        src <- as_src_tbl(x)
        trg <- id_var(as_id_cfg(x)[id_type])
        res <- load_difftime(src, !!prepare_query(x), val, trg, character(0L))
        res <- res[, c("id_value") := get(val)]
        res <- rm_cols(res, setdiff(val, id_vars(res)))
        res <- change_id(res, trg, src, cols = character(0L), keep_old_id = FALSE)
        x[["data_vars"]][["val_var"]] <- "id_value"
      } else {
        res <- do_itm_load(x, id_type, interval = if (by_minute) mins(1L) else interval)
      }
      res <- merge_patid(res, patient_ids)
      res <- do_callback(x, res)
      if (is_ts_tbl(res)) {
        res <- change_interval(res, interval, index_var(res), by_ref = TRUE)
      }
      res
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
    # R turns an error in a load hook into a message and goes on, so end the process here.
    setHook(packageEvent("ricu", "onLoad"), function(...) {
      tryCatch(.pricu_apply_ricu_patches(names), error = function(e) {
        message(conditionMessage(e))
        quit(save = "no", status = 1L)
      })
    })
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
