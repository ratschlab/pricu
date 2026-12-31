# ricu_patch_definitions.R -- in-memory patches for CRAN ricu 0.6.3 where pricu defines a
# concept in another way (see docs/ricu.md). They fix no bug of ricu.
#
# Extends the registry of ricu_patches.R (`pricu_ricu_patches`) with entries of the same
# form (kind, name, stock_md5, fun). Source it AFTER ricu_patches.R.
#
# Patches
# -------
# dict_replace  R/utils-file.R `get_config`. Stock ricu merges the dictionaries of its
#               config directories, but a later one can only add sources to a concept.
#               Patched: a concept that a later dictionary defines in full (with more than
#               `sources`) replaces the earlier one. ricu_ext_config/concept-dict.json
#               defines age, egcs, hba1c, map, mgcs, o2sat, ptt, rass, supp_o2, susp_inf, tgcs,
#               vent_ind, vgcs, wbc, weight, norepi60, epi60, dopa60, dobu60 and sofa_cardio in
#               this way.
#               One with only limits, units and `sources` changes these and keeps the rest of
#               ricu's concept.
# sofa_resp     R/callback-sofa.R. Stock ricu expands the windows of vent_ind to time steps
#               and merges them with pafi. pricu's vent_ind has one row per time step.
#               Patched: merge it as it is. The score is the same code.
# sofa_cardio   R/callback-sofa.R. Stock ricu has no rate per kg in stays without a weight.
#               Patched: read `_dopa60`, `_norepi60`, `_dobu60` and `_epi60`, whose rates assume
#               a weight there (with_assumed_weight() in ricu_patch_ext.R). The score is the
#               same code.
# rec_cncpt_init, rec_cncpt_load
#               R/concept-utils.R, R/concept-load.R. Stock ricu loads all inputs of a derived
#               concept at the same time step. Patched: `interval` can also name single inputs.
#               The others are loaded at the time step of the caller, or at `max_interval` if
#               that is shorter.
# vaso60        R/callback-cncpt.R. Stock ricu loads the rate and the duration by the minute.
#               pricu loads only the duration by the minute. Patched: windows that start within
#               a time step of the rate include it. The rule of one hour is the same.

if (!exists("pricu_ricu_patches", inherits = FALSE)) {
  stop("source ricu_patches.R before ricu_patch_definitions.R")
}

pricu_ricu_patches$dict_replace <- list(
  kind = "function",
  name = "get_config",
  stock_md5 = "736d05e971b452a05a3374df49a6affd",
  fun = function(name, cfg_dirs = config_paths(), combine_fun = c, ...) {

    read_if_exists <- function(x, ...) {

      if (isTRUE(file.exists(x))) {
        read_json(x, ...)
      } else {
        NULL
      }
    }

    assert_that(is.string(name), has_length(cfg_dirs), all_fun(cfg_dirs, is.dir),
                null_or(combine_fun, is.function))

    res <- lapply(file.path(cfg_dirs, paste0(name, ".json")),
                  read_if_exists, ...)

    if (is.null(combine_fun)) {
      return(res)
    }

    if (identical(name, "concept-dict")) {
      stock_combine <- combine_fun
      fields <- c("min", "max", "unit")
      combine_fun <- function(x, y) {
        for (n in intersect(names(x), names(y))) {
          own <- intersect(names(y[[n]]), fields)
          if (length(own) && all(names(y[[n]]) %in% c(fields, "sources"))) {
            x[[n]][own] <- y[[n]][own]
            y[[n]][own] <- NULL
          }
        }
        y <- y[lengths(y) > 0L]
        full <- names(y)[!vapply(y, function(z) identical(names(z), "sources"), logical(1L))]
        stock_combine(x[setdiff(names(x), full)], y)
      }
    }

    Reduce(combine_fun, res, NULL)
  }
)

pricu_ricu_patches$sofa_resp <- list(
  kind = "function",
  name = "sofa_resp",
  stock_md5 = "b77d7c49595a959a65f3b9d6ca062b26",
  fun = function(..., interval = NULL) {

    score_calc <- function(x) {
      fifelse(
        is_true(x < 100), 4L, fifelse(
          is_true(x < 200), 3L, fifelse(
            is_true(x < 300), 2L, fifelse(
              is_true(x < 400), 1L, 0L
            )
          )
        )
      )
    }

    vent_var <- "vent_ind"
    pafi_var <- "pafi"

    cnc <- c(pafi_var, vent_var)
    dat <- collect_dots(cnc, interval, ...)
    dat <- merge(dat[[pafi_var]], dat[[vent_var]], all = TRUE)

    dat <- dat[is_true(get(pafi_var) < 200) & !is_true(get(vent_var)),
               c(pafi_var) := 200]
    dat <- dat[, c("sofa_resp") := score_calc(get(pafi_var))]

    dat <- rm_cols(dat, cnc, by_ref = TRUE)

    dat
  }
)

pricu_ricu_patches$sofa_cardio <- list(
  kind = "function",
  name = "sofa_cardio",
  stock_md5 = "9b72840c97b536e60ad951cdd21b7897",
  fun = function(..., interval = NULL) {

    score_calc <- function(map, dopa, norepi, dobu, epi) {
      fifelse(
        is_true(dopa > 15 | epi > 0.1 | norepi > 0.1), 4L, fifelse(
          is_true(dopa > 5 | (epi > 0 &    epi <= 0.1) |
                          (norepi > 0 & norepi <= 0.1)), 3L, fifelse(
            is_true((dopa > 0 & dopa <= 5) | dobu > 0), 2L, fifelse(
              is_true(map < 70), 1L, 0L
            )
          )
        )
      )
    }

    cnc <- c("map", "_dopa60", "_norepi60", "_dobu60", "_epi60")
    dat <- collect_dots(cnc, interval, ..., merge_dat = TRUE)

    dat <- dat[, c("sofa_cardio") := score_calc(
      get("map"), get("_dopa60"), get("_norepi60"), get("_dobu60"), get("_epi60")
    )]

    dat <- rm_cols(dat, cnc, by_ref = TRUE)

    dat
  }
)

pricu_ricu_patches$rec_cncpt_init <- list(
  kind = "s3",
  generic = "init_cncpt",
  class = "rec_cncpt",
  stock_md5 = "24d25b1ef34b4620a3c8da0970ba3a1d",
  fun = function(x, callback = paste0("rename_data_var('", x[["name"]], "')"),
                 interval = NULL, ..., max_interval = NULL) {

    # max_interval comes last, or R would take the limit `max` of a concept for it
    really_na <- function(x) not_null(x) && is.na(x)

    assert_that(evals_to_fun(callback), all_fun(as.list(interval), is.string),
                null_or(max_interval, is.string))

    x[["items"]] <- as_concept(x[["items"]])

    if (is.list(interval)) {
      assert_that(all(names(interval) %in% names(x[["items"]])))
      interval <- lapply(interval, as.difftime)
    } else if (not_null(interval)) {
      interval <- as.difftime(interval)
    }

    if (not_null(max_interval)) {
      max_interval <- as.difftime(max_interval)
    }

    agg <- rep_arg(x[["aggregate"]], names(x[["items"]]))
    agg[lgl_ply(agg, really_na)] <- list(NULL)

    x[["aggregate"]] <- agg

    if (...length() > 0L) {
      extra <- lst_inv(lapply(list(...), rep_arg, names(x[["items"]])))
    } else {
      extra <- list(NULL)
    }

    todo <- c("callback", "interval", "max_interval", "extra")
    x[todo] <- mget(todo)

    x
  }
)

pricu_ricu_patches$rec_cncpt_load <- list(
  kind = "s3",
  generic = "load_concepts",
  class = "rec_cncpt",
  stock_md5 = "3690b334c9a9789bd4313b43d28f8515",
  fun = function(x, aggregate = NULL, patient_ids = NULL, id_type = "icustay",
                 interval = hours(1L), ..., progress = NULL) {

    do_load_one <- function(x, nme, aggregate, extra, interval, ..., progress) {
      do.call(load_one_concept_helper,
              c(list(x = x, name = nme, aggregate = aggregate), extra,
                list(interval = interval), list(...), list(progress = progress)))
    }

    ext <- list(patient_ids = patient_ids, id_type = id_type, progress = progress)

    sub <- x[["items"]]
    agg <- x[["aggregate"]]
    agg <- Map(coalesce, rep_arg(aggregate, names(agg)), agg)
    agg <- agg[names(sub)]

    own <- x[["interval"]]
    most <- x[["max_interval"]]
    other <- if (not_null(most) && most < interval) most else interval
    int <- lapply(names(sub), function(name) {
      coalesce(if (is.list(own)) own[[name]] else own, other)
    })

    dat <- Map(do_load_one, sub, names(sub), agg, x[["extra"]], int, MoreArgs = ext)

    do_callback(x, dat, ..., interval = interval)
  }
)

pricu_ricu_patches$vaso60 <- list(
  kind = "function",
  name = "vaso60",
  stock_md5 = "562504384642cab17ab45e48bfdfba7e",
  fun = function(..., max_gap = mins(5L), interval = NULL) {

    as_mins <- function(x) `units<-`(x, "mins")

    final_int <- interval

    dat <- list(...)
    dat <- list(rate = dat[[grep("_rate$", names(dat))]], dur = dat[[grep("_dur$", names(dat))]])
    step <- interval(dat[["rate"]])

    if (is.null(final_int)) {
      final_int <- step
    }

    max_gap <- as_interval(max_gap)

    assert_that(is_interval(final_int))

    if (any(int_ply(dat, nrow) == 0L)) {

      res <- dat[["rate"]]
      res <- rename_cols(res[0L], sub, data_vars(res), pattern = "_rate$",
                         replacement = "60")
      res <- change_interval(res, final_int, by_ref = TRUE)

      return(res)
    }

    dur <- dat[["dur"]]
    dva <- data_vars(dur)
    idx <- index_var(dur)
    widen <- interval(dur) != step

    dur <- dur[get(dva) > 0, ]

    dur <- dur[, c(dva) := as_mins(get(idx) + get(dva))]
    dur <- dur[, c(idx) := as_mins(get(idx))]
    dur <- merge_ranges(dur, idx, dva, max_gap = max_gap, by_ref = TRUE)
    dur <- dur[get(dva) - get(idx) >= hours(1L), ]

    if (widen) {
      # The rate is at the start of its time step, so the end can stay where it is
      dur <- dur[, c(idx) := as_mins(re_time(get(idx), step))]
    }

    rate <- dat[["rate"]]
    temp <- new_names(c(colnames(dur), colnames(rate)), 2L)
    rate <- rate[, c(temp) := as_mins(get(index_var(rate)))]

    on.exit(rm_cols(rate, temp, by_ref = TRUE))

    join <- c(
      paste(id_vars(rate), id_vars(dur), sep = " == "),
      paste(temp, c(">=", "<="), c(idx, dva))
    )

    res <- rate[dur, on = join, nomatch = NULL]
    res <- rm_cols(res, temp, by_ref = TRUE)
    res <- rename_cols(res, sub, data_vars(res), by_ref = TRUE,
                       pattern = "_rate$", replacement = "60")

    res <- change_interval(res, final_int, by_ref = TRUE)

    if (max_gap < 0L) {
      res <- unique(res)
    }

    aggregate(res, "max")
  }
)
