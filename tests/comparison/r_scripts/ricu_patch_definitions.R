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
#               defines age, map, o2sat, supp_o2, vent_ind and sofa_cardio in this way.
# sofa_resp     R/callback-sofa.R. Stock ricu expands the windows of vent_ind to time steps
#               and merges them with pafi. pricu's vent_ind has one row per time step.
#               Patched: merge it as it is. The score is the same code.
# sofa_cardio   R/callback-sofa.R. Stock ricu has no rate per kg in stays without a weight.
#               Patched: read `_dopa60`, `_norepi60`, `_dobu60` and `_epi60`, whose rates assume
#               a weight there (with_assumed_weight() in ricu_patch_ext.R). The score is the
#               same code.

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
      combine_fun <- function(x, y) {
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
