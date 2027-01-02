# ricu_patch_ext.R -- generated file, do not edit.
#
# In-memory additions to CRAN ricu 0.6.3 for pricu's extension concepts: the concepts pricu
# ships beyond ricu 0.6.3's dictionary. Their definitions reach ricu through an extra config
# directory (ricu_ext_config/concept-dict.json, on RICU_CONFIG_PATH; ricu adds the concepts of
# every config directory). The callbacks, item classes and concept classes they use are
# added here. A name CRAN ricu already defines is refused, except the few CRAN functions
# listed in pricu_ricu_ext_replace: extended versions (a new argument, aggregate or regex
# option) the extension concepts rely on. Those replace the CRAN function in ricu's namespace
# only after a check that it is the stock one, as the patches of ricu_patches.R do.
# The dictionary also holds concepts that ricu has. Where pricu's items for a dataset differ
# from ricu's, its list replaces ricu's. Where pricu defines the whole concept in another way,
# its definition replaces ricu's (ricu_patch_definitions.R; see docs/ricu.md).
#
# Functions go into an environment attached to the search path ("pricu_ricu_ext"), which
# ricu reaches when it evaluates a callback string; their enclosure is ricu's namespace, so
# they call ricu's internals as ricu's own code does. S3 methods are registered in ricu's
# namespace. Source it AFTER ricu_patches.R; the patch name is "ext".

if (!exists("pricu_ricu_patches", inherits = FALSE)) {
  stop("source ricu_patches.R before ricu_patch_ext.R")
}

PRICU_EXT_DICT_MD5 <- "d314e8a0e292b11eeb4456cbebfea893"

pricu_ricu_ext_functions <- list(
  `anti_coag_ind` = function (..., interval = NULL)
{
    cnc = c("hep_ind", "oth_anti_coag_ind")
    res = collect_nonempty(cnc, interval, ...)
    ind_any(res, "anti_coag_ind", cnc)
},

  `aumc_death_icu` = function (x, val_var, death_date, ...)
{
    idx <- index_var(x)
    x[, `:=`(c(val_var), ricu:::is_true(get(val_var) == "Overleden"))]
    x[get(death_date) - get(idx) > hours(24L), `:=`(c(val_var),
        FALSE)]
    x
},

  `aumc_rate_expand` = function (x, val_var, unit_var, rate_uom, stop_var, rate_unit,
    env, rel_weight = NULL, ...)
{
    res <- rm_na(x, c(unit_var, rate_uom), "any")
    if (!is.null(rel_weight)) {
        res <- add_weight(res, env, "weight")
        res <- res[get(rel_weight), `:=`(c(val_var), get(val_var) *
            get("weight"))]
    }
    hr_to_min <- convert_unit(binary_op(`/`, 60), "min", "uur")
    day_to_min <- convert_unit(binary_op(`/`, 24 * 60), "min",
        "dag")
    res <- hr_to_min(res, val_var, rate_uom)
    res <- day_to_min(res, val_var, rate_uom)
    res <- res[!grepl("/min", get(unit_var), ignore.case = TRUE),
        `:=`(c(unit_var), paste(get(unit_var), "min", sep = "/"))]
    streamline_units <- sub_trans("(unit|units|IE)", "U")
    res <- res[grepl("(unit|units|IE)", get(unit_var), ignore.case = TRUE),
        `:=`(c(val_var, unit_var), list(get(val_var), streamline_units(get(unit_var))))]
    res <- res[!grepl("ml/", get(unit_var), ignore.case = TRUE)]
    expand(res, index_var(x), stop_var, keep_vars = c(id_vars(x),
        val_var, unit_var))
},

  `aumc_rate_instantaneous` = function (x, val_var, unit_var, rate_uom, stop_var, rate_unit,
    env, ...)
{
    res <- x
    res[, `:=`(duration, as.numeric(get(stop_var), units = "mins") -
        as.numeric(get(index_var(x)), units = "mins"))]
    res[duration < 1, `:=`(duration, 1)]
    res[, `:=`(c(val_var), get(val_var)/get("duration"))]
    res <- res[!grepl("/min", get(unit_var), ignore.case = TRUE),
        `:=`(c(unit_var), paste(get(unit_var), "min", sep = "/"))]
    expand(res, index_var(x), stop_var, keep_vars = c(id_vars(x),
        val_var, unit_var))
},

  `blood_prod_ind` = function (..., interval = NULL)
{
    cnc = c("inf_rbc_ind", "ffp_ind", "plat_ind", "inf_alb_ind")
    res = collect_nonempty(cnc, interval, ...)
    ind_any(res, "blood_prod_ind", cnc)
},

  `cf_treat_ind` = function (..., interval = NULL)
{
    cnc = c("adh_ind", "dobu_ind", "dopa_ind", "epi_ind", "levo_ind",
        "milrin_ind", "norepi_ind", "teophyllin_ind")
    res = collect_nonempty(cnc, interval, ...)
    ind_any(res, "cf_treat_ind", cnc)
},

  `clip_upper` = function (val)
function(x) pmin(x, val),

  `collect_nonempty` = function (cnc, interval, ...)
{
    res <- collect_dots(cnc, interval, ...)
    keep <- lgl_ply(res, function(x) nrow(x) > 0L)
    if (!any(keep)) {
        return(res[[1L]])
    }
    reduce(merge, res[keep], all = TRUE)
},

  `diur_ind` = function (..., interval = NULL)
{
    cnc = c("loop_diur_ind", "oth_diur_ind")
    res = collect_nonempty(cnc, interval, ...)
    ind_any(res, "diur_ind", cnc)
},

  `drop_zero_steps` = function (x, val_var, ...)
transform_fun(drop_zeros)(x, val_var),

  `drop_zeros` = function (x)
replace(x, x %in% 0, NA),

  `eicu_rate_without_kg` = function (ml_to_mcg, per_hour = FALSE, return_mg = FALSE)
{
    assert_that(is_number(ml_to_mcg))
    function(x, sub_var, val_var, weight_var, env, ...) {
        fix_units <- convert_unit(c(binary_op(`/`, 60), binary_op(`*`,
            1000), set_val(NA), binary_op(`*`, ml_to_mcg), binary_op(`/`,
            1000), set_val(NA), set_val(NA)), c(sub_trans("/hr$",
            "/min"), sub_trans("^mg/", "mcg/"), "mcg/kg/min",
            sub_trans("^ml/", "mcg/"), sub_trans("^nanograms/",
                "mcg/"), "mcg/kg/min", "mcg/kg/min"), c("/hr$",
            "^mg/", "^units/", "^ml/", "^nanograms/", "^Unknown$",
            "^ml$"))
        remove_kg <- sub_trans("/kg/", "/")
        x <- x[, `:=`(c(val_var), silent_as_num(get(val_var)))]
        x <- add_weight(x, env, weight_var)
        x <- x[, `:=`(c("unit_var"), eicu_extract_unit(get(sub_var)))]
        x <- x[grepl("/kg/", get("unit_var"), ignore.case = TRUE),
            `:=`(c(val_var, "unit_var"), list(get(val_var) *
                get(weight_var), remove_kg(get("unit_var"))))]
        x <- fix_units(x, val_var, "unit_var")
        if (per_hour) {
            x <- x[, `:=`(c(val_var), get(val_var) * 60)]
            x <- x[, `:=`(c("unit_var"), sub_trans("/min", "/hr")(get("unit_var")))]
        }
        if (return_mg) {
            x <- x[, `:=`(c(val_var), get(val_var)/1000)]
            x <- x[, `:=`(c("unit_var"), sub_trans("mcg", "mg")(get("unit_var")))]
        }
        x <- expand_intervals(x, c(val_var, "unit_var"))
        x
    }
},

  `get_sic_ids` = function (x, ids)
{
    load_id("d_references", x, .data$referenceglobalid %in% .env$ids,
        cols = "referenceunit", id_var = "referenceglobalid")
},

  `hirid_admission_type` = function (x, val_var, sub_var, env, ...)
{
    res <- dt_gforce(x, "last", by = id_vars(x), vars = c(sub_var,
        val_var))
    apache_ii <- c(`98` = "Cardiovascular", `99` = "Respiratory",
        `100` = "Gastrointestinal", `101` = "Neurologic", `102` = "Other medical diseases",
        `103` = "Trauma not surgical", `104` = "Metabolic/Endocrinology",
        `105` = "Hematologic", `106` = "Other medical diseases",
        `107` = "(Cardio)vascular surgical", `108` = "Respiratory surgical",
        `109` = "Gastrointestinal surgical", `110` = "Neurologic surgical",
        `111` = "Trauma surgical", `112` = "Renal surgical",
        `113` = "Other surgical", `114` = "Other surgical")
    apache_iv <- c(`190` = "Cardiovascular", `191` = "Respiratory",
        `192` = "Gastrointestinal", `193` = "Neurologic", `194` = "Trauma not surgical",
        `195` = "Metabolic/Endocrinology", `196` = "Hematologic",
        `197` = "Other medical diseases", `198` = "Other medical diseases",
        `199` = "(Cardio)vascular surgical", `200` = "Respiratory surgical",
        `201` = "Gastrointestinal surgical", `202` = "Neurologic surgical",
        `203` = "Trauma surgical", `204` = "Renal surgical",
        `205` = "Other surgical", `206` = "Other medical diseases")
    val <- as.character(res[[val_var]])
    item <- res[[sub_var]]
    kind <- fifelse(item == 9990002, unname(apache_ii[val]),
        fifelse(item == 9990004, unname(apache_iv[val]), NA_character_))
    kind[is.na(kind)] <- "Other"
    set(res, j = val_var, value = kind)
},

  `hirid_death_icu` = function (x, val_var, sub_var, env, ...)
{
    dis <- "discharge_status"
    idx <- index_var(x)
    idc <- id_vars(x)
    res <- dt_gforce(x, "last", by = idc, vars = idx)
    tmp <- load_id(env[["general"]], cols = dis)
    res <- merge(res, tmp[ricu:::is_true(get(dis) == "dead"),
        ])
    res <- res[, `:=`(c(val_var, dis), list(TRUE, NULL))]
    res
},

  `hirid_until_end` = function (x, val_var, grp_var, status_var, ...)
{
    id <- id_vars(x)
    ind <- index_var(x)
    end <- new_names(x)
    span <- function(time, val, status, infusion) {
        if (!776L %in% status || is.na(infusion))
            return(list(time, val, time))
        list(min(time), sum(val, na.rm = TRUE), max(time))
    }
    res <- as.data.table(x)[, span(get(ind), get(val_var), get(status_var),
        .BY[[grp_var]]), by = c(id, grp_var)]
    setnames(res, c(id, grp_var, ind, val_var, end))
    repeat_until_stop(as_ts_tbl(res, id, ind, interval(x)), end,
        val_var)
},

  `ind_any` = function (res, name, cnc)
{
    have <- intersect(cnc, colnames(res))
    if (!length(have)) {
        stop("none of the sub-concepts of `", name, "` has a column: ",
            paste(cnc, collapse = ", "))
    }
    res <- res[, `:=`(c(name), Reduce(`|`, .SD)), .SDcols = have]
    res <- res[, `:=`(c(have), NULL)]
    res
},

  `lead` = function (x)
{
    data.table::shift(x, type = "lead")
},

  `list_split` = function (x, val_var, sep = ",\\s*", ...)
{
    return(x[, `:=`(c(val_var), strsplit(get(val_var), sep))])
},

  `map_imputation` = function (..., interval = NULL)
{
    cnc <- c("map_raw", "sbp", "dbp")
    res <- collect_dots(cnc, interval, ..., merge_dat = TRUE)
    res <- res[, `:=`(map, map_raw)]
    res <- res[is.na(map_raw), `:=`(map, (sbp + 2 * dbp)/3)]
    res <- rm_cols(res, cnc, by_ref = TRUE)
    filter_bounds(res, "map", 0, 250)
},

  `mi_death_icu` = function (x, transfers, icu_wards, ...)
{
    id <- id_vars(transfers)
    lead <- function(x) data.table:::shift(x, type = "lead")
    transfers[, `:=`(is_last, ricu:::is_true(lead(eventtype) ==
        "discharge"))]
    last_ward <- transfers[, .(ward = ward[is_last]), by = c(id)]
    last_ward[, `:=`("is_icu", .(ricu:::is_true(ward %in% icu_wards)))]
    dat <- data_var(x)
    x[(last_ward[is_icu == FALSE]), `:=`(c(dat), 0L)]
    x[, `:=`(c(dat), ricu:::is_true(get(dat) == 1L))]
    x
},

  `miiv_death_icu` = function (x, env, ...)
{
    icu_wards <- sort(unique(env[["icustays"]]$first_careunit))
    trf <- env[["transfers"]][, c("hadm_id", "eventtype", "careunit",
        "intime")]
    trf <- trf[!is.na(hadm_id)]
    data.table::setorderv(trf, c("hadm_id", "intime"))
    lead <- function(x) data.table::shift(x, type = "lead")
    trf[, `:=`(is_last, ricu:::is_true(lead(eventtype) == "discharge")),
        by = "hadm_id"]
    last_ward <- trf[(is_last), list(ward = careunit[.N]), by = "hadm_id"]
    non_icu <- unique(last_ward[!(ward %in% icu_wards), "hadm_id"])
    non_icu <- change_id(as_id_tbl(non_icu, "hadm_id"), id_vars(x),
        as_src_cfg(env), keep_old_id = FALSE)
    dat <- data_var(x)
    x[get(id_vars(x)) %in% non_icu[[id_vars(non_icu)]], `:=`(c(dat),
        0L)]
    x[, `:=`(c(dat), ricu:::is_true(get(dat) == 1L))]
    x
},

  `miiv_icd_code_version_filter` = function (x, val_var, version_var, target_version = 9)
{
    function(x, val_var, version_var, ...) {
        x <- x[get(version_var) == target_version]
        res <- rm_cols(x, version_var, by_ref = TRUE)
        return(res)
    }
},

  `miiv_rate_no_weight` = function (x, val_var, unit_var, stop_var, weight_var, env, dose_var = NULL,
    doseunit_var = NULL, ...)
{
    if (!is.null(dose_var) && !is.null(doseunit_var)) {
        x <- x[, `:=`("duration_min", pmax(1, as.double(get(stop_var) -
            get(index_var(x)), units = "mins")))]
        x <- x[is.na(get(unit_var)), `:=`(c(val_var, unit_var),
            list(get(dose_var)/get("duration_min"), paste0(get(doseunit_var),
                "/min")))]
        x <- x[get(doseunit_var) != "dose", ]
    }
    x <- add_weight(x, env, weight_var)
    remove_kg <- sub_trans("/kg/", "/")
    x <- x[grepl("/kg/", get(unit_var), ignore.case = TRUE),
        `:=`(c(val_var, unit_var), list(get(val_var) * get(weight_var),
            remove_kg(get(unit_var))))]
    expand(x, index_var(x), stop_var, keep_vars = c(id_vars(x),
        val_var, unit_var))
},

  `miiv_year_correction_callback` = function (in_var, out_var)
{
    fun <- function(..., interval = NULL) {
        cnc <- c(in_var, "_admityear", "_anchoryear")
        res <- collect_dots(cnc, interval, ..., merge_dat = TRUE)
        res[, `:=`(shift, as.integer(format(as.Date(get("_admityear")),
            "%Y")) - get("_anchoryear"))]
        res[is.na(shift), `:=`(shift, 0)]
        res[, `:=`(c(out_var), get(in_var) + shift)]
        res[, `:=`(c(cnc, "shift"), NULL)]
        if (identical(out_var, "age"))
            res <- filter_bounds(res, "age", 0, 120)
        res
    }
    return(fun)
},

  `mimic_cv_rate_no_weight` = function (x, val_var, unit_var, stop_var, grp_var, env, dose_var = NULL,
    doseunit_var = NULL, ...)
{
    if (!is.null(dose_var) && !is.null(doseunit_var)) {
        x <- x[!grepl("(ml|meq)", get(doseunit_var), ignore.case = TRUE)]
        x <- x[, `:=`("duration_min", pmax(1, as.double(get(stop_var) -
            get(index_var(x)), units = "mins")))]
        x <- x[is.na(get(unit_var)), `:=`(c(val_var, unit_var),
            list(get(dose_var)/get("duration_min"), paste0(get(doseunit_var),
                "/min")))]
        x <- x[get(doseunit_var) != "dose", ]
    }
    x <- add_weight(x, env, "weight")
    remove_kg <- sub_trans("kg", "")
    x <- x[grepl("kg", get(unit_var), ignore.case = TRUE), `:=`(c(val_var,
        unit_var), list(get(val_var) * get("weight"), remove_kg(get(unit_var))))]
    streamline_units <- sub_trans("(unit|units|UNIT|UNITS|_U)",
        "U")
    x <- x[grepl("(unit|units)", get(unit_var), ignore.case = TRUE),
        `:=`(c(val_var, unit_var), list(get(val_var), streamline_units(get(unit_var))))]
    unit_to_unit1 <- convert_unit(binary_op(`*`, 1), "U/min",
        "Umin")
    unit_to_unit2 <- convert_unit(binary_op(`*`, 1), "U/hr",
        "Uhr")
    unit_to_unit3 <- convert_unit(binary_op(`*`, 1), "mg/hr",
        "mghr")
    unit_to_unit4 <- convert_unit(binary_op(`*`, 1), "mcg/min",
        "mcgmin")
    x <- unit_to_unit1(x, val_var, unit_var)
    x <- unit_to_unit2(x, val_var, unit_var)
    x <- unit_to_unit3(x, val_var, unit_var)
    x <- unit_to_unit4(x, val_var, unit_var)
    streamline_hr <- sub_trans("/(hour|hr|h)", "/min")
    x <- x[grepl("/(hour|hr|h)", get(unit_var), ignore.case = TRUE),
        `:=`(c(val_var, unit_var), list(get(val_var)/60, streamline_hr(get(unit_var))))]
    conv_g <- sub_trans("g/min", "mg/min")
    x <- x[grepl("/(hour|hr|h)", get(unit_var), ignore.case = TRUE),
        `:=`(c(val_var, unit_var), list(get(val_var) * 1000,
            conv_g(get(unit_var))))]
    mcg_to_mg <- convert_unit(binary_op(`/`, 1000), "mg/min",
        "mcg/min")
    x <- mcg_to_mg(x, val_var, unit_var)
    expand_intervals(x, c(val_var, unit_var), grp_var)
},

  `mimic_death_icu` = function (x, env, ...)
{
    icu_wards <- sort(unique(env[["icustays"]]$first_careunit))
    transfers <- load_ts(env[["transfers"]], id_var = "hadm_id",
        index_var = "intime", interval = mins(1L))
    transfers <- change_id(transfers, "icustay", as_src_cfg(env),
        id_type = TRUE)
    rename_cols(transfers, "ward", "curr_careunit", by_ref = TRUE)
    mi_death_icu(x, transfers, icu_wards, ...)
},

  `mimic_mv_rate_no_weight` = function (x, val_var, unit_var, stop_var, env, dose_var = NULL,
    doseunit_var = NULL, ...)
{
    if (!is.null(dose_var) && !is.null(doseunit_var)) {
        x <- x[, `:=`("duration_min", pmax(1, as.double(get(stop_var) -
            get(index_var(x)), units = "mins")))]
        x <- x[is.na(get(unit_var)), `:=`(c(val_var, unit_var),
            list(get(dose_var)/get("duration_min"), paste0(get(doseunit_var),
                "/min")))]
        x <- x[get(doseunit_var) != "dose", ]
    }
    x <- add_weight(x, env, "weight")
    remove_kg <- sub_trans("/kg/", "/")
    x <- x[grepl("/kg/", get(unit_var), ignore.case = TRUE),
        `:=`(c(val_var, unit_var), list(get(val_var) * get("weight"),
            remove_kg(get(unit_var))))]
    streamline_units <- sub_trans("(unit|units|UNIT|UNITS|_U)",
        "U")
    x <- x[grepl("(unit|units)", get(unit_var), ignore.case = TRUE),
        `:=`(c(val_var, unit_var), list(get(val_var), streamline_units(get(unit_var))))]
    unit_to_unit1 <- convert_unit(binary_op(`*`, 1), "U/min",
        "Umin")
    unit_to_unit2 <- convert_unit(binary_op(`*`, 1), "U/hr",
        "Uhr")
    unit_to_unit3 <- convert_unit(binary_op(`*`, 1), "mg/hr",
        "mghr")
    unit_to_unit4 <- convert_unit(binary_op(`*`, 1), "mcg/min",
        "mcgmin")
    x <- unit_to_unit1(x, val_var, unit_var)
    x <- unit_to_unit2(x, val_var, unit_var)
    x <- unit_to_unit3(x, val_var, unit_var)
    x <- unit_to_unit4(x, val_var, unit_var)
    streamline_hr <- sub_trans("/(hour|hr|h)", "/min")
    x <- x[grepl("/(hour|hr|h)", get(unit_var), ignore.case = TRUE),
        `:=`(c(val_var, unit_var), list(get(val_var)/60, streamline_hr(get(unit_var))))]
    conv_g <- sub_trans("g/min", "mg/min")
    x <- x[grepl("/(hour|hr|h)", get(unit_var), ignore.case = TRUE),
        `:=`(c(val_var, unit_var), list(get(val_var) * 1000,
            conv_g(get(unit_var))))]
    mcg_to_mg <- convert_unit(binary_op(`/`, 1000), "mg/min",
        "mcg/min")
    x <- mcg_to_mg(x, val_var, unit_var)
    expand(x, index_var(x), stop_var, keep_vars = c(id_vars(x),
        val_var, unit_var))
},

  `o2sat_lab_first` = function (..., interval = NULL)
{
    cnc <- c("sao2", "spo2")
    res <- collect_dots(cnc, interval, ..., merge_dat = TRUE)
    res <- res[, `:=`(o2sat, sao2)]
    res <- res[is.na(sao2), `:=`(o2sat, spo2)]
    res <- filter_bounds(res, "o2sat", 50, 100)
    res <- rm_cols(res, cnc, by_ref = TRUE)
    res
},

  `pain_killer_ind` = function (..., interval = NULL)
{
    cnc = c("op_pain_ind", "nonop_pain_ind")
    res = collect_nonempty(cnc, interval, ...)
    ind_any(res, "pain_killer_ind", cnc)
},

  `pf_ratio` = function (..., interval = NULL)
{
    cnc <- c("po2", "fio2")
    res <- collect_dots(cnc, interval, ..., merge_dat = TRUE)
    res <- res[, `:=`(c("pf_ratio"), 100 * get("po2")/get("fio2"))]
    res <- rm_cols(res, cnc)
    res
},

  `qsofa_score4` = function (...)
{
    res <- qsofa_score(..., win_length = hours(4L))
    res[, `:=`(c("qsofa4", "qsofa"), list(get("qsofa"), NULL))]
    res
},

  `rel_urine_rate` = function (..., interval = NULL)
{
    cnc <- c("urine_rate", "weight")
    res <- collect_dots(cnc, interval, ..., merge_dat = TRUE)
    res <- res[, `:=`(c("rel_urine_rate"), get(cnc[1L])/get(cnc[2L]))]
    res <- rm_cols(res, cnc)
    res
},

  `repeat_until_stop` = function (x, stop_var, val_var, ...)
{
    x <- x[is.na(get(stop_var)), `:=`(c(stop_var), get(index_var(x)))]
    expand(x, start_var = index_var(x), end_var = stop_var, step_size = time_step(x),
        keep_vars = colnames(x))
},

  `repeat_with_last` = function (concept, ...)
{
    force(concept)
    ids <- c(...)
    function(x, val_var, stop_var, env, ...) {
        ind <- index_var(x)
        x <- data.table::setorderv(data.table::copy(x), c(id_vars(x),
            ind))
        from <- new_names(x)
        x <- set(x, j = from, value = x[[ind]])
        res <- repeat_until_stop(x, stop_var, val_var)
        part <- load_dictionary(src_name(env), concept)
        items <- part[[concept]][["items"]]
        with_id <- vapply(items, function(it) any(ids %in% it[["ids"]]),
            logical(1L))
        part[[concept]][["items"]] <- items[with_id]
        last <- load_concepts(part, interval = interval(x), id_type = id_name_to_type(env,
            id_vars(x)), verbose = FALSE)
        if (nrow(last)) {
            by <- stats::setNames(meta_vars(res), meta_vars(last))
            row <- as.data.table(last)[as.data.table(res), on = by,
                roll = TRUE, which = TRUE]
            use <- which(last[[index_var(last)]][row] >= res[[from]])
            set(res, use, val_var, last[[concept]][row[use]])
        }
        rm_cols(res, from)
    }
},

  `sed_ind` = function (..., interval = NULL)
{
    cnc = c("benzdia_ind", "prop_ind", "oth_sed_ind")
    res = collect_nonempty(cnc, interval, ...)
    ind_any(res, "sed_ind", cnc)
},

  `set_val_nan` = function (val)
function(x) {
    x[!is.na(x)] <- val
    x
},

  `set_val_nan_nonzero` = function (val)
function(x) {
    x[x == 0] <- NA
    x[!is.na(x)] <- val
    x
},

  `sic_death` = function (x, val_var, adm_time, ..., env)
{
    cid <- "caseid"
    if (!identical(id_vars(x), cid)) {
        stop("sic_death needs the case level (", cid, "), got ",
            paste(id_vars(x), collapse = ", "))
    }
    raw <- load_src(as_src_tbl(env, "cases"), cols = c(cid, "offsetofdeath"))
    dth <- as.numeric(raw[["offsetofdeath"]])[match(x[[cid]],
        raw[[cid]])]
    x <- x[, `:=`(c(val_var), is_true(dth - as.numeric(get(val_var)) <
        72 * 3600))]
    x
},

  `sofa_score4` = function (...)
{
    res <- sofa_score(..., win_length = hours(4L))
    res[, `:=`(c("sofa4", "sofa"), list(get("sofa"), NULL))]
    res
},

  `urine_rate` = function (x, max_gap = hours(24L), interval = NULL, id_type = "icustay")
{
    id <- id_var(x)
    ind <- index_var(x)
    res <- rename_cols(x, "urine", old = data_var(x))
    res[, `:=`(tm, as.numeric(get(ind) - data.table::shift(get(ind)),
        units = "hours")), by = c(id)]
    res[, `:=`(tm, ifelse(tm == 0, 1, tm))]
    res[, `:=`(tm, ifelse(is.na(tm) | tm > max_gap, 1, tm))]
    res[, `:=`(val_var, urine/tm)]
    cols_rm <- c("tm", "urine")
    res <- rm_cols(res, cols_rm, skip_absent = TRUE, by_ref = TRUE)
    res
},

  `vent_window` = function (..., match_win = hours(6L), min_length = mins(30L),
    interval = NULL)
{
    subset_true <- function(x, col) x[is_true(get(col))]
    calc_dur <- function(x, y) fifelse(is.na(y), x + match_win,
        y - x)
    final_int <- interval
    cnc <- c("vent_start", "vent_end", "mech_vent")
    res <- collect_dots(cnc, NULL, ...)
    interval <- check_interval(res)
    if (is.null(final_int)) {
        final_int <- interval
    }
    match_win <- as_interval(match_win)
    min_length <- as_interval(min_length)
    assert_that(is_interval(final_int), min_length < match_win,
        interval < min_length)
    if (has_rows(res[[3L]])) {
        assert_that(nrow(res[[1L]]) == 0L, nrow(res[[2L]]) ==
            0L)
        res <- res[[3L]][, `:=`(c("vent_window", "mech_vent"),
            list(!is.na(get("mech_vent")), NULL))]
        res <- change_interval(res, final_int, by_ref = TRUE)
        return(res)
    }
    assert_that(nrow(res[[3L]]) == 0L)
    units(match_win) <- units(interval)
    units(min_length) <- units(interval)
    cnc <- cnc[-3L]
    res <- Map(subset_true, res[-3L], cnc)
    var <- "vent_dur"
    if (has_rows(res[[2L]])) {
        idx_vars <- chr_ply(res, index_var)
        res[[2L]] <- res[[2L]][, `:=`(c(var, idx_vars[2L]), list(get(idx_vars[2L]),
            get(idx_vars[2L]) - mins(1L)))]
        jon <- chr_ply(do.call(map, c("c", lapply(rev(res), meta_vars))),
            paste, collapse = " == ")
        res <- res[[2L]][res[[1L]], roll = -match_win, on = jon]
        res <- res[, `:=`(c(var, cnc), list(calc_dur(get(idx_vars[2L]),
            get(var)), NULL, NULL))]
        res <- res[get(var) >= min_length, ]
    }
    else {
        res <- res[[1L]][, `:=`(c(var, "vent_start"), list(match_win,
            NULL))]
    }
    res <- change_interval(res, final_int, by_ref = TRUE)
    res <- aggregate(res, "max")
    res <- res[, `:=`(c("vent_window"), TRUE)]
    as_win_tbl(res, dur_var = var, by_ref = TRUE)
},

  `with_assumed_weight` = function (callback)
{
    assumed <- c(Female = 70, Male = 80)
    assumed_unknown_sex <- 75
    assumed_newborn <- 3
    newborn_before <- 1/12
    fill_weight <- function(x, env, var_name = "weight") {
        recorded <- var_name %in% colnames(x)
        x <- add_weight(x, env, var_name)
        fill <- function(x, concept, kg) {
            col <- new_names(x)
            x <- add_concept(x, env, concept, col)
            known <- as.double(x[[var_name]])
            set(x, j = var_name, value = fifelse(is.na(known),
                kg(x[[col]]), known))
            rm_cols(x, col)
        }
        if (recorded)
            x <- fill(x, "_infusion_weight", as.double)
        x <- fill(x, "_age", function(age) {
            age <- as.double(age)
            fifelse(age > 0 & age < newborn_before, assumed_newborn,
                NA_real_)
        })
        fill(x, "sex", function(sex) {
            kg <- unname(assumed[as.character(sex)])
            fifelse(is.na(kg), assumed_unknown_sex, kg)
        })
    }
    environment(callback) <- list2env(list(add_weight = fill_weight),
        parent = environment(callback))
    callback
}
)

pricu_ricu_ext_s3 <- list(
  `do_callback.sic_itm` = list(generic = "do_callback", class = "sic_itm", fun = function (x, ...)
{
    if (is.null(get_itm_var(x, "unit_var"))) {
        x <- try_add_vars(x, unit_var = "referenceunit")
    }
    NextMethod()
}),

  `do_itm_load.sic_itm` = list(generic = "do_itm_load", class = "sic_itm", fun = function (x, id_type = "icustay", interval = hours(1L))
{
    res <- NextMethod()
    if (is.null(get_itm_var(x, "unit_var"))) {
        unt <- x[["units"]]
        res <- merge(res, unt, by = get_itm_var(x, "sub_var"),
            all.x = TRUE)
    }
    res
}),

  `init_itm.sic_itm` = list(generic = "init_itm", class = "sic_itm", fun = function (x, table, sub_var, ids, callback = "identity_callback",
    ...)
{
    assert_that(is.string(table), has_length(ids), is.character(ids) ||
        is_intish(ids))
    x[["table"]] <- table
    units <- get_sic_ids(x, ids)
    units <- rename_cols(rm_na(units), sub_var, "referenceglobalid")
    todo <- c("ids", "units")
    x[todo] <- mget(todo)
    complete_tbl_itm(x, callback, sub_var, ...)
}),

  `prepare_query.sic_itm` = list(generic = "prepare_query", class = "sic_itm", fun = function (x)
{
    ids <- x[["ids"]]
    lst <- list(col = as.name(get_itm_var(x, "sub_var")), id = ids)
    if (length(ids) == 1L) {
        substitute(is_fun(col, id), c(lst, list(is_fun = is_val)))
    }
    else if (is.character(ids)) {
        substitute(col %chin% id, lst)
    }
    else {
        substitute(col %in% id, lst)
    }
}),

  `init_cncpt.integer_cncpt` = list(generic = "init_cncpt", class = "integer_cncpt", fun = function (x, unit = NULL, min = NULL, max = NULL, ...)
{
    warn_dots(...)
    assert_that(null_or(unit, is.character), null_or(unit, has_length),
        null_or(min, is.number), null_or(max, is.number), null_or(x[["aggregate"]],
            is.string))
    todo <- c("unit", "min", "max")
    x[todo] <- mget(todo)
    try_add_vars(x, unit_var = TRUE)
}),

  `load_concepts.integer_cncpt` = list(generic = "load_concepts", class = "integer_cncpt", fun = function (x, aggregate = NULL, ..., progress = NULL)
{
    force_int <- force_type("integer")
    res <- load_concepts(as_item(x), ..., progress = progress)
    res <- set(res, j = "val_var", value = force_int(res[["val_var"]]))
    res <- filter_bounds(res, "val_var", x[["min"]], x[["max"]])
    res <- report_set_unit(res, "unit_var", "val_var", x[["unit"]])
    res <- rm_cols(res, setdiff(data_vars(res), "val_var"), by_ref = TRUE)
    res <- rename_cols(res, x[["name"]], "val_var", by_ref = TRUE)
    res <- stats::aggregate(x, res, aggregate)
    concept_name <- x[["name"]]
    res <- set(res, j = concept_name, value = force_int(res[[concept_name]]))
    res
}),

  `max.integer_cncpt` = list(generic = "max", class = "integer_cncpt", fun = function (x, ...)
warn_dot_ident(x[["max"]])),

  `min.integer_cncpt` = list(generic = "min", class = "integer_cncpt", fun = function (x, ...)
warn_dot_ident(x[["min"]])),

  `units.integer_cncpt` = list(generic = "units", class = "integer_cncpt", fun = function (x)
x[["unit"]]),

  `init_cncpt.character_cncpt` = list(generic = "init_cncpt", class = "character_cncpt", fun = function (x, ...)
{
    dots <- list(...)
    assert_that(is_disjoint(names(x), names(dots)), null_or(x[["aggregate"]],
        is.string))
    x[names(dots)] <- dots
    x
}),

  `load_concepts.character_cncpt` = list(generic = "load_concepts", class = "character_cncpt", fun = function (x, aggregate = NULL, ..., progress = NULL)
{
    force_character <- force_type("character")
    res <- load_concepts(as_item(x), ..., progress = progress)
    res <- set(res, j = "val_var", value = force_character(res[["val_var"]]))
    res <- rm_cols(res, setdiff(data_vars(res), "val_var"), by_ref = TRUE)
    res <- rename_cols(res, x[["name"]], "val_var", by_ref = TRUE)
    stats::aggregate(x, res, aggregate)
})
)

pricu_ricu_ext_replace <- list(
  `dt_gforce` = list(kind = "function", name = "dt_gforce", stock_md5 = "ae4c21a9e06c3115436319e643368430", fun = function (x, fun = c("mean", "median", "min", "max", "sum", "prod",
    "var", "sd", "first", "last", "any", "all", "list", "concat",
    "median_low"), by = meta_vars(x), vars = data_vars(x), na_rm = !fun %in%
    c("first", "last"))
{
    col_is_lgl <- function(col, tbl) is.logical(tbl[[col]])
    col_is_chr <- function(col, tbl) is.character(tbl[[col]])
    .N <- NULL
    if (getOption("datatable.optimize") < 2L) {
        warn_ricu("the setting `datatable.optimize` prevents GForce optimizations\n                   from being applied.",
            "gforce_disabled")
    }
    fun <- match.arg(fun)
    if (fun %in% c("first", "last") && isTRUE(na_rm))
        warn_arg("na_rm")
    assert_that(is.flag(na_rm), all(c(vars, by) %in% colnames(x)))
    if (fun %in% c("any", "all")) {
        assert_that(lgl_ply(vars, col_is_lgl, x), !"N" %in% c(by,
            vars))
    }
    if (fun == "concat") {
        assert_that(lgl_ply(vars, col_is_chr, x), !"N" %in% c(by,
            vars))
    }
    median_low <- function(x) {
        if (length(x) == 1L)
            return(x)
        sort(x, na.last = TRUE)[max(1L, (sum(!is.na(x)) + 1L)%/%2L)]
    }
    switch(fun, mean = x[, lapply(.SD, mean, na.rm = na_rm),
        by = by, .SDcols = vars], median = x[, lapply(.SD, median,
        na.rm = na_rm), by = by, .SDcols = vars], min = x[, lapply(.SD,
        min, na.rm = na_rm), by = by, .SDcols = vars], max = x[,
        lapply(.SD, max, na.rm = na_rm), by = by, .SDcols = vars],
        sum = x[, lapply(.SD, sum, na.rm = na_rm), by = by, .SDcols = vars],
        prod = x[, lapply(.SD, prod, na.rm = na_rm), by = by,
            .SDcols = vars], var = x[, lapply(.SD, var, na.rm = na_rm),
            by = by, .SDcols = vars], sd = x[, lapply(.SD, sd,
            na.rm = na_rm), by = by, .SDcols = vars], first = x[,
            first(.SD), by = by, .SDcols = vars], last = x[,
            last(.SD), by = by, .SDcols = vars], any = {
            x <- x[, lapply(.SD, sum, na.rm = na_rm), by = by,
                .SDcols = vars]
            x <- x[, `:=`(c(vars), lapply(.SD, as.logical)),
                .SDcols = vars]
            x
        }, all = {
            x <- x[, c(lapply(.SD, sum, na.rm = na_rm), .N),
                by = by, .SDcols = vars]
            x <- x[, `:=`(c(vars), lapply(.SD, `==`, get("N"))),
                .SDcols = vars]
            x <- x[, `:=`(c("N"), NULL)]
            x
        }, list = x[, lapply(.SD, list), by = by, .SDcols = vars],
        concat = x[, lapply(.SD, paste, collapse = " [RICUCHARSEP] "),
            by = by, .SDcols = vars], median_low = x[, lapply(.SD,
            median_low), by = by, .SDcols = vars])
}),

  `eicu_rate_units` = list(kind = "function", name = "eicu_rate_units", stock_md5 = "6ff9113a0d6e02e905d25e2b35d79f9d", fun = function (ml_to_mcg, mcg_to_units, per_hour = FALSE)
{
    assert_that(is_number(ml_to_mcg), is_number(mcg_to_units),
        is.logical(per_hour))
    function(x, sub_var, val_var, env, ...) {
        fix_units <- convert_unit(c(binary_op(`/`, 60), binary_op(`*`,
            1000), set_val(NA), binary_op(`*`, ml_to_mcg), binary_op(`*`,
            mcg_to_units)), c(sub_trans("/hr$", "/min"), sub_trans("^mg/",
            "mcg/"), "units/min", sub_trans("^ml/", "mcg/"),
            sub_trans("^mcg/", "units/")), c("/hr$", "^mg/",
            "/kg/", "^ml/", "^mcg/"))
        x <- x[, `:=`(c(val_var), silent_as_num(get(val_var)))]
        x <- x[, `:=`(c("unit_var"), eicu_extract_unit(get(sub_var)))]
        x <- fix_units(x, val_var, "unit_var")
        if (per_hour) {
            x <- x[, `:=`(c(val_var), get(val_var) * 60)]
            x <- x[, `:=`(c("unit_var"), sub_trans("/min", "/hour")(get("unit_var")))]
        }
        x <- expand_intervals(x, c(val_var, "unit_var"))
        x
    }
}),

  `prepare_query.rgx_itm` = list(kind = "s3", generic = "prepare_query", class = "rgx_itm", stock_md5 = "69d8f6416b5fa4f650516221071c3e02", fun = function (x)
{
    substitute(grepl(rgx, col, ignore.case = TRUE, perl = TRUE),
        list(col = as.name(get_itm_var(x, "sub_var")), rgx = x[["regex"]]))
}),

  `vent_ind` = list(kind = "function", name = "vent_ind", stock_md5 = "cc24fc46de204445a239573ff3b0590a", fun = function (..., interval = NULL)
{
    cnc = c("airway", "tv", "peep", "peak", "fio2", "etco2",
        "ps", "plateau")
    res = collect_dots(cnc, interval, ..., merge_dat = TRUE)
    res[, `:=`(c("vent_ind", "airway", "tv", "peep", "peak",
        "fio2", "etco2", "ps", "plateau"), list(!is.na(get("airway")) |
        is_true(tv > 0) | is_true(peep > 0) | is_true(peak >
        0) | is_true(fio2 >= 22) | is_true(etco2 > 0) | is_true(ps >
        0) | is_true(plateau > 0), NULL, NULL, NULL, NULL, NULL,
        NULL, NULL, NULL))]
    res
}),

  `supp_o2` = list(kind = "function", name = "supp_o2", stock_md5 = "06e2c7177d0c40f89fa77e33cae975d4", fun = function (..., interval = NULL)
{
    vent_var <- "vent_window"
    fio2_var <- "fio2"
    res <- collect_dots(c(vent_var, fio2_var), interval, ...)
    res <- merge(res[[fio2_var]], expand(res[[vent_var]], aggregate = "any"),
        all = TRUE)
    res <- res[, `:=`(c("supp_o2", vent_var, fio2_var), list(is_true(get(vent_var) |
        get(fio2_var) > 21), NULL, NULL))]
    res
}),

  `susp_inf` = list(kind = "function", name = "susp_inf", stock_md5 = "70b6084cd5279aa05ed6c6c4eb8f4c3a", fun = function (..., abx_count_win = hours(24L), abx_min_count = 1L,
    positive_cultures = FALSE, si_mode = c("and", "or", "abx_ind",
        "samp"), abx_win = hours(24L), samp_win = hours(72L),
    by_ref = TRUE, keep_components = FALSE, interval = NULL)
{
    rename_si <- function(x) {
        rename_cols(x, "susp_inf", data_vars(x), by_ref = TRUE)
    }
    si_mode <- match.arg(si_mode)
    abx_count_win <- as_interval(abx_count_win)
    abx_win <- as_interval(abx_win)
    samp_win <- as_interval(samp_win)
    assert_that(is.count(abx_min_count), is.flag(positive_cultures),
        is.flag(by_ref), is.flag(keep_components))
    cnc <- c("abx_ind", "samp")
    res <- collect_dots(cnc, interval, ...)
    time_unit <- units(attr(res, "ival_checked"))
    if (positive_cultures) {
        samp_fun <- "sum"
    }
    else {
        samp_fun <- quote(list(samp = .N))
    }
    if (!isTRUE(by_ref)) {
        res <- lapply(res, copy)
    }
    cmbn_fun <- switch(si_mode, and = si_and, or = si_or, abx_ind = function(abx_ind,
        samp, ...) rename_si(abx_ind), samp = function(abx_ind,
        samp, ...) rename_si(samp))
    cmbn_fun(si_abx(res[["abx_ind"]], abx_count_win, abx_min_count),
        si_samp(aggregate(res[["samp"]], samp_fun)), `units<-`(abx_win,
            time_unit), `units<-`(samp_win, time_unit), keep_components)
}),

  `si_abx` = list(kind = "function", name = "si_abx", stock_md5 = "03c0c685af8d469442f2ea6ca25cf3b1", fun = function (x, count_win, min_count)
{
    if (min_count > 1L) {
        x <- slide(x, list(abx_ind = sum(get("abx_ind"), na.rm = TRUE)),
            before = hours(0L), after = count_win)
    }
    set(x, j = "abx_ind", value = x[["abx_ind"]] >= min_count)
}),

  `si_and` = list(kind = "function", name = "si_and", stock_md5 = "be5fa30657539d41e04c83680d4379a9", fun = function (abx_ind, samp, abx_win, samp_win, keep)
{
    assert_that(has_rows(abx_ind), has_rows(samp), msg = "\n    calling `susp_inf()` with `si_mode = and` requires data from both `abx_ind`\n    and `samp` concepts")
    do_roll <- function(x, y, win) {
        met_y <- meta_vars(y)
        if (keep) {
            y[x, c(met_y, "samp_time", "abx_time"), with = FALSE,
                roll = -win, nomatch = NULL, on = paste(met_y,
                  meta_vars(x), sep = " == ")]
        }
        else {
            y[x, met_y, with = FALSE, roll = -win, nomatch = NULL,
                on = paste(met_y, meta_vars(x), sep = " == ")]
        }
    }
    if (keep) {
        samp_idx <- index_var(samp)
        abx_idx <- index_var(abx_ind)
        samp <- samp[, `:=`(c("samp_time"), get(samp_idx))]
        abx_ind <- abx_ind[, `:=`(c("abx_time"), get(abx_idx))]
    }
    res <- rbind(do_roll(abx_ind, samp, abx_win), do_roll(samp,
        abx_ind, samp_win))
    if (keep) {
        rmv <- duplicated(res, by = meta_vars(res))
        if (any(rmv)) {
            msg_progress("removing {sum(rmv)} duplicate si events")
            res <- res[!rmv, ]
        }
    }
    else {
        res <- unique(res)
    }
    res <- res[, `:=`(c("susp_inf"), TRUE)]
    res
}),

  `si_or` = list(kind = "function", name = "si_or", stock_md5 = "183f81534adfa8abbcd5fe23fbf99e94", fun = function (abx_ind, samp, abx_win, samp_win, keep)
{
    if (keep) {
        samp_idx <- index_var(samp)
        abx_idx <- index_var(abx_ind)
        samp <- samp[, `:=`(c("samp_time"), get(samp_idx))]
        abx_ind <- abx_ind[, `:=`(c("abx_time"), get(abx_idx))]
    }
    res <- merge(abx_ind, samp, all = TRUE)
    res <- res[get("abx_ind") | get("samp"), ]
    res <- rm_cols(res, c("abx_ind", "samp"))
    res <- res[, `:=`(c("susp_inf"), TRUE)]
    res
})
)

# --- machinery (from ricu_patch_ext_machinery.R.in) ---

# The extension concept definitions: an extra ricu config directory next to this file. It is
# the first on the path, so its definitions win over those of the other directories.
# The wrapper sets `r_scripts`, the directory of this file.
pricu_ext_config_dir <- file.path(r_scripts, "ricu_ext_config")
local({
  dict <- file.path(pricu_ext_config_dir, "concept-dict.json")
  if (!identical(unname(tools::md5sum(dict)), PRICU_EXT_DICT_MD5)) {
    stop("ricu_ext_config/concept-dict.json md5 differs from the one ricu_patch_ext.R was ",
         "generated for; regenerate the R patches")
  }
  old <- Sys.getenv("RICU_CONFIG_PATH", unset = "")
  paths <- c(normalizePath(pricu_ext_config_dir), if (nzchar(old)) strsplit(old, ",")[[1L]])
  Sys.setenv(RICU_CONFIG_PATH = paste(unique(paths), collapse = ","))
})

.pricu_ext_env <- function() {
  if (!"pricu_ricu_ext" %in% search()) {
    attach(NULL, name = "pricu_ricu_ext", warn.conflicts = FALSE)
  }
  as.environment("pricu_ricu_ext")
}

.pricu_apply_ext <- function() {
  ver <- as.character(utils::packageVersion("ricu"))
  if (!identical(ver, PRICU_RICU_VERSION)) {
    stop("ricu_patch_ext.R targets ricu ", PRICU_RICU_VERSION, ", found ", ver)
  }
  ns <- asNamespace("ricu")
  e <- .pricu_ext_env()
  for (nm in names(pricu_ricu_ext_functions)) {
    f <- pricu_ricu_ext_functions[[nm]]
    environment(f) <- ns
    if (exists(nm, envir = e, inherits = FALSE)) {
      if (identical(get(nm, envir = e), f)) next
      stop("ricu ext: ", nm, " already attached with other code")
    }
    if (exists(nm, envir = ns, inherits = TRUE)) {
      stop("ricu ext: ", nm, " is already defined for ricu; the patch only adds")
    }
    assign(nm, f, envir = e)
  }
  for (m in pricu_ricu_ext_s3) {
    f <- m$fun
    environment(f) <- ns
    cur <- utils::getS3method(m$generic, m$class, optional = TRUE, envir = ns)
    if (!is.null(cur)) {
      if (identical(deparse(cur), deparse(f))) next
      stop("ricu ext: S3 method ", m$generic, ".", m$class, " exists in ricu; the patch only adds")
    }
    registerS3method(m$generic, m$class, f, envir = ns)
  }
  # Extended CRAN functions: the same fingerprint-checked replacement as ricu_patches.R.
  for (nm in names(pricu_ricu_ext_replace)) {
    p <- pricu_ricu_ext_replace[[nm]]
    new <- .pricu_patched(p)
    cur <- .pricu_current(p, ns)
    if (identical(.pricu_fingerprint(cur), .pricu_fingerprint(new))) next
    if (!identical(.pricu_fingerprint(cur), p$stock_md5)) {
      stop("ricu ext: ", nm, ": stock function fingerprint mismatch; refusing to replace")
    }
    if (identical(p$kind, "s3")) {
      registerS3method(p$generic, p$class, new, envir = ns)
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
  invisible(TRUE)
}

.pricu_base_register <- pricu_register_ricu_patches
pricu_register_ricu_patches <- function(names) {
  .pricu_base_register(setdiff(names, "ext"))
  if ("ext" %in% names) {
    if (isNamespaceLoaded("ricu")) {
      .pricu_apply_ext()
    } else {
      setHook(packageEvent("ricu", "onLoad"), function(...) .pricu_apply_ext())
    }
  }
  invisible(names)
}

.pricu_base_assert <- pricu_assert_ricu_patches
pricu_assert_ricu_patches <- function(names) {
  .pricu_base_assert(setdiff(names, "ext"))
  if ("ext" %in% names) {
    ns <- asNamespace("ricu")
    for (nm in names(pricu_ricu_ext_functions)) {
      f <- pricu_ricu_ext_functions[[nm]]
      environment(f) <- ns
      if (!identical(get(nm, envir = ns, inherits = TRUE), f)) {
        stop("ricu ext: ", nm, " is not reachable from ricu")
      }
    }
    for (m in pricu_ricu_ext_s3) {
      cur <- utils::getS3method(m$generic, m$class, optional = TRUE, envir = ns)
      f <- m$fun
      environment(f) <- ns
      if (is.null(cur) || !identical(deparse(cur), deparse(f))) {
        stop("ricu ext: S3 method ", m$generic, ".", m$class, " is not registered")
      }
    }
    for (nm in names(pricu_ricu_ext_replace)) {
      p <- pricu_ricu_ext_replace[[nm]]
      if (!identical(.pricu_fingerprint(.pricu_current(p, ns)), .pricu_fingerprint(.pricu_patched(p)))) {
        stop("ricu ext: replacement ", nm, " is not active")
      }
    }
    paths <- strsplit(Sys.getenv("RICU_CONFIG_PATH"), ",")[[1L]]
    if (!normalizePath(pricu_ext_config_dir) %in% paths) {
      stop("ricu ext: the extension config directory is not on RICU_CONFIG_PATH")
    }
  }
  invisible(TRUE)
}

.pricu_base_provenance_ext <- pricu_ricu_patch_provenance
pricu_ricu_patch_provenance <- function(names, patch_file) {
  res <- .pricu_base_provenance_ext(setdiff(names, "ext"), patch_file)
  if ("ext" %in% names) {
    res$patches <- as.list(names)
    res$ext <- list(functions = as.list(names(pricu_ricu_ext_functions)),
                    s3 = as.list(names(pricu_ricu_ext_s3)),
                    replace = lapply(pricu_ricu_ext_replace, `[[`, "stock_md5"),
                    dict_md5 = PRICU_EXT_DICT_MD5)
  }
  res
}
