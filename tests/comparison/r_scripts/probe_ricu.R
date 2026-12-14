#!/usr/bin/env Rscript
#
# Report the ricu a comparison lane runs against, as it is in effect after the
# source's patches: R and ricu versions, the package origin, the configuration
# path, the files sourced before this script, every function of ricu's
# namespace that differs from the installed package, and the data-source
# configuration ricu reads for the source.
#
# Run through r_commands.rscript_command, so the source's override wrapper
# applies its patches first, exactly as for the reference scripts:
#   Rscript [<override>.R] probe_ricu.R <data_dir> <source_name> <output_dir>
#                                        <interval_hours> <r_import_dir> <label>
# Only <source_name> and <output_dir> are used. The other arguments keep the
# positions the wrappers expect.
#
# Writes <output_dir>/<source_name>/ricu_probe.json. No data is read: the
# harness passes an empty folder as every data path and as RICU_DATA_PATH, from
# the start of the process, and the probe sets RICU_DATA_PATH to an empty
# folder again before loading ricu.
#
# The harness starts this script with R_PROFILE_USER=probe_profile.R, which
# records every file passed to source(). Function texts are written as
# deparsed code. The harness hashes them and keeps only the hashes.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6L) {
  stop("Usage: Rscript probe_ricu.R <data_dir> <source_name> <output_dir> ",
       "<interval_hours> <r_import_dir> <label>")
}
source_name <- args[2L]
out_dir <- file.path(args[3L], source_name)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
empty_data <- file.path(out_dir, "empty_data_path")
dir.create(empty_data, showWarnings = FALSE)
Sys.setenv(RICU_DATA_PATH = normalizePath(empty_data))

suppressPackageStartupMessages(library(ricu))

ns <- asNamespace("ricu")
stock <- new.env()
lazyLoad(file.path(find.package("ricu"), "R", "ricu"), envir = stock)

fun_text <- function(f) {
  paste(deparse(f, width.cutoff = 500L,
                control = c("keepNA", "keepInteger", "niceNames", "showAttributes")),
        collapse = "\n")
}
same_fun <- function(a, b) {
  identical(a, b, ignore.environment = TRUE, ignore.bytecode = TRUE, ignore.srcref = TRUE)
}
stock_fun <- function(nm) {
  if (exists(nm, envir = stock, inherits = FALSE)) get(nm, envir = stock) else NULL
}

functions <- list()
for (nm in sort(ls(ns, all.names = TRUE))) {
  if (startsWith(nm, ".__")) next
  f <- get(nm, envir = ns)
  if (!is.function(f)) next
  g <- stock_fun(nm)
  if (is.null(g)) {
    functions[[nm]] <- list(change = "added", text = fun_text(f))
  } else if (!same_fun(f, g)) {
    functions[[nm]] <- list(change = "replaced", text = fun_text(f))
  }
}
# S3 methods registered for ricu's generics, which a patch can replace without
# touching the namespace binding.
s3 <- ns[[".__S3MethodsTable__."]]
for (nm in sort(ls(s3, all.names = TRUE))) {
  f <- get(nm, envir = s3)
  if (!is.function(f)) next
  g <- stock_fun(nm)
  if (is.null(g) || !same_fun(f, g)) {
    functions[[paste0("S3:", nm)]] <- list(
      change = if (is.null(g)) "added" else "replaced", text = fun_text(f)
    )
  }
}

desc <- utils::packageDescription("ricu")
fields <- c("Version", "Repository", "RemoteType", "RemoteUrl", "RemoteRef",
            "RemoteSha", "GithubRepo", "GithubRef", "GithubSHA1", "Packaged", "Built")
origin <- list()
for (f in fields) {
  if (!is.null(desc[[f]])) origin[[f]] <- as.character(desc[[f]])
}
origin[["LibPath"]] <- dirname(find.package("ricu"))

config <- tryCatch(
  list(value = ricu:::read_src_cfg(source_name)[[source_name]]),
  error = function(e) list(error = conditionMessage(e))
)

env_or_null <- function(name) {
  value <- Sys.getenv(name, unset = NA_character_)
  if (is.na(value)) NULL else value
}

sourced <- get0(".pricu_probe_sourced", envir = globalenv(), inherits = FALSE,
                ifnotfound = character())

probe <- list(
  source = source_name,
  r_version = R.version.string,
  ricu_version = as.character(utils::packageVersion("ricu")),
  origin = origin,
  env = list(
    PRICU_RICU_PATCHES = env_or_null("PRICU_RICU_PATCHES"),
    RICU_CONFIG_PATH = env_or_null("RICU_CONFIG_PATH")
  ),
  config_paths = as.list(ricu::config_paths()),
  sourced = as.list(unique(sourced)),
  functions = functions,
  config = config
)
jsonlite::write_json(
  probe, file.path(out_dir, "ricu_probe.json"),
  auto_unbox = TRUE, null = "null", na = "null", digits = NA, pretty = TRUE
)
cat(sprintf("ricu probe written for %s\n", source_name))
