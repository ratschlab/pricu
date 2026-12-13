# R profile of the ricu probe (probe_ricu.R): records every file passed to
# source(), so the probe can list the patch files the source's wrapper loaded.
#
# R reads it in place of the user's profile (R_PROFILE_USER). That profile is
# still read, from PRICU_PROBE_USER_PROFILE, so the probe sees the same R
# environment as the reference scripts. It is read after the hook is in place,
# so the files it sources are listed too. The harness records its hash.

.pricu_probe_sourced <- character()

source <- function(file, ...) {
  if (is.character(file)) {
    .pricu_probe_sourced <<- c(.pricu_probe_sourced, normalizePath(file, mustWork = FALSE))
  }
  base::source(file, ...)
}

local({
  user_profile <- Sys.getenv("PRICU_PROBE_USER_PROFILE", unset = "")
  if (nzchar(user_profile) && file.exists(user_profile)) {
    base::sys.source(user_profile, envir = globalenv())
  }
})
