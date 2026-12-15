#!/usr/bin/env bash
# Create the conda environment the comparison tests use as their R reference:
# R 4.3 with CRAN ricu 0.6.3 and arrow (Parquet export).
#
#   bash tests/comparison/r_scripts/setup_ricu_env.sh [ENV_NAME]
#
# ENV_NAME defaults to $PRICU_RICU_ENV, else "pricu-cran063" (the default the
# tests look for). Needs mamba or conda on PATH and network access to
# conda-forge and CRAN. ricu is installed from the CRAN source tarball after a
# SHA-256 check. Its dependencies come from conda-forge. R, data.table and fst
# are pinned to the versions the published comparison used. So are units,
# progress and pillar: ricu lists them as suggested only, but uses them when
# they are installed, and without units it cannot convert units (unit concepts
# such as dex then come back empty). The remaining packages resolve to current
# conda-forge builds for R 4.3.

set -euo pipefail

ENV_NAME="${1:-${PRICU_RICU_ENV:-pricu-cran063}}"
RICU_VERSION="0.6.3"
RICU_SHA256="c2fb9a467f05c1c0bb39a1edcea2c02d399a837b7a750d720136bcb115b2ca23"
RICU_TARBALL="ricu_${RICU_VERSION}.tar.gz"
# CRAN serves the current release from src/contrib and older ones from the archive.
RICU_URLS=(
    "https://cran.r-project.org/src/contrib/${RICU_TARBALL}"
    "https://cran.r-project.org/src/contrib/Archive/ricu/${RICU_TARBALL}"
)

if command -v mamba >/dev/null 2>&1; then
    CONDA=mamba
elif command -v conda >/dev/null 2>&1; then
    CONDA=conda
else
    echo "ERROR: neither mamba nor conda found on PATH" >&2
    exit 1
fi

echo "==> Creating conda environment '$ENV_NAME' (R 4.3 + ricu's dependencies) ..."
"$CONDA" create --yes --name "$ENV_NAME" --override-channels -c conda-forge \
    "r-base=4.3.3" "r-data.table=1.17.8" "r-fst=0.9.8" \
    r-arrow r-jsonlite r-curl r-openssl r-readr r-assertthat r-prt r-tibble \
    r-backports r-rlang r-vctrs r-cli r-fansi \
    "r-units=0.8_7" "r-progress=1.2.3" "r-pillar=1.11.0"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "==> Downloading ${RICU_TARBALL} from CRAN ..."
downloaded=0
for url in "${RICU_URLS[@]}"; do
    if curl -fsSL --retry 3 -o "$WORK/$RICU_TARBALL" "$url"; then
        downloaded=1
        break
    fi
done
if [ "$downloaded" -ne 1 ]; then
    echo "ERROR: could not download ${RICU_TARBALL} from CRAN" >&2
    exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$WORK/$RICU_TARBALL" | cut -d' ' -f1)"
else
    actual="$(shasum -a 256 "$WORK/$RICU_TARBALL" | cut -d' ' -f1)"
fi
if [ "$actual" != "$RICU_SHA256" ]; then
    echo "ERROR: SHA-256 mismatch for ${RICU_TARBALL}: got $actual, expected $RICU_SHA256" >&2
    exit 1
fi

echo "==> Installing ricu ${RICU_VERSION} ..."
"$CONDA" run --name "$ENV_NAME" R CMD INSTALL "$WORK/$RICU_TARBALL"

echo "==> Verifying ..."
"$CONDA" run --name "$ENV_NAME" Rscript -e \
    'library(ricu); library(arrow); library(data.table); library(units); stopifnot(packageVersion("ricu") == "0.6.3"); cat("ricu", format(packageVersion("ricu")), "OK\n")'

echo ""
echo "==> Environment '$ENV_NAME' ready. Run the comparison tests with:"
echo "    PRICU_RICU_ENV=$ENV_NAME PRICU_TEST_DATA=/path/to/data pytest -m comparison tests/comparison/"
