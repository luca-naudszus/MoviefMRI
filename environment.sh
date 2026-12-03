#!/usr/bin/env bash
# environment.sh
# Prepares neurodesk modules for this project for usage in interactive sessions. 
# 
# Usage: source environment.sh

# Start from a clean slate so no stray modules from a previous session leak in
module purge

# --- Pinned tool versions -----------------------------------------
source "$(dirname "${BASH_SOURCE[0]}")/versions.sh"

module load "datalad/${DATALAD_VERSION}"   || return 1
module load "fmriprep/${FMRIPREP_VERSION}" || return 1
module load "mriqc/${MRIQC_VERSION}"       || return 1

# -------------------------------------------------------------------
module list
