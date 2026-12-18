#!/bin/bash
# parcellation.sh
# Extract Schaefer-400 (7 networks) parcel time series from the denoised data.

# --- Paths -------------------------------------------------------------------
PROJECT=/cluster/work/gess/sbs/MoviefMRI
STRATEGY=compcor_n_compcor--5                      # denoising output to parcellate

SCRIPT=$PROJECT/code/parcellate.py
DENOISED_DIR=$PROJECT/data/derivatives/denoised/$STRATEGY
FMRIPREP_DIR=$PROJECT/data/derivatives/fmriprep
OUT_DIR=$PROJECT/data/derivatives/parcellated/$STRATEGY

ATLAS_DIR=$PROJECT/data/templateflow/tpl-MNI152NLin2009cAsym
ATLAS_IMG=$ATLAS_DIR/tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_seg-7n_scale-400_res-2_dseg.nii.gz
ATLAS_TSV=$ATLAS_DIR/tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_seg-7n_scale-400_dseg.tsv

# --- Environment ---------------------------------------------------------------
source "$PROJECT/code/versions.sh"
module load "$STACK_MODULE" "$PYTHON_MODULE"
set -euo pipefail

# --- Participants ------------------------------------------------------------
# All arguments are participants. 
# No arguments = all participants.
PARTICIPANT_ARGS=()
if [[ $# -gt 0 ]]; then
    PARTICIPANT_ARGS=(--participant "$@")
fi

# --- Run -----------------------------------------------------------------------
"$DENOISE_VENV/bin/python" "$SCRIPT" \
    "$DENOISED_DIR" \
    "$FMRIPREP_DIR" \
    "$OUT_DIR" \
    --atlas-img "$ATLAS_IMG" \
    --atlas-tsv "$ATLAS_TSV" \
    "${PARTICIPANT_ARGS[@]}"