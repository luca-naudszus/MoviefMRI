#!/usr/bin/env python3
"""
Denoise fMRIPrep-preprocessed BOLD data with confound regression (nilearn). 

For each preprocessed run, the script
(1) loads one of nilearn's strategies, optionally adjusted
(2) reads the TR from the JSON sidecar
(3) regresses the confounds out within fMRIPrep's brain mask
(4) writes a BIDS-derivative-style output and a JSON sidecar describing exactly what was done,
and a QC table.

Requirements: pip install nilearn

Preset nilearn definitions and which options each one accepts:
https://nilearn.github.io/stable/modules/generated/nilearn.interfaces.fmriprep.load_confounds_strategy.html

"""
#-- 
# basic packages
import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
#--
# basic scientific packages
import numpy as np
import pandas as pd
from joblib import Parallel, delayed # for parallel processing
# --
# neuronal data packages
import nibabel as nib # NIfTI reading/writing, reads image headers
import nilearn # necessary to read version
from nilearn.image import clean_img, smooth_img # confound regression, censoring, temporal filtering, standardization smoothing
from nilearn.interfaces.fmriprep import load_confounds_strategy # selects regressors of preset strategy from fMRIPrep's confounds file, builds censoring mask
from nilearn.masking import apply_mask, unmask

# Presets and overrides
# simple:       24 motion parameters, WM/CSF means, cosine drift regressors
# scrubbing:    as simple with 8 WM/CSF parameters, 
#               plus censoring of volumes with FD > 0.5 mm or std DVARS > 1.5 (and segments < 5 volumes)
# compcor:      24 motion parameters, anatomical CompCor, cosines
# ica_aroma:    #TODO: uses slightly different outputs, currently not implemented
# global signal regression can be added with --global-signal
PRESETS = {"simple", "scrubbing", "compcor"} #, "ica_aroma"}

# maps argparse attibute names to keyword names that load_confounds_strategy expects
OVERRIDES = {
    "motion": "motion",
    "wm_csf": "wm_csf",
    "global_signal": "global_signal",
    "fd_threshold": "fd_threshold",
    "std_dvars_threshold": "std_dvars_threshold",
    "n_compcor": "n_compcor",
}

# Logger
log = logging.getLogger("denoise")

# Helper functions for file locations
def entities(path: Path): 
    """Parse the BIDS key-value entitites from a file name. 
    
    E.g., "sub-01_ses-1-task-rest_space-MNI_desc-preproc_bold.nii.gz"
    -> {"sub": "01", "ses": "1", "task": "rest", "space": "MNI", "desc": "preproc"}

    Extensions are ignored. 
    """
    return dict(re.findall(r"([a-zA-Z]+)-([a-zA-Z0-9]+)", path.name.split(".")[0]))

def find_runs(fmriprep_dir: Path, space: str, res: str, participants: list[str],
              tasks: list[str], sessions: list[str]):
    """Return all preprocessed BOLD runs matching the space, resolution, and filters. 

    Parameters
    ----------
    fmriprep_dir : root of the fMRIPrep derivatives
    space        : output space label
    res          : resolution label
    participants, tasks, sessions: optional lists for search filtering

    Returns a sorted list of paths. 
    """
    participants = [p.removeprefix("sub-") for p in participants or []]
    tasks = [t.removeprefix("task-") for t in tasks or []]
    sessions = [s.removeprefix("ses-") for s in sessions or []]
    res_part = f"_res-{res}" if res else ""
    pattern = f"*_space-{space}{res_part}_desc-preproc_bold.nii*"
    runs = sorted(fmriprep_dir.glob(f"sub-*/**/func/{pattern}"))
    keep = []
    for r in runs:
        files = entities(r)
        if participants and files.get("sub") not in participants:
            continue
        if tasks and files.get("task") not in tasks:
            continue
        if sessions and files.get("ses") not in sessions:
            continue
        keep.append(r)
    return keep

def get_tr(bold: Path):
    """Returns the repetition time (seconds) of a BOLD run. 

    If there is "RepetitionTime" in the JSON sidecar, it is taken. 
    Else, 4th voxel dimension of NIfTI header (with a warning).
    """
    sidecar = replace_fn(bold, "_bold", "_bold.json")
    if sidecar.exists():
        meta = json.loads(sidecar.read_text())
        if "RepetitionTime" in meta:
            return float(meta["RepetitionTime"])
    tr = float(nib.load(str(bold)).header.get_zooms()[3])
    log.warning("%s: no repetition time in sidecar, using header TR=%.3f s", bold.name, tr)
    return tr

def get_mask(bold: Path):
    """Returns fMRIPrep's mask for this run, or None if it does not exist.
    """
    desc = re.search(r"_desc-[a-zA-Z0-9]+_bold", bold.name).group(0)
    mask = replace_fn(bold, str(desc), "_desc-brain_mask.nii.gz")
    return mask if mask.exists() else None

def replace_fn(bold: Path, old: str, new: str):
    """Returns a sibling path of `bold` with `old` replaced by `new`. 
    Strips the extension first, so `new` has to carry an extension. 
    """
    name = bold.name
    for extension in (".nii.gz", ".nii"):
        if name.endswith(extension):
            name = name[: -len(extension)]
            break
    return bold.with_name(name.replace(old, new))

# Denoise a single run
def denoise_run(bold: Path, fmriprep_dir: Path, out_dir: Path, *,
                strategy: str,
                overrides: dict, smoothing: float | None, 
                standardize: str | None, low_pass: float, high_pass: float,
                max_censored: float, overwrite: bool) -> dict:
    """Denoise one BOLD run and write the outputs. Returns one QC row (dict).
    
    Parameters
    ----------
    bold         : path to the file
    fmriprep_dir : fMRIPrep root, used to mirror the folder structure
    out_dir      : output root for this strategy (includes the label)
    strategy     : nilearn preste name ("simple", "scrubbing", "compcor")
    overrides    : dict of preset options to change, passed to load_confounds_strategy
    smoothing    : Gaussian FWHM in mm applied after cleaning
    standardize  : "zscore_sample", "psc", or None
    low_pass     : low-pass cut-off in Hz or None
    high_pass    : high-pass cut-off in Hz or None
    max_censored : maximum fraction of censored volumes
    overwrite    : if False, skips runs with existing output

    QC dict has always status: "ok", "skipped_exists", "excluded_motion", or "error". 
    """

    # Mirror the input folder structure
    bold_rel = bold.relative_to(fmriprep_dir) 
    # e.g., "_desc-preproc_bold" is replaced by "_desc-denoised_bold"
    desc = re.search(r"_desc-[a-zA-Z0-9]+_bold", bold.name).group(0)
    out_file = out_dir / bold_rel.parent / replace_fn(bold, desc, "_desc-denoised_bold.nii.gz").name

    # start QC row, other fields are added when confounds are loaded
    ents = entities(bold)
    qc = dict(participant=ents["sub"], session=ents.get("ses"),
              task=ents.get("task"), run=bold.name, 
              output=str(out_file), status="ok")

    if out_file.exists() and not overwrite:
        log.info("skip (exists): %s", out_file.name)
        qc["status"] = "skipped_exists"
        return qc

    # joblib runs this function in separate worker processes, configure logger for workers
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    # catch failures in single runs, log, and record
    try:
        tr = get_tr(bold) # get TR
        mask = get_mask(bold) # get fMRIPrep's mask
        if mask is None:
            log.warning("%s: no brain mask found, cleaning all voxels", bold.name)

        # find matching confound timeseries and select important columns for selected strategy
        # sample_mask: indices of volumes to keep after censoring
        confounds, sample_mask = load_confounds_strategy(str(bold), denoise_strategy=strategy, **overrides)

        # save volume numbers before censoring
        n_vols = len(confounds)
        n_kept = n_vols if sample_mask is None else len(sample_mask)
        frac_censored = 1 - n_kept / n_vols

        # read framewise displacement directly from confounds file for QC table
        conf_tsv = bold.with_name(re.sub(r"_space-.*_bold\.nii(\.gz)?$", "_desc-confounds_timeseries.tsv", bold.name))
        fd = pd.read_csv(conf_tsv, sep="\t")["framewise_displacement"]

        # update QC table 
        qc.update(tr=tr, n_volumes=n_vols, n_kept=n_kept,
                  pct_censored=round(100*frac_censored, 1),
                    n_regressors=confounds.shape[1],
                    dof_left=n_kept - confounds.shape[1], # dof_left: degrees of freedom (volumes minus regressors)
                    mean_fd=round(float(fd.mean()), 3)) # mean framewise displacement

        # exclude runs with too much censoring
        if frac_censored > max_censored:
            log.warning("%s: %.0f%% of volumes censored (> %.0f%%), skipped", 
                        bold.name, 100 * frac_censored, 100 * max_censored)
            qc["status"] = "excluded_motion"
            return qc

        # if there are as many regressors as volumes left, raise error
        if qc["dof_left"] < 1:
            raise ValueError(f"more regressors ({confounds.shape[1]}) than retained volumes ({n_kept})")

        # confound regression by nilearn's clean_img
        # (a) removes censored volumes
        # (b) filtering and regression together
        # (c) clean voxels inside the mask
        img = clean_img(bold, confounds=confounds, detrend=False,
                            standardize=standardize, low_pass=low_pass, high_pass=high_pass,
                            t_r = tr, mask_img = mask, clean__sample_mask = sample_mask,
        )

        # optional smoothing
        cleaned = img
        if smoothing:
            cleaned = smooth_img(img, fwhm=smoothing)
            # smoothing spreads signal outside the brain mask, set voxels back to 0
            #TODO: what about standardization then?
            if mask is not None:
                cleaned = unmask(apply_mask(cleaned, mask), mask)

        out_file.parent.mkdir(parents=True, exist_ok=True)

        # reset header because nilearn resets the 4th zoom
        cleaned.header.set_zooms(cleaned.header.get_zooms()[:3] + (tr,))
        cleaned.header.set_xyzt_units("mm", "sec")
        cleaned.to_filename(out_file)

        # save regressors used so analysis can be reproduced
        confounds.to_csv(replace_fn(out_file, "_desc-denoised_bold",
                                    "_desc-denoised_regressors.tsv"), sep = "\t", index=False)

        # BIDS-style sidecar documenting processing
        sidecar = dict(
            Sources=[str(bold_rel)],
            RepetitionTime=tr,
            DenoisingStrategy=strategy,
            StrategyOverrides=overrides,
            NilearnVersion=nilearn.__version__,
            LowPass=low_pass,
            HighPass=high_pass,
            SmoothingFWHM=smoothing,
            Standardize=standardize,
            NumberOfVolumesOriginal=n_vols,
            NumberOfVolumesRetained=n_kept,
            RetainedVolumeIndices=(None if sample_mask is None else np.asarray(sample_mask).tolist()),
        )
        replace_fn(out_file, "_bold", "_bold.json").write_text(
            json.dumps(sidecar, indent=2)
        )
        log.info("done: %s (%d regressors, %d/%d volumes kept)",
                 out_file.name, confounds.shape[1], n_kept, n_vols)
    except Exception as e:
        log.error("%s failed: %s", bold.name, e)
        qc.update(status="error", error=str(e))
    return qc

# QC tables
QC_STR_COLUMNS = {"participant": str, "session": str, "task": str}

def tmp_write(path: Path, text: str):
    """Write `text` to `Path` atomically. 
    
    The text goes to a hidden temporary file first which is then renamed over the target. 
    Parallel jobs never leave half-written files behind. 

    Written by Claude. 
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    
def write_qc(out_dir: Path, qc_df: pd.DataFrame):
    """Write per-participant QC tables and rebuild dataset-wide table. 
    
    Per participant: rows from this call are merged with existing table,s
    so re-running subset of participants or runs updates only those rows
    (except for skipped_exists}. 

    Datset-wide tsv is rebuilt from all per-participant tables afterwards. 

    Written by Claude. 
    """
    for sub, rows in qc_df.groupby("participant"):
        f = out_dir / f"sub-{sub}" / f"sub-{sub}_desc-denoising_qc.tsv"
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            old = pd.read_csv(f, sep="\t", dtype=QC_STR_COLUMNS)
            new = rows[~((rows["status"] == "skipped_exists") & rows["run"].isin(old["run"]))]
            rows = pd.concat([old[~old["run"].isin(new["run"])], new])
        tmp_write(f, rows.sort_values("run").convert_dtypes().to_csv(sep="\t", index=False))

    # concatenate all per-participant tables
    parts = [pd.read_csv(f, sep="\t", dtype=QC_STR_COLUMNS) 
             for f in sorted(out_dir.glob("sub-*/sub-*_desc-denoising_qc.tsv"))]
    tmp_write(out_dir / "denoising_qc.tsv", 
              pd.concat(parts).convert_dtypes().to_csv(sep="\t", index=False))

# CLI
def parse_args(argv = None):
    """Define and parse command-line options. 
    """
    #TODO: Add help? 
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # positional arguments
    p.add_argument("fmriprep_dir", type=Path)
    p.add_argument("output_dir", type=Path)

    # nilearn presets and overrides
    p.add_argument("--strategy", default = "simple", choices=PRESETS)
    p.add_argument("--global-signal", choices=["basic", "power2", "derivatives", "full"])
    p.add_argument("--wm-csf", choices=["basic", "power2", "derivatives", "full"])
    p.add_argument("--motion", choices=["basic", "power2", "derivatives", "full"])
    p.add_argument("--n-compcor", type=int, help="number of aCompCor components (only for --strategy compcor; preset: all)")
    p.add_argument("--fd-threshold", type=float, help="only for --strategy scrubbing")
    p.add_argument("--std-dvars-threshold", type=float, help="only for --strategy scrubbing")

    # which files
    p.add_argument("--space", default = "MNI152NLin2009cAsym")
    p.add_argument("--res", default = "2", help="resolution label of the fMRIPrep output (res-2); empty for native resolution")
    p.add_argument("--participant", nargs="+")
    p.add_argument("--session", nargs="+")
    p.add_argument("--task", nargs="+", help="only these tasks; leave out to process all tasks")

    # cleaning options passed to nilearn's clean_img
    p.add_argument("--low-pass", type=float, default=None)
    p.add_argument("--high-pass", type=float, default=None)
    p.add_argument("--smoothing", type=float, default=None)
    p.add_argument("--standardize", choices=["zscore_sample", "psc"], default=None)

    # run exclusion
    p.add_argument("--max-censored", type=float, default=0.5)

    # parallelism
    p.add_argument("--n-jobs", type=int, default=1)

    # re-running
    p.add_argument("--overwrite", action="store_true")

    return p.parse_args(argv)

def main(argv=None):
    """Command-line interface. Run the whole pipeline. 
    Exit codes: 0 = ok, 1 = no runs found, 2 = some runs failed. 
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    # keep only overrides the user set
    overrides = {kw: getattr(args, opt) for opt, kw in OVERRIDES.items() if getattr(args, opt) is not None}

    # output subfolder name, sorted
    label = "_".join([args.strategy] + [f"{k}--{v}" for k, v in sorted(overrides.items())])

    # absolute paths
    fmriprep_dir = args.fmriprep_dir.resolve()
    out_dir = args.output_dir.resolve() / label

    # leaving out --task processes all tasks
    runs = find_runs(fmriprep_dir, args.space, args.res, args.participant, args.task, args.session)
    if not runs:
        log.error("No matching runs in %s (space=%s).", fmriprep_dir, args.space)
        return 1
    tasks_found = sorted({entities(r).get("task") or "?" for r in runs})
    log.info("Tasks found (%d): %s", len(tasks_found), ",".join(tasks_found))

    log.info("Strategy '%s' %s: %d run(s) to process", args.strategy, overrides or "(preset defaults)", len(runs))

    # process runs in parallel, pass cleaning options by name
    qc = Parallel(n_jobs=args.n_jobs)(
        delayed(denoise_run)(r, fmriprep_dir, out_dir, 
                             strategy=args.strategy, 
                             overrides=overrides,
                             smoothing=args.smoothing,
                             standardize=args.standardize,
                             low_pass=args.low_pass, 
                             high_pass=args.high_pass, 
                             max_censored=args.max_censored,
                             overwrite=args.overwrite,
        ) 
        for r in runs)
    qc_df = pd.DataFrame(qc)
    out_dir.mkdir(parents=True, exist_ok=True)

    # QC tables and BIDS dataset description required for derivatives folder
    write_qc(out_dir, qc_df)
    tmp_write(out_dir / "dataset_description.json", json.dumps(dict(
            Name = f"fMRIPrep denoised",
            BIDSVersion="1.9.0",
            DatasetType="derivative",
            GeneratedBy=[dict(Name="denoise.py (nilearn)")],
        ), indent=2))

    counts = qc_df["status"].value_counts().to_dict()
    log.info("Finished: %s QC table: %s", counts, out_dir / "denoising_qc.tsv")

    # non-zero exit if any run failed
    return 0 if "error" not in counts else 2

if __name__ == "__main__":
    sys.exit(main())
