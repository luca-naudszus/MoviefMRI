#!/usr/bin/env python3
"""
Extract parcel time series from denoised BOLD runs (output of denoise.py).
"""

# basic packages
import argparse
import json
import logging
import sys
from pathlib import Path

# scientific computing
import numpy as np
import pandas as pd

# neuroimaging packages
import nibabel as nib
from nilearn.maskers import NiftiLabelsMasker

# initiate logger
log = logging.getLogger("parcellate")

SUFFIX_IN = "_desc-denoised_bold.nii.gz"

# find runs
def find_runs(denoised_dir: Path, participants: list[str] | None) -> list[Path]:
    """Returns all denoised BOLD files, optionally only for some participants."""
    runs = sorted(denoised_dir.glob(f"sub-*/**/func/*{SUFFIX_IN}"))
    if participants: 
        wanted = {p.removeprefix("sub-") for p in participants}
        runs = [r for r in runs if r.name.split("_")[0].removeprefix("sub-") in wanted]
    return runs

def parcellate_run(bold: Path, denoised_dir: Path, fmriprep_dir: Path, out_dir: Path, 
                   atlas_img: Path, atlas_tsv: Path, atlas_table: pd.DataFrame, seg_label: str, 
                   overwrite: bool) -> str:
    """Parcellate one run. Returns a status: "ok", "skipped_exists", or "error". """
    rel = bold.relative_to(denoised_dir)
    out_tsv = out_dir / rel.parent / bold.name.replace(
        SUFFIX_IN, f"_seg-{seg_label}_stat-mean_timeseries.tsv"
    )
    if out_tsv.exists() and not overwrite:
        log.info("skip (exists): %s", out_tsv.name)
        return "skipped_exists"
    
    try: 
        # Find brain mask
        # The denoised sidecar says which fMRIPrep file the run came from, the brain mask will sit there. 
        sidecar = json.loads(bold.with_name(bold.name.replace(".nii.gz", ".json")).read_text())
        source = fmriprep_dir / sidecar["Sources"][0]
        mask = source.with_name(source.name.replace("_desc-preproc_bold.nii.gz",
                                                    "_desc-brain_mask.nii.gz"))
        if not mask.exists():
            raise FileNotFoundError(f"brain mask not found: {mask}")
        

        img_hdr = nib.load(bold)
        atl = nib.load(atlas_img)

        # Warn if atlas and data are on different grids (nilearn will then resample the atlas to the data)
        if img_hdr.shape[:3] != atl.shape[:3] or not np.allclose(img_hdr.affine, atl.affine):
            log.warning("%s: atlas and data grids differ, atlas will be resampled", bold.name)

        # Average over voxels of each parcel inside the brain mask
        masker = NiftiLabelsMasker(labels_img=str(atlas_img), # labels
                                   lut=atlas_table[["index", "name"]], # look-up table
                                   mask_img = str(mask), # brain mask
                                   strategy="mean", # strategy: "mean", "median" (or "sum", "minimum", "maxmum", "variance", "standard_deviation")
                                   standardize=None, detrend=False,
                                   )
        ts = masker.fit_transform(str(bold))

        # Put columns back in atlas order. 
        found = [masker.region_names_[i] for i in range(ts.shape[1])]
        df = pd.DataFrame(ts, columns=found).reindex(columns=atlas_table["name"])
        missing = df.columns[df.isna().all()].tolist()
        if missing: 
            log.warning("%s: %d parcel(s) without voxels in the brain mask: %s", 
                        bold.name, len(missing), ", ".join(missing))
        
        # Save output
        out_tsv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_tsv, sep="\t", index=False, na_rep="n/a")

        # Return sidecar
        out_tsv.with_suffix(".json").write_text(json.dumps(dict(
            Sources=[str(rel)],
            Atlas=str(atlas_img),
            AtlasTable=str(atlas_tsv),
            Strategy="mean over voxels inside the fMRIPrep brain mask",
            MissingParcels=missing,
            RepetitionTime=sidecar.get("RepetitionTime"),
        ), indent=2))
        log.info("done: %s (%d volumes x %d parcels, %d missing)", out_tsv.name, df.shape[0], df.shape[1], len(missing))
        return "ok"
    except Exception as e:
        log.error("%s failed: %s", bold.name, e)
        return "error"

def main(argv = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDesscriptionHelpFormatter)
    p.add_argument("denoised_dir", type=Path, help="denoise.py output folder of one strategy")
    p.add_argument("fmriprep_dir", type=Path, help="fMRIPrep folder, used for the brain masks")
    p.add_argument("output_dir", type=Path, help="output for parcel time series")
    p.add_argument("--atlas-img", type=Path, required=True, help="atlas NFfTI (dseg)")
    p.add_argument("--atlas-tsv", type=Path, required=True, help="atlas label table (columns index, name)")
    p.add_argument("--seg-label", default="Schaefer400x7", help="atlas name for output files")
    p.add_argument("--participant", nargs="+", help="optional, can be empty")
    p.add_argument("--overwrite", action="store_true", help="overwrite existing outputs")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    atlas_table = pd.read_csv(args.atlas_tsv, sep="\t")
    if not {"index", "name"} <= set(atlas_table.columns):
        log.error("atlas table needs the columns 'index' and 'name'")
        return 1

    denoised_dir = args.denoised_dir.resolve()
    runs = find_runs(denoised_dir, args.participant)
    if not runs:
        log.error("No denoised runs found in %s", denoised_dir)
        return 1

    # Warn if atlas and data are in different template spaces
    space = next((e for e in runs[0].name.split("_") if e.startswith("space-")), "")
    if space and f"tpl-{space.removeprefix('space-')}" not in args.atlas_img.name:
        log.warning("data are in %s, but the atlas file name does not mention that template", space)

    log.info("%d run(s) to parcellate", len(runs))
    status = [parcellate_run(r, denoised_dir, args.fmriprep_dir.resolve(),
                             args.output_dir.resolve(), args.atlas_img.resolve(), 
                             args.atlas_tsv.resolve(), atlas_table, args.seg_label, args.overwrite) 
                             for r in runs]
    
    counts = pd.Series(status).value_counts().to_dict()
    log.info("Finished: %s", counts)
    return 0 if "error" not in counts else 2

if __name__ == "__main__":
    sys.exit(main())


