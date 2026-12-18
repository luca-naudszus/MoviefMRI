#!/usr/bin/env python3
"""
Extract parcel time series from denoised BOLD runs (output of denoise.py).
"""

# important basic packages
import argparse
import json
import logging
import sys
from pathlib import Path

# important neuroimaging packages
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.maskers import NiftiLabelsMasker

# initiate logger
log = logging.getLogger("parcellate")

SUFFIX_IN = "desc-denoised_bold.nii.gz"

# find runs
def find_runs(denoised_dir: Path, participants: list[str]) -> list[Path]:
    """Returns all denoised BOLD files"""
    runs = sorted(denoised_dir.glob(f"sub-*/**/func/*{SUFFIX_IN}"))
    wanted = {p.removeprefix("sub-") for p in participants}
    runs = [r for r in runs if r.name.split("_")[0].removeprefix("sub-") in wanted]
    return runs

def main(argv = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDecriptionHelpFormatter)
    #TODO: Add arguments!
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    atlas_table = pd.read_csv(args.atlas_tsv, sep="\t")

    denoised_dir = args.denoised_dir.resolve()
    #TODO: Write find_runs()
    runs = find_runs(denoised_dir, args.participant)

    #TODO: Write parcellate_run()
    status = [parcellate_run(r, denoised_dir, atlas_table, args.seg_label) for r in runs]
    counts = pd.Series(status).value_counts().to_dict()
    log.info("Finished: %s", counts)
    return 0 if "error" not in counts else 2

if __name__ == "__main__":
    sys.exit(main())


