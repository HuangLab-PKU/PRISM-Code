"""Build a portable five-plane TIFF fixture for the PRISM30 walkthrough."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from tifffile import imwrite
import yaml

from examples.prism30_demo import create_demo


def create_stitched(directory: Path) -> None:
    """Render one spot per lattice point and one nucleus per coarse grid cell."""
    create_demo(directory)
    root = directory.resolve()
    run = yaml.safe_load((root / "run.yaml").read_text(encoding="utf-8"))
    run.pop("readout_import")
    run.update(run_id="IMAGE", base_dir=str(root), readout_config_dir=".")
    stitched = root / "IMAGE_processed" / "stitched"
    stitched.mkdir(parents=True)
    raw = pd.read_csv(root / "intensity.csv")
    rng = np.random.default_rng(42)
    height, width = 976, 816
    y, x = np.mgrid[16:976:16, 16:816:16]
    order = rng.permutation(len(raw))[:x.size]
    x, y = x.ravel(), y.ravel()
    channels = []
    for i, (key, dye) in enumerate(zip(("Ye", "B", "R", "G"),
                                         ("TxRed", "FAM", "cy5", "cy3")), 1):
        image = np.zeros((height, width))
        image[y, x] = raw[key].to_numpy()[order] * 12
        filename = f"cyc_1_{dye}.tif"
        imwrite(stitched / filename, (100 + gaussian_filter(image, 1)).astype("uint16"))
        channels.append({"file": filename, "name": f"chn{i:02d}"})
    nuclei = np.zeros((height, width))
    nuclei[48::96, 48::96] = 1
    dapi = 100 + gaussian_filter(nuclei, 9) * 1e7
    imwrite(stitched / "cyc_1_DAPI.tif", dapi.astype("uint16"))
    pd.DataFrame({"Y": y, "X": x, "probe": order // 200 + 1}).to_csv(
        root / "expected.csv", index=False
    )
    readout = {
        "base_dir": str(root), "channels": channels, "detection_method": "tophat",
        "detection_snr": {c["name"]: 2 for c in channels},
        "block_size": [1024, 1024], "block_overlap": [16, 16], "n_workers": 1,
    }
    for name, cfg in (("image", run), ("readout", readout)):
        (root / f"{name}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    create_stitched(parser.parse_args().directory)
