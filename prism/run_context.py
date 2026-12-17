"""Run input and output contract shared by the PRISM profiles."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .acquisition import load_acquisition_profile
from .review import contract
from .codebooks import DESIGNS


@dataclass(frozen=True)
class Profile:
    slots: int
    layers: int
    implementation: str
    calibration_id: str
    color_axes: tuple[str, ...] = ("chn01", "chn02", "chn03")
    layer_axis: str = "chn04"


DEFAULT_PROFILE = contract.PROFILE

PROFILES = {
    **{spec.review_profile: Profile(size, spec.layers, f"prism{size}", spec.calibration_id)
       for size, spec in DESIGNS.items()},
    "prism30_codebook_v1": Profile(30, 2, "prism30", "prism30_raw_identity_v1"),
    "prism31_legacy_v1": Profile(31, 2, "prism31", "prism31_legacy_optics_v1"),
    "prism46_v1": Profile(46, 3, "prism46", "prism46_exp20_optics_v1"),
    "prism64_codebook_v1": Profile(64, 3, "prism64", "prism64_run_calibrated_v1"),
}


def plain(value):
    """Convert NumPy values to plain YAML scalars and collections."""
    if isinstance(value, dict):
        return {plain(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass
class RunContext:
    config_path: Path
    config: dict
    run_id: str
    run_dir: Path
    panel_path: Path
    panel_id: str
    panel: dict
    classes: dict
    options: dict
    profile: Profile
    readout_config_dir: Path | None
    acquisition: dict | None
    acquisition_path: Path | None
    acquisition_sha256: str | None
    config_sha256: str
    panel_sha256: str

    @property
    def review(self):
        return self.config["profile"] == DESIGNS[self.profile.slots].review_profile

    @property
    def channel_manifest(self):
        return {
            "schema": "prism_channels_v1",
            "run_id": self.run_id,
            "profile": self.config["profile"],
            "color_axes": list(self.profile.color_axes),
            "layer_axis": self.profile.layer_axis,
            "acquisition": self.acquisition,
            "acquisition_sha256": self.acquisition_sha256,
        }

    def resolve(self, value):
        path = Path(value)
        return path if path.is_absolute() else (self.config_path.parent / path).resolve()

    @property
    def read_dir(self):
        return self.run_dir / "readout"

    @property
    def log_dir(self):
        return self.run_dir / "logs" / self.profile.implementation

    @property
    def work_dir(self):
        return self.run_dir / "archive" / f"{self.profile.implementation}_intermediates"


def load_context(config_path):
    path = Path(config_path).resolve()
    config_bytes = path.read_bytes()
    config = yaml.safe_load(config_bytes.decode("utf-8-sig"))
    if not isinstance(config, dict) or config.get("schema") not in {"prism_run_v1", "prism_run_v2"}:
        raise ValueError("Expected schema prism_run_v1 or prism_run_v2")
    profile = PROFILES.get(config.setdefault("profile", DEFAULT_PROFILE))
    if profile is None:
        raise ValueError(f"Declare a supported profile: {', '.join(PROFILES)}")
    acquisition_path = None
    acquisition = None
    acquisition_hash = None
    spec = DESIGNS[profile.slots]
    review = config["profile"] == spec.review_profile
    if review and spec.pure and config["schema"] != "prism_run_v2":
        raise ValueError("Pure-layer review requires a v2 acquisition calibration")
    if profile.implementation == "prism64" and config["schema"] != "prism_run_v2":
        raise ValueError("PRISM64 requires an explicit acquisition and calibration profile")
    if config["schema"] == "prism_run_v2":
        acquisition_path = (path.parent / config["acquisition_profile"]).resolve()
        acquisition_bytes = acquisition_path.read_bytes()
        acquisition = load_acquisition_profile(acquisition_path, content=acquisition_bytes)
        acquisition_hash = hashlib.sha256(acquisition_bytes).hexdigest()
        if acquisition["calibration_id"] != profile.calibration_id:
            raise ValueError(
                f"This profile requires calibration {profile.calibration_id!r}. "
                "A different optical setup needs its own qualified calibration."
            )
        declared = acquisition["channels"]
        expected = {*profile.color_axes, profile.layer_axis}
        if not isinstance(declared, dict) or not expected.issubset(declared):
            raise ValueError(f"Acquisition profile requires channel records for {sorted(expected)}")

    def resolve(value):
        return (path.parent / value).resolve()

    run_id = config["run_id"]
    if (not isinstance(run_id, str) or not run_id
            or run_id in {".", ".."} or any(c in run_id for c in "/\\:")):
        raise ValueError("run_id must be a nonempty filename component")
    panel_path = resolve(config["panel"])
    panel_bytes = panel_path.read_bytes()
    table = pd.read_csv(BytesIO(panel_bytes), keep_default_na=False)
    if set(table.columns) != {"probe", "gene", "class"}:
        raise ValueError("Panel columns must be probe,gene,class")
    if (not pd.api.types.is_integer_dtype(table.probe) or table.probe.duplicated().any()
            or set(table.probe) != set(range(1, profile.slots + 1))):
        raise ValueError(f"Panel must contain each PRISM{profile.slots} slot exactly once")
    if not table["class"].isin(["RNA", "protein", "unprinted"]).all():
        raise ValueError("Unknown panel class")
    if not table.gene.map(lambda gene: isinstance(gene, str) and bool(gene.strip())).all():
        raise ValueError("Empty target name")
    if not ((table["class"] == "unprinted") == (table.gene == "-")).all():
        raise ValueError("Unprinted slots must have gene -, printed slots must have a name")

    options = config.get("calling")
    if options is None:
        options = {}
    if review:
        contract.check_config(config, profile.layers)
        if spec.pure:
            from .review.geometry import pure_calibration
            pure_calibration(acquisition, spec)
        if any(gene.casefold() == "other" for gene in table.gene):
            raise ValueError("Other is reserved for unassigned spots")
    elif "mode" in config or "template" in config:
        raise ValueError("mode and template require prism30_review_v1 or another review profile")
    else:
        allowed = set() if profile.implementation in {"prism30", "prism64"} else {
            "sg", "pure_g_ratio", "confidence_threshold", "bin_px",
        }
        if profile.implementation == "prism31":
            allowed.add("gmm_max_shift_fraction")
        if not isinstance(options, dict) or set(options) - allowed:
            raise ValueError("Unsupported calling override")
        if any(type(value) not in {int, float} for value in options.values()):
            raise ValueError("Calling overrides must be numeric")
        for key in ("sg", "pure_g_ratio", "bin_px"):
            if key in options and (not np.isfinite(options[key]) or options[key] <= 0):
                raise ValueError(f"{key} must be finite and positive")
        if not 0 <= options.get("confidence_threshold", .8) <= 1:
            raise ValueError("confidence_threshold must be in [0, 1]")
        limit = options.get("gmm_max_shift_fraction")
        if limit is not None and not 0 <= float(limit) < .5:
            raise ValueError("gmm_max_shift_fraction must be in [0, 0.5)")

    readout_dir = config.get("readout_config_dir")
    if readout_dir and config.get("readout_import"):
        raise ValueError("Select either stitched readout or readout_import")
    return RunContext(
        path, config, run_id, resolve(config["base_dir"]) / f"{run_id}_processed",
        panel_path, str(config.get("panel_id", "configured_panel")),
        dict(zip(table.probe, table.gene)), dict(zip(table.probe, table["class"])),
        options, profile, resolve(readout_dir) if readout_dir else None,
        acquisition, acquisition_path, acquisition_hash,
        hashlib.sha256(config_bytes).hexdigest(), hashlib.sha256(panel_bytes).hexdigest(),
    )
