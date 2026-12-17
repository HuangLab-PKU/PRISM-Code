"""Raster and coordinate contracts for figures used to draw manual gates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import yaml

from prism.gene_calling.base import ClassificationResult
from prism.gene_calling.evaluator import ClassificationEvaluator
from prism.gene_calling.layer_figures import export_manual_gate_layers


def test_shared_exporter_keeps_screen_sized_pairs_and_exact_mapping(tmp_path):
    data = pd.DataFrame({'color_dim_1': [-.3, .2, .1],
                         'color_dim_2': [.1, .3, -.1],
                         'chn04/A': [.2, 1., 1.], 'G_layer': [0, 1, 1]})
    result = ClassificationResult(labels=np.array([1, 16, -1]))
    # A user-wide tight-save setting must not change the gate's pixel extent.
    with plt.rc_context({'savefig.bbox': 'tight'}):
        masks = [data['G_layer'].to_numpy() == layer for layer in range(3)]
        export_manual_gate_layers(data, result.labels, masks, tmp_path,
                                  {1: '#0072B2', 16: '#E69F00'})
    for layer in (1, 2, 3):
        for row in (1, 2):
            with Image.open(tmp_path / f'{row}-layer{layer}.png') as image:
                assert image.size == (800, 700)
    meta = yaml.safe_load((tmp_path / 'layer_figures.yaml').read_text())
    assert [meta['layers'][i]['n_spots'] for i in (1, 2, 3)] == [1, 1, 0]
    assert meta['XRANGE'][0] + 800 * meta['px_size'] == pytest.approx(.8)
    assert meta['YRANGE'][1] - 700 * meta['px_size'] == pytest.approx(-.6)
    # First/last pixel centers remain inside the intended coordinates.
    assert -.8 + .5 * meta['px_size'] == pytest.approx(-.799)
    assert .8 - 699.5 * meta['px_size'] == pytest.approx(-.599)


def test_gate_export_keeps_all_assigned_rows(tmp_path):
    n = 200_001
    data = pd.DataFrame({'color_dim_1': np.zeros(n), 'color_dim_2': np.zeros(n)})
    export_manual_gate_layers(data, np.ones(n, dtype=int),
                              [np.ones(n, dtype=bool)], tmp_path,
                              {1: '#0072B2'}, point_size=.05)
    meta = yaml.safe_load((tmp_path / 'layer_figures.yaml').read_text())
    assert meta['sampling'] == 'none'
    assert meta['layers'][1]['n_spots'] == n


@pytest.mark.parametrize('bad', ['length', 'nonfinite'])
def test_rejects_unmappable_input(tmp_path, bad):
    data = pd.DataFrame({'color_dim_1': [np.nan if bad == 'nonfinite' else 0.],
                         'color_dim_2': [0.]})
    labels = np.array([1, 2] if bad == 'length' else [1])
    with pytest.raises(ValueError):
        export_manual_gate_layers(data, labels, [np.array([True])],
                                  tmp_path, {1: '#0072B2'})


@pytest.mark.parametrize("joint", [False, True])
def test_generic_overview_sampling_does_not_limit_gate_export(tmp_path, monkeypatch, joint):
    from types import SimpleNamespace
    from prism.gene_calling import evaluator

    # Non-contiguous indices ensure the overview and layer masks use positions.
    data = pd.DataFrame({
        "color_dim_1": [-.3, -.1, .1, .2, .3],
        "color_dim_2": [.1, .2, .3, .1, .1],
        "chn04/A": [.01, .1, .2, .3, .5],
        "G_layer": [0, 0, 0, 0, 0] if joint else [0, 1, 2, 2, -1],
    }, index=[15, 24, 26, 50, 67])
    method = SimpleNamespace(use_layers=False, use_4d_ratios_only=True,
                             num_per_layer=21, g_layer_num=3, preprocess=lambda x: x)
    labels = np.array([1, 22, 43, 63, 64 if joint else -1])
    monkeypatch.setattr(evaluator, "OVERVIEW_LIMIT", 2)
    path = ClassificationEvaluator({}).visualize_channel_space(
        ClassificationResult(labels=labels), data, tmp_path, g_layer_num=3,
        method=method if joint else None,
    )
    assert path.is_file()
    meta = yaml.safe_load((tmp_path / "layer_figures.yaml").read_text())
    assert [info["cluster_labels"] for info in meta["layers"].values()] == [
        [1], [22], [43, 63]
    ]
    assert [info["n_spots"] for info in meta["layers"].values()] == [1, 1, 2]
    assert len(list(tmp_path.glob("*-layer*.png"))) == 6
