"""Shared post-stitch run pipeline: python -m prism.pipeline --config RUN.yaml."""
from pathlib import Path
import argparse
import hashlib
from importlib import import_module
import json
import os
import time
import traceback

import yaml

from .channels import PRISM_CHANNELS
from .review import contract
from .run_context import load_context

STAGES = ('readout', 'preprocess', 'gmm', 'annotate', 'validate')


def stages_for(ctx):
    if ctx.review:
        return contract.stages(ctx)
    return tuple(stage for stage in STAGES
                 if stage != 'preprocess' or ctx.profile.implementation in {'prism31', 'prism46'})


COMMON_OUTPUTS = {
    'readout': ('position.csv', 'intensity.csv', 'readout_params.yaml',
                'readout_qc.png', 'readout_qc.json'),
    'preprocess': ('params.yaml', 'intensity_preprocessed.csv', 'intensity_G.csv'),
    'annotate': ('mapping_gmm.csv', 'gene_counts.csv', 'calling_summary.yaml',
                 'gene_calling_qc.png', 'gene_calling_qc.json'),
    'validate': ('validation.json',),
}


def diagnostic_figures(ctx, stage):
    """Bind each diagnostic to its producer, including profiles with no preprocess."""
    codebook = ctx.profile.implementation in {"prism30", "prism64"}
    stems = []
    if stage == ("gmm" if codebook else "preprocess"):
        stems.extend(("hist_raw", "hist_intensity", "hist_chn", "hist_chn_layer",
                      "ColorSpace_3view"))
        if ctx.profile.implementation == "prism46":
            stems.append("hist_pure_g")
    if stage == "gmm":
        stems.extend(("ColorSpace_GMM", "ColorSpace_GMM_confident"))
    if stage == "annotate":
        stems.extend(("gene_distribution", "spatial_genes"))
    return tuple(f"figures/{name}.png" for name in stems)


def outputs_for(ctx, stage):
    if ctx.review and stage in {"prepare", "suggest"}:
        return contract.outputs(ctx, stage)
    if stage == 'gmm':
        return ('intensity_labeled.csv', 'figures/layer_figures.yaml',
                *diagnostic_figures(ctx, stage),
                *(f'figures/{row}-layer{k}.png' for row in (1, 2)
                  for k in range(1, ctx.profile.layers + 1)))
    if stage == 'readout' and ctx.config['schema'] == 'prism_run_v2':
        return (*COMMON_OUTPUTS[stage], 'channel_manifest.json')
    return COMMON_OUTPUTS[stage] + diagnostic_figures(ctx, stage)


INTERMEDIATE = ('params.yaml', 'intensity_preprocessed.csv', 'intensity_labeled.csv', 'intensity_G.csv')


def product(ctx, name):
    if name in INTERMEDIATE or name == "pure_layer.csv":
        return ctx.work_dir / name
    if name == 'gene_counts.csv':
        return ctx.log_dir / name
    return ctx.read_dir / name


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin(path):
    st = path.stat()
    return {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def recipe(ctx):
    config_hash = digest(ctx.config_path)
    panel_hash = digest(ctx.panel_path)
    acquisition_hash = digest(ctx.acquisition_path) if ctx.acquisition_path else None
    if (config_hash, panel_hash, acquisition_hash) != (
            ctx.config_sha256, ctx.panel_sha256, ctx.acquisition_sha256):
        raise ValueError("Run recipe drift: config, panel or acquisition changed after loading")
    template = ctx.config.get("template")
    return {'run_id': ctx.run_id, 'profile': ctx.config['profile'],
            **({'template_sha256': digest(ctx.resolve(template))} if template else {}),
            'acquisition_sha256': acquisition_hash,
            'codebook_sha256': (digest(ctx.resolve(ctx.config['codebook']))
                                if 'codebook' in ctx.config else None),
            'config_sha256': config_hash, 'panel_sha256': panel_hash,
            'readout_config_sha256': (digest(ctx.readout_config_dir / 'readout.yaml')
                                      if ctx.readout_config_dir else None)}


def inputs_for(ctx, stage):
    """Pin file inputs in addition to the shared recipe and predecessor receipts."""
    if stage == "readout":
        return ()
    if stage == "validate":
        return tuple(name for prior in stages_for(ctx)[:-1] for name in outputs_for(ctx, prior))
    if ctx.review:
        return ("position.csv", *contract.outputs(ctx, "prepare")) if stage == "suggest" else ("intensity.csv", "position.csv")
    if stage == "preprocess":
        return ("position.csv", "intensity.csv")
    if ctx.profile.implementation in {"prism30", "prism64"}:
        return ("intensity.csv", "position.csv") if stage == "gmm" else ("position.csv", "intensity_labeled.csv")
    if stage == "gmm":
        return outputs_for(ctx, "preprocess")
    if stage == "annotate":
        return ("position.csv", "params.yaml", "intensity_labeled.csv", "intensity_G.csv")
    raise ValueError(stage)


def identity(ctx, stage):
    package = Path(__file__).parent
    code = {str(p.relative_to(package)): digest(p) for p in sorted(package.rglob('*.py'))
            if p.name not in {'gating.py', 'gating_server.py'}}
    required = inputs_for(ctx, stage)
    source = {name: pin(product(ctx, name)) for name in required}
    if ctx.review and stage in {"suggest", "validate"}:
        code["gating.py"] = digest(package / "gating.py")
    if stage == 'readout' and 'readout_import' in ctx.config:
        spec = ctx.config['readout_import']
        source.update({name: pin(ctx.resolve(spec[name]))
                       for name in ('intensity', 'positions') if name in spec})
    elif stage == 'readout':
        source['stitched'] = {p.name: pin(p) for p in sorted((ctx.run_dir / 'stitched').glob('*.tif'))}
        if not source['stitched'] and not (ctx.run_dir / 'stitched/mosaic.ome.zarr').is_dir():
            raise FileNotFoundError('No stitched image input')
        if not source['stitched']:
            raise ValueError('Finalize the mosaic to OME-TIFF before a resumable production readout')
    origin = 'external_canonical_tables'
    if 'readout_import' in ctx.config:
        origin = 'imported_raw_tables'
    elif stage == 'readout' or (ctx.log_dir / 'readout.json').exists():
        origin = 'stitched_readout'
    return {**recipe(ctx), 'code': code, 'inputs': source, 'readout_origin': origin}


def validate_readout(ctx):
    import numpy as np
    import pandas as pd
    p = pd.read_csv(ctx.read_dir / 'position.csv')
    i = pd.read_csv(ctx.read_dir / 'intensity.csv')
    if len(p) == 0 or not p['index'].is_unique or not i['index'].is_unique:
        raise ValueError('Empty or duplicate readout identities')
    if not np.array_equal(p['index'], i['index']):
        raise ValueError('Position/intensity IDs differ; no silent intersection is allowed')
    if not np.isfinite(p[['Y', 'X']].to_numpy()).all() or not np.isfinite(i.to_numpy()).all():
        raise ValueError('Nonfinite readout values')
    return p


def validate(ctx, audit=False):
    if ctx.review:
        from .review.workflow import validate_review
        return validate_review(ctx, audit)
    import numpy as np
    import pandas as pd
    from PIL import Image
    import yaml
    from prism.qc.reports import image_metadata
    from prism.qc import require_qc_artifacts
    from prism.gene_calling.layer_figures import HEIGHT_PX, WIDTH_PX
    require_qc_artifacts(ctx.read_dir, 'readout')
    require_qc_artifacts(ctx.read_dir, 'gene_calling')
    meta = yaml.safe_load((ctx.read_dir / 'figures/layer_figures.yaml').read_text())
    if (meta['width_px'], meta['height_px']) != (WIDTH_PX, HEIGHT_PX):
        raise ValueError('Manual-gate image metadata dimensions differ')
    scale = [(limits[1] - limits[0]) / size for limits, size in
             ((meta['XRANGE'], WIDTH_PX), (meta['YRANGE'], HEIGHT_PX))]
    if not np.isfinite(meta['px_size']) or meta['px_size'] <= 0 or not np.allclose(scale, meta['px_size']):
        raise ValueError('Manual-gate coordinate mapping differs')
    checked = []
    for stage in stages_for(ctx):
        for name in outputs_for(ctx, stage):
            if not name.startswith("figures/") or not name.endswith(".png"):
                continue
            with Image.open(ctx.read_dir / name) as image:
                if image.format != "PNG":
                    raise ValueError(f"Expected a PNG diagnostic: {name}")
                if "-layer" in name and image.size != (WIDTH_PX, HEIGHT_PX):
                    raise ValueError("Manual-gate image dimensions differ")
                image.verify()
            checked.append(name)
    if not audit:
        # Normal execution already builds these outputs from matched in-memory data.
        # Check only small handoff metadata; do not read millions of rows back again.
        summary = yaml.safe_load((ctx.read_dir / 'calling_summary.yaml').read_text())
        printed = sum(c != 'unprinted' for c in ctx.classes.values())
        if summary['n_printed'] != printed or summary['n_probes'] != ctx.profile.slots:
            raise ValueError('Output summary and configured panel differ')
        if sum(v['n_spots'] for v in summary['per_probe'].values()) != summary['n_calls_total']:
            raise ValueError('Output summary count conservation failed')
        save(ctx.read_dir / 'validation.json', {
            'status': 'ROUTINE_OUTPUT_CHECKS_PASSED', 'run_id': ctx.run_id,
            'validation_mode': 'routine', 'tables_reread': False, 'figures': checked,
            'detected_spots': summary['n_detected'], 'called_spots': summary['n_calls_total'],
            'printed_slots': printed, 'manual_gate_size': [800, 700],
            'unprinted_probes_all': [p for p,c in ctx.classes.items() if c == 'unprinted'],
            'profile': ctx.config['profile'], 'biological_specificity_validated': False})
        return
    positions = validate_readout(ctx)
    calls = pd.read_csv(product(ctx, 'mapping_gmm.csv'), keep_default_na=False).rename(columns={'Gene': 'gene', 'Probability': 'confidence'})
    counts = pd.read_csv(product(ctx, 'gene_counts.csv'), keep_default_na=False)
    if not calls['index'].is_unique or not calls['index'].isin(positions['index']).all():
        raise ValueError('Calls have duplicate or unknown identities')
    xy = calls[['Y', 'X']].to_numpy(dtype=float)
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite called coordinates')
    shape, _ = image_metadata(ctx.run_dir / 'stitched')
    if shape:
        h, w = shape
        if not calls.Y.between(0, h - 1).all() or not calls.X.between(0, w - 1).all():
            raise ValueError('Called coordinates outside mosaic')
    elif (xy < 0).any():
        raise ValueError('Called coordinates must be nonnegative')
    if len(counts) != ctx.profile.slots or not counts.probe.is_unique or int(counts.n_spots.sum()) != len(calls):
        raise ValueError('Count conservation failed')
    for probe in range(1, ctx.profile.slots + 1):
        row = counts.loc[counts.probe == probe].iloc[0]
        if row['gene'] != ctx.panel[probe] or row['class'] != ctx.classes[probe]:
            raise ValueError(f'Panel annotation differs at slot {probe}')
        subset = calls[calls.probe == probe]
        if not (subset.gene == ctx.panel[probe]).all() or len(subset) != row.n_spots:
            raise ValueError(f'Call/count annotation differs at slot {probe}')
    summary = yaml.safe_load((ctx.read_dir / 'calling_summary.yaml').read_text())
    printed = sum(c != 'unprinted' for c in ctx.classes.values())
    if summary['n_printed'] != printed:
        raise ValueError('Printed target count differs')
    save(ctx.read_dir / 'validation.json', {
        'status': 'TECHNICAL_PASS_VISUAL_REVIEW_PENDING', 'run_id': ctx.run_id,
        'detected_spots': len(positions), 'called_spots': len(calls),
        'printed_slots': printed, 'unprinted_probes_all': [p for p,c in ctx.classes.items() if c == 'unprinted'],
        'profile': ctx.config['profile'], 'figures': checked, 'manual_gate_size': [800, 700],
        'biological_specificity_validated': False})


def require_predecessors(ctx, stage, audit=False):
    """Reject combining stage outputs made under different recipes or inputs."""
    stages = stages_for(ctx)
    for prior in stages[:stages.index(stage)]:
        receipt = ctx.log_dir / f'{prior}.json'
        if not receipt.exists():
            receipt = ctx.read_dir / 'pipeline_records' / f'{prior}.json'
        # Explicit calling-only entry may import readout tables from another producer.
        # The preprocess receipt binds their actual identities from that point onward.
        if prior == 'readout' and not receipt.exists() and ctx.config['schema'] == 'prism_run_v1':
            continue
        if not receipt.exists():
            raise ValueError(f'{stage}: missing predecessor receipt for {prior}')
        previous = json.loads(receipt.read_text())
        if previous.get('status') != 'PASS':
            raise ValueError(f'{stage}: predecessor {prior} is not successful')
        current_recipe = recipe(ctx)
        if any(previous['identity'].get(k) != v for k, v in current_recipe.items()):
            raise ValueError(f'{stage}: predecessor {prior} recipe drift')
        for name in outputs_for(ctx, prior):
            if not (product(ctx, name)).is_file():
                raise FileNotFoundError(f'Missing predecessor output: {name}')
        outputs = {name: pin(product(ctx, name)) for name in outputs_for(ctx, prior)}
        if previous['identity'] != identity(ctx, prior) or previous['outputs'] != outputs:
            raise ValueError(f'{stage}: predecessor {prior} recipe/input/output drift')


def execute(ctx, stage, resume=False, audit=False):
    ctx.read_dir.mkdir(parents=True, exist_ok=True)
    records = ctx.log_dir
    records.mkdir(parents=True, exist_ok=True)
    receipt = records / f'{stage}.json'
    require_predecessors(ctx, stage, audit=audit)
    if stage == stages_for(ctx)[1]:
        from prism.qc.reports import ensure_readout_qc
        ensure_readout_qc(ctx.read_dir, ctx.run_id)
    before = identity(ctx, stage)
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        current = {name: pin(product(ctx, name)) for name in outputs_for(ctx, stage)}
        if not resume or previous['identity'] != before or previous['outputs'] != current:
            raise ValueError(f'{stage}: existing receipt requires exact unchanged resume')
        print(f'SKIP verified {stage}', flush=True)
        return
    if any((product(ctx, name)).exists() for name in outputs_for(ctx, stage)):
        raise ValueError(f'{stage}: partial/unowned outputs require explicit recovery; refusing overwrite')
    print(f'START {ctx.run_id} {stage}', flush=True)
    started = time.time()
    save(records / f'{stage}.attempt_{time.time_ns()}.json',
         {'stage': stage, 'started': started, 'identity_before': before})
    if stage == 'readout':
        if 'readout_import' in ctx.config:
            from .readout.import_tables import import_readout
            import_readout(ctx)
        else:
            from .readout import pipeline
            if ctx.readout_config_dir is None:
                raise ValueError('Declare readout_config_dir or readout_import')
            pipeline.load_config(ctx.readout_config_dir)
            if not set(PRISM_CHANNELS).issubset(pipeline.CHANNELS):
                raise ValueError('Declare chn01–chn04 as channel names in readout.yaml')
            if ctx.acquisition and not set(pipeline.CHANNELS).issubset(ctx.acquisition['channels']):
                raise ValueError('Every emitted channel must be declared in the acquisition profile')
            model = ctx.config.get('detector_model_dir')
            if model and pipeline.DETECTION_MODEL_PATH != str(ctx.resolve(model)):
                raise ValueError('Run/readout detector model paths differ')
            if pipeline.BASE_DIR.resolve() != ctx.run_dir.parent.resolve():
                raise ValueError('Readout and run base_dir differ')
            pipeline.main(ctx.run_id, ctx.run_dir / 'stitched', ctx.read_dir)
        if ctx.config['schema'] == 'prism_run_v2':
            save(ctx.read_dir / 'channel_manifest.json', ctx.channel_manifest)
        if audit:
            validate_readout(ctx)
    elif stage in ("prepare", "suggest"):
        from .review.workflow import prepare, suggest
        if stage == "prepare":
            if audit:
                validate_readout(ctx)
            prepare(ctx)
        else:
            suggest(ctx)
    elif stage in ('preprocess', 'gmm', 'annotate'):
        if stage == 'preprocess' and audit:
            validate_readout(ctx)
        if ctx.profile.implementation in {'prism30', 'prism64'}:
            module = import_module('.gene_calling.codebook_profile', __package__)
            getattr(module, stage)(ctx)
        else:
            implementation = 'prism46' if stage == 'gmm' else ctx.profile.implementation
            import_module(f'.gene_calling.{implementation}.{stage}', __package__).run(ctx)
        if stage == 'annotate' and ctx.config.get('publish_density', False):
            from .density_delivery import publish_density
            genes = [gene for slot, gene in ctx.panel.items()
                     if ctx.classes[slot] != 'unprinted']
            publish_density(ctx.read_dir, 'mapping_gmm.csv', genes, ctx.run_id)
    elif stage == 'validate':
        validate(ctx, audit=audit)
    else:
        raise ValueError(stage)
    if audit:
        after = identity(ctx, stage)
        if before != after:
            save(records / f'{stage}.identity_mismatch_{time.time_ns()}.json',
                 {'stage': stage, 'identity_before': before, 'identity_after': after,
                  'different_fields': [k for k in before if before[k] != after[k]]})
            raise RuntimeError('Source/config/input changed during stage; outputs retained without acceptance')
    if stage in ('readout', 'annotate'):
        from prism.qc import require_qc_artifacts
        require_qc_artifacts(ctx.read_dir, 'readout' if stage == 'readout' else 'gene_calling')
    outputs = {name: pin(product(ctx, name)) for name in outputs_for(ctx, stage)}
    save(receipt, {'stage': stage, 'identity': before, 'outputs': outputs,
                   'started': started, 'finished': time.time(), 'status': 'PASS',
                   'validation_mode': 'audit' if audit else 'routine'})
    print(f'DONE {ctx.run_id} {stage}', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True,
                    help='Run YAML (default: prism30_review_v1, assisted)')
    ap.add_argument('--run-id', help='Assert the explicit run identity (also visible to live-reader checks)')
    ap.add_argument('--stage', choices=(*STAGES, 'prepare', 'suggest', 'all', 'calling'), default='all')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--audit', action='store_true',
                    help='Opt in to full-table readback and before/after source comparison')
    args = ap.parse_args(argv)
    recipe = yaml.safe_load(args.config.read_text(encoding='utf-8-sig'))
    if isinstance(recipe, dict) and recipe.get('profile') == 'vis31_5bit_single_acquisition_v1':
        if "mode" in recipe or "template" in recipe:
            ap.error("PRISM review options do not apply to VIS")
        if args.resume or args.audit or args.stage not in ('all', 'calling', 'validate'):
            ap.error('VIS uses saved readout; select calling or validate for QC-only recovery')
        from .vis_pipeline import main as run_vis
        options = ['--config', str(args.config), '--run-id', args.run_id or recipe['run_id']]
        if args.stage == 'validate':
            options.append('--qc-only')
        return run_vis(options)
    ctx = load_context(args.config)
    if (ctx.review or ctx.profile.implementation in {"prism30", "prism64"}) and not ctx.config.get("codebook"):
        raise ValueError("Declare codebook for the selected codebook profile")
    if ctx.config.get("codebook") and not ctx.review and ctx.profile.implementation in {"prism31", "prism46"}:
        from .gene_calling.codebook_profile import check_production_order
        check_production_order(ctx)
    if args.run_id is not None and args.run_id != ctx.run_id:
        raise ValueError('CLI/config run_id differ')
    ctx.read_dir.mkdir(parents=True, exist_ok=True)
    ctx.log_dir.mkdir(parents=True, exist_ok=True)
    lock = ctx.run_dir / 'logs' / 'prism.lock'
    legacy_locks = (ctx.read_dir / 'pipeline.lock', ctx.run_dir / 'logs' / 'prism31' / 'pipeline.lock',
                    ctx.run_dir / 'logs' / 'prism46' / 'pipeline.lock')
    if any(path != lock and path.exists() for path in legacy_locks):
        raise ValueError('Legacy pipeline lock exists; verify its owner before recovery')
    with lock.open('x', encoding='utf8') as f:
        json.dump({'pid': os.getpid(), 'run_id': ctx.run_id, 'started': time.time()}, f)
    try:
        profile_stages = stages_for(ctx)
        if args.stage not in (*profile_stages, 'all', 'calling'):
            raise ValueError(f"{ctx.config['profile']} does not have a {args.stage} stage")
        stages = (profile_stages if args.stage == 'all' else
                  profile_stages[1:] if args.stage == 'calling' else (args.stage,))
        for stage in stages:
            execute(ctx, stage, args.resume, audit=args.audit)
    except BaseException:
        save(ctx.log_dir / f'pipeline_failure_{time.time_ns()}.json',
             {'stage': args.stage, 'error': traceback.format_exc()})
        raise
    finally:
        owner = json.loads(lock.read_text())
        if owner['pid'] != os.getpid():
            raise RuntimeError('Pipeline lock ownership changed')
        lock.unlink()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
