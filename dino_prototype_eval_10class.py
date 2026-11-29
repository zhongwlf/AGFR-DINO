"""D0-B: local frozen DINO TRAIN prototypes, FULL VAL segmentation and sampled kNN.

Run this file with Python (one process), not torchrun. No downloads or training.
Existing train/infer scripts, D0-A caches, dataset images and masks are untouched.
"""
import argparse
import json
import os
from pathlib import Path

import torch

from terrainseg.dino_d0 import ROOT, SPECS
from terrainseg.dino_d0b_10class import (DEFAULT_MODELS, discover, output_lock,
    prepare_protocol, run_model, summarize)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=list(SPECS),default=list(DEFAULT_MODELS))
    p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--weight-root',type=Path,default=ROOT/'Pweight')
    p.add_argument('--source-root',type=Path,default=ROOT/'upstream_sources')
    p.add_argument('--output',type=Path)
    p.add_argument('--seed',type=int,default=1024)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--precision',choices=('fp32','fp16','bf16'),default='fp32')
    p.add_argument('--support-per-class',type=int,default=2000)
    p.add_argument('--query-per-class',type=int,default=400)
    p.add_argument('--support-mode',choices=('all','core'),default='all',help='core is a SEPARATE boundary-filtered support experiment; VAL always evaluated in full')
    p.add_argument('--grid-stride',type=int,default=4)
    p.add_argument('--per-tile-class',type=int,default=8)
    p.add_argument('--max-points-per-source-class',type=int,default=32)
    p.add_argument('--boundary-radius',type=int,default=3)
    p.add_argument('--boundary-tolerance',type=int,default=3)
    p.add_argument('--neighbors',type=int,default=10)
    p.add_argument('--query-chunk',type=int,default=256)
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--save-every',type=int,default=50)
    p.add_argument('--no-knn',action='store_true',help='Only FULL-validation prototypes; no sampled kNN comparison')
    p.add_argument('--no-boundary-f1',action='store_true',help='Separate protocol; still compute common-region core/boundary IoU')
    p.add_argument('--no-plots',action='store_true')
    p.add_argument('--skip-missing',action='store_true',help='Explicitly permit missing local candidates')
    p.add_argument('--check-only',action='store_true',help='Read-only filenames/source-split/local-weight readiness; no forward/mask scan/output writes')
    p.add_argument('--prepare-only',action='store_true',help='CPU-only support/query plan, input SHA256 and protocol; no DINO weight loading')
    p.add_argument('--analysis-only',action='store_true',help='Summarize already completed prototype/knn reports on CPU; no image extraction or raw input revalidation')
    return p


def main(argv=None):
    p=parser()
    args=p.parse_args(argv)
    counts=(args.batch_size,args.support_per_class,args.query_per_class,args.grid_stride,args.per_tile_class,
            args.max_points_per_source_class,args.neighbors,args.query_chunk,args.cpu_threads,args.save_every)
    if min(counts)<1 or min(args.boundary_radius,args.boundary_tolerance)<0 or args.seed<0:
        p.error('Counts must be positive; seed/radii nonnegative')
    if sum((args.check_only,args.prepare_only,args.analysis_only))>1:
        p.error('Choose only one of --check-only / --prepare-only / --analysis-only')
    if len(set(args.models))!=len(args.models):
        p.error('Duplicate candidates are not allowed')
    if int(os.environ.get('WORLD_SIZE','1'))>1:
        p.error('D0-B uses ONE process per output. Use python, not torchrun; parallel candidates require separate --output directories.')
    if args.output is None:
        suffix='_core' if args.support_mode=='core' else ''
        args.output=ROOT/'dino_d0b_results_10class'/f'val_seed{args.seed}{suffix}'
    args.output=args.output.resolve()
    # Prevent accidental reuse of existing training, data or D0-A output roots.
    protected=[args.data_root.resolve(),args.weight_root.resolve(),args.source_root.resolve()]
    protected.extend(ROOT/name for name in ('runs','runs_10class','runs_dicepresent','dino_d0_results','inference_results','inference_results_10class','inference_results_dicepresent'))
    if args.output==ROOT.resolve() or any(args.output==r.resolve() or args.output.is_relative_to(r.resolve()) for r in protected):
        p.error('--output must be a separate D0-B directory outside original datasets/weights/experiments')
    if args.output.is_dir():
        saved_protocol=args.output/'protocol.json'
        if saved_protocol.is_file():
            saved=json.loads(saved_protocol.read_text(encoding='utf-8'))
            if not str(saved.get('settings',{}).get('version','')).startswith('d0b_10class_prototype_'):
                p.error('--output already contains a different experiment; choose a NEW D0-B directory')
        else:
            preparation_files={'.d0b_run.lock','support_pixels.csv','val_query_pixels.csv','sampling_summary.json','input_snapshot.json'}
            if any(path.name not in preparation_files for path in args.output.iterdir()):
                p.error('--output is nonempty and is not a recognized D0-B preparation directory')
    torch.set_num_threads(args.cpu_threads)
    if args.analysis_only:
        if not args.output.is_dir():
            p.error('D0-B output does not exist yet')
        with output_lock(args.output):
            summarize(args)
        return
    samples=discover(args.data_root)
    availability={name:(args.weight_root/SPECS[name]['filename']).is_file() and
                       (args.source_root/SPECS[name]['family']/'D0_SOURCE.json').is_file() for name in args.models}
    missing=[name for name,ready in availability.items() if not ready]
    if args.check_only:
        print('Dataset: train and val ONLY; mask10; original-source split checks PASSED')
        for split,group in samples.items():
            print(f'{split}: {len(group)} paired images/masks')
        for name,ready in availability.items():
            print(f"{name}: {'READY (existence only)' if ready else 'MISSING local weight/source'}")
        print(f'Output: {args.output}')
        print('Check-only does not load weights, inspect mask contents or run a model.')
        if missing and not args.skip_missing:
            p.error('Missing local candidates; prepare weights/source first or explicitly --skip-missing')
        return
    if not args.prepare_only:
        if missing and not args.skip_missing:
            p.error('Missing local weights/source: '+', '.join(missing))
        if len(missing)==len(args.models):
            p.error('No local candidate is ready')
        if not args.device.startswith(('cuda','cpu')):
            p.error('Use a CPU or CUDA device')
        if args.device.startswith('cuda') and not torch.cuda.is_available():
            p.error('CUDA unavailable; use --device cpu if intended')
        if args.device.startswith('cpu') and args.precision!='fp32':
            p.error('CPU forward requires --precision fp32')
        torch.manual_seed(args.seed)
        torch.backends.cudnn.benchmark=False
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
    with output_lock(args.output):
        support,queries,protocol=prepare_protocol(args,samples)
        if args.prepare_only:
            print(f'[prepared ONLY] {args.output}; no weights loaded, no feature extraction')
            return
        for name in args.models:
            if not availability[name]:
                print('[skip missing] '+name,flush=True)
                continue
            run_model(name,args,samples,support,queries,protocol)
        summarize(args)


if __name__=='__main__':
    main()
