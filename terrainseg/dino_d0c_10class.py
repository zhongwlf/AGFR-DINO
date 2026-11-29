"""D0-C only: frozen last-layer DINO features and an FP32 linear pixel head.

No augmentation, cache, decoder, feature L2 normalization or test-set access.
Only the head participates in DDP. Existing training files are not modified.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from datetime import timedelta
import csv
import gc
import inspect
import importlib
import json
import math
import os
import sys
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm.auto import tqdm

from .dino_d0 import (ROOT, CLASSES, SPECS, MEAN, STD, build_model,
                      dense_features, prepare_image, fingerprint, sha256, write_json)
from .dino_d0b_10class import discover, read_mask, region_masks, matrix_metrics
from .distributed import DistributedContext, DistributedEvalSampler, unwrap_model
from .engine import WarmupCosineScheduler
from .losses import CombinedSegmentationLoss
from .metrics import SegmentationMetrics
from .utils import atomic_torch_save, seed_worker

VERSION = 'd0c_frozen_linear_10class_v1'
DEFAULT_MODELS = ('dinov2_vitb14_reg', 'dinov3_vitl16', 'dinov3_vitl16_sat493m')


def load_optimizer_runtime():
    # Torch 2.1 eagerly discovers optional Transformers through ONNX when
    # constructing AdamW. D0-C never uses Transformers; mirror the existing
    # offline DINO helper's temporary isolation, without changing installations.
    absent = object()
    previous = sys.modules.get('transformers', absent)
    sys.modules['transformers'] = None
    try:
        importlib.import_module('torch._dynamo')
    finally:
        if previous is absent: sys.modules.pop('transformers', None)
        else: sys.modules['transformers'] = previous


def batch_plan(global_batch, micro_batch, world_size):
    if min(global_batch, micro_batch, world_size) < 1 or global_batch % (micro_batch * world_size):
        raise ValueError('global batch must be divisible by micro batch * world size')
    return global_batch // (micro_batch * world_size)


class GlobalBatchSampler(Sampler):
    """Shuffle once per epoch; shard exact global batches, with no padded duplicates.

    Omit the final incomplete GLOBAL batch. Epoch-dependent shuffling rotates
    the omitted samples. Every rank has exactly the same number of updates.
    """
    def __init__(self, size, global_batch, micro_batch, rank=0, world_size=1, seed=1024):
        self.accumulation = batch_plan(global_batch, micro_batch, world_size)
        if size < global_batch or not 0 <= rank < world_size:
            raise ValueError('Need at least one full global batch and a valid rank')
        self.size, self.global_batch, self.micro_batch = size, global_batch, micro_batch
        self.rank, self.world_size, self.seed, self.epoch = rank, world_size, seed, 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return (self.size // self.global_batch) * self.accumulation

    def __iter__(self):
        order = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed + self.epoch))
        used = (self.size // self.global_batch) * self.global_batch
        order = order[:used].reshape(-1, self.world_size, self.accumulation, self.micro_batch)
        for step in order:
            for micro in step[self.rank]:
                yield micro.tolist()


class ProbeDataset(Dataset):
    def __init__(self, samples, spec, image_size=512):
        self.samples, self.spec, self.image_size = samples, spec, image_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image, hw = prepare_image(sample.image_path, self.spec)
        mask = read_mask(sample.mask_path)
        if hw != mask.shape or hw != (self.image_size, self.image_size):
            raise ValueError(f'D0-C requires {self.image_size} square image/mask pairs: {sample.key}, {hw}, {mask.shape}')
        return image, torch.from_numpy(mask.astype(np.int64)), sample.key


class FrozenDinoLinearProbe(nn.Module):
    def __init__(self, backbone, channels):
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.head = nn.Conv2d(channels, 10, kernel_size=1, bias=True)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # Never enable backbone dropout / stochastic depth.
        return self

    def forward(self, images, original_hw, precision='bf16', evaluation=False):
        self.backbone.eval()
        amp = torch.autocast('cuda', dtype=torch.bfloat16) if images.is_cuda and precision == 'bf16' else nullcontext()
        # no_grad, not inference_mode: the head must save these tensors for backward.
        with torch.no_grad(), amp:
            features = dense_features(self.backbone, images)
        head = unwrap_model(self.head) if evaluation else self.head
        # Head and interpolation remain FP32 even when the backbone uses BF16.
        with torch.autocast(images.device.type, enabled=False):
            logits = head(features.float())
            logits = F.interpolate(logits, size=images.shape[-2:], mode='bilinear', align_corners=False)
            return logits[..., :original_hw[0], :original_hw[1]]


class EarlyStop:
    def __init__(self, min_epochs=10, patience=10, min_delta=0.001):
        self.min_epochs, self.patience, self.min_delta = min_epochs, patience, min_delta
        self.reference = None
        self.bad_epochs = 0

    def update(self, epoch, score):
        if not math.isfinite(score):
            raise ValueError('Validation foreground mIoU must be finite')
        if self.reference is None or score > self.reference + self.min_delta:
            self.reference, self.bad_epochs = score, 0
        else:
            self.bad_epochs += 1
        return epoch >= self.min_epochs and self.bad_epochs >= self.patience


def initialize(device='cuda'):
    rank = int(os.environ.get('RANK', 0))
    size = int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    target = torch.device(f'cuda:{local}' if device == 'cuda' else 'cpu')
    if target.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; use a CUDA PyTorch installation')
        torch.cuda.set_device(target)
    if size > 1:
        kwargs = dict(backend='nccl' if target.type == 'cuda' else 'gloo', init_method='env://',
                      timeout=timedelta(hours=2))
        if target.type == 'cuda' and 'device_id' in inspect.signature(dist.init_process_group).parameters:
            kwargs['device_id'] = target
        dist.init_process_group(**kwargs)
    return DistributedContext(rank, size, local, target)


def barrier(ctx):
    if ctx.enabled:
        dist.barrier(device_ids=[ctx.local_rank] if ctx.device.type == 'cuda' else None)


def all_sum(tensor, ctx):
    if ctx.enabled:
        dist.all_reduce(tensor)
    return tensor


@contextmanager
def experiment_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.d0c_run.lock').open('a+b') as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'0'); handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f'Another D0-C run owns {root}; choose a separate output root') from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def prepare_data_manifest(samples, data_root, output):
    """Content-based identity, portable between Windows and Ubuntu paths."""
    entries = []
    for split, group in samples.items():
        for i, sample in enumerate(group):
            record = dict(split=split, key=sample.key)
            for kind, path in [('image', sample.image_path), ('mask', sample.mask_path)]:
                record[kind] = dict(path=path.relative_to(data_root).as_posix(), sha256=sha256(path))
            entries.append(record)
            if (i + 1) % 500 == 0:
                print(f'[D0-C input hashes] {split} {i+1}/{len(group)}', flush=True)
    identity = dict(class_names=list(CLASSES), mask_folder='mask10', ignore_index=255, inputs=entries)
    digest = fingerprint(identity)
    path = output / 'data_manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))['sha256'] != digest:
        raise ValueError('Train/val inputs changed; use a NEW D0-C output root')
    write_json(path, dict(sha256=digest, **identity))
    return digest


def make_protocol(name, args, data_sha, ctx):
    spec = SPECS[name]; source = args.source_root / spec['family']
    provenance = json.loads((source / 'D0_SOURCE.json').read_text(encoding='utf-8'))
    code = {p.relative_to(source).as_posix(): sha256(p) for p in sorted((source / spec['family']).rglob('*.py'))}
    weight = args.weight_root / spec['filename']; weight_sha = sha256(weight)
    manifest = args.weight_root / 'dino_manifest.json'
    if manifest.exists():
        # Existing manifests can have multiple schemas; strict load still checks all tensors.
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        def known_hash(value):
            if isinstance(value, dict):
                if value.get('filename') == spec['filename'] or value.get('model') == name:
                    if value.get('sha256'):
                        return value['sha256']
                for k, v in value.items():
                    if k == name and isinstance(v, dict) and v.get('sha256'):
                        return v['sha256']
                    found = known_hash(v)
                    if found: return found
            elif isinstance(value, list):
                for v in value:
                    found = known_hash(v)
                    if found: return found
            return None
        expected = known_hash(saved)
        if expected and expected != weight_sha:
            raise ValueError(f'Local weight hash differs from download manifest: {name}')
    return dict(version=VERSION, model=name, data_sha256=data_sha,
                backbone=dict(filename=weight.name, sha256=weight_sha, spec=spec,
                              source=provenance, code_sha256=fingerprint(code)),
                seed=args.seed, image_size=512, mask_folder='mask10', class_names=list(CLASSES), ignore_index=255,
                feature='last official-normalized spatial layer; no extra L2/PCA; frozen/eval/no_grad',
                head='FP32 Conv2d(C,10,1,bias=True); normal init std=.01; zero bias',
                preprocessing='RGB; replicate bottom/right pad to patch; official mean/std; no resizing/augmentation',
                loss=dict(ce_weight=1., dice_weight=1., dice_present_classes_only=False,
                          dice_include_background=True, dice_smooth=1., reduction='CE valid-pixel mean + per-image all-class Dice mean'),
                precision=args.precision, global_batch=args.global_batch_size,
                train_tail='shuffle every epoch, omit incomplete global batch; no sample padding',
                world_size=ctx.world_size, micro_batch=args.batch_size_per_device,
                accumulation=batch_plan(args.global_batch_size, args.batch_size_per_device, ctx.world_size),
                optimizer=dict(name='AdamW', lr=args.lr, weight_decay=args.weight_decay, betas=[.9,.999], clip_norm=1.),
                schedule=dict(epochs=args.epochs, warmup_epochs=args.warmup_epochs, minimum_lr=1e-6),
                early_stopping=dict(metric='val_mIoU_foreground', min_epochs=args.min_epochs,
                                    patience=args.patience, min_delta=args.min_delta),
                tf32=False,
                implementation_sha256={p.name:sha256(p) for p in [Path(__file__), ROOT/'train_dino_d0c_10class.py',
                                            ROOT/'terrainseg/dino_d0.py',ROOT/'terrainseg/losses.py',
                                            ROOT/'terrainseg/engine.py',ROOT/'terrainseg/metrics.py',
                                            ROOT/'terrainseg/dino_d0b_10class.py']})


def loss_counts(target):
    valid = (target >= 0) & (target < 10)
    return int(valid.sum()), int(valid.flatten(1).any(1).sum())


def scaled_global_loss(parts, pixels, images, global_counts, world_size):
    """DDP averages gradients: compensate so every global valid pixel/image is equal.

    This also handles variable ignore=255 counts and gradient accumulation.
    Original Dice averages the same ten classes for each nonempty image.
    """
    return world_size * (parts['ce'] * pixels / global_counts[0].clamp_min(1)
                         + parts['dice'] * images / global_counts[1].clamp_min(1))


def finish_epoch(totals, meter, ctx):
    all_sum(totals, ctx)
    meter.synchronize_between_processes()
    result = meter.compute()
    ce = float(totals[0] / totals[2].clamp_min(1))
    dice = float(totals[1] / totals[3].clamp_min(1))
    result.update(loss=ce+dice, ce=ce, dice=dice)
    foreground = [r['IoU'] for r in result['per_class'][1:] if r['IoU'] is not None]
    result['mIoU_foreground'] = float(np.mean(foreground)) if foreground else None
    result['offroad_IoU'] = result['per_class'][6]['IoU']
    return result


def train_one_epoch_d0c(probe, loader, optimizer, scheduler, criterion, ctx,
                        *, precision, accumulation, epoch):
    """Dedicated frozen-probe train function. Only the linear head receives gradients."""
    probe.train()
    meter = SegmentationMetrics(10, class_names=CLASSES)
    totals = torch.zeros(4, dtype=torch.float64, device=ctx.device)
    iterator = iter(loader)
    if len(loader) % accumulation:
        raise ValueError('Training loader must contain complete accumulation groups')
    progress = tqdm(range(len(loader)//accumulation), desc=f'D0-C train {epoch:03}', disable=not ctx.is_main)
    for _ in progress:
        batches = [next(iterator) for _ in range(accumulation)]
        counts = [loss_counts(batch[1]) for batch in batches]
        global_counts = all_sum(torch.tensor(np.array(counts).sum(0), dtype=torch.float64, device=ctx.device), ctx)
        optimizer.zero_grad(set_to_none=True)
        for index, ((images, target, _keys), (pixels, image_count)) in enumerate(zip(batches, counts)):
            images, target = images.to(ctx.device, non_blocking=True), target.to(ctx.device, non_blocking=True)
            sync = probe.head.no_sync() if isinstance(probe.head, DDP) and index < accumulation-1 else nullcontext()
            with sync:
                logits = probe(images, target.shape[-2:], precision)
                parts = criterion.compute_components(logits, target)
                loss = scaled_global_loss(parts, pixels, image_count, global_counts, ctx.world_size)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite D0-C training loss')
                loss.backward()
            meter.update(logits.detach(), target)
            totals[0] += parts['ce'].detach().double() * pixels
            totals[1] += parts['dice'].detach().double() * image_count
            totals[2] += pixels; totals[3] += image_count
        norm = nn.utils.clip_grad_norm_(probe.head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step(); scheduler.step()
        if ctx.is_main:
            progress.set_postfix(loss=f"{float(parts['loss']):.4f}", lr=f'{scheduler.get_last_lr()[0]:.2g}')
    return finish_epoch(totals, meter, ctx)


@torch.no_grad()
def evaluate_d0c(probe, loader, criterion, ctx, *, precision, detailed=False):
    """Unwrap the DDP head: validation shards may have different lengths."""
    probe.eval()
    meter = SegmentationMetrics(10, class_names=CLASSES, compute_boundary=detailed, boundary_tolerance=3)
    totals = torch.zeros(4, dtype=torch.float64, device=ctx.device)
    source_matrices = defaultdict(lambda:np.zeros((3,10,10),dtype=np.int64))
    source_boundaries = defaultdict(lambda:np.zeros((4,10),dtype=np.int64))
    fields = ('boundary_pred_matched','boundary_target_matched','boundary_pred_total','boundary_target_total')
    for images, target, keys in tqdm(loader, desc='D0-C val', disable=not ctx.is_main):
        pixels, image_count = loss_counts(target)
        images, target = images.to(ctx.device, non_blocking=True), target.to(ctx.device, non_blocking=True)
        logits = probe(images, target.shape[-2:], precision, evaluation=True)
        parts = criterion.compute_components(logits, target)
        if not torch.isfinite(parts['loss']): raise FloatingPointError('Non-finite D0-C validation loss')
        meter.update(logits, target)
        totals[0] += parts['ce'].double()*pixels; totals[1] += parts['dice'].double()*image_count
        totals[2] += pixels; totals[3] += image_count
        if detailed:
            prediction = logits.argmax(1).cpu().numpy(); masks = target.cpu().numpy()
            for key, pred, mask in zip(keys, prediction, masks):
                source = Path(key).name.split('__',1)[0]
                for ri, region in enumerate(('all','core','boundary')):
                    selected = ((mask>=0)&(mask<10)) if ri==0 else region_masks(mask,3)[region]
                    source_matrices[source][ri] += np.bincount(10*mask[selected]+pred[selected],minlength=100).reshape(10,10)
                single = SegmentationMetrics(10,class_names=CLASSES,compute_boundary=True,boundary_tolerance=3)
                single.update(torch.from_numpy(pred).unsqueeze(0),torch.from_numpy(mask).unsqueeze(0))
                source_boundaries[source] += np.stack([getattr(single,k).numpy() for k in fields])
    result = finish_epoch(totals, meter, ctx)
    if not detailed: return result
    payload = [None] * ctx.world_size
    local = ({k:v for k,v in source_matrices.items()}, {k:v for k,v in source_boundaries.items()})
    if ctx.enabled:
        dist.all_gather_object(payload, local)
    else:
        payload[0] = local
    combined, boundaries = defaultdict(lambda:np.zeros((3,10,10),dtype=np.int64)), defaultdict(lambda:np.zeros((4,10),dtype=np.int64))
    for matrices, counts in payload:
        for key,value in matrices.items(): combined[key] += value
        for key,value in counts.items(): boundaries[key] += value
    return result, combined, boundaries


def make_loaders(samples, spec, args, ctx):
    train_set, val_set = [ProbeDataset(samples[s],spec) for s in ('train','val')]
    sampler = GlobalBatchSampler(len(train_set),args.global_batch_size,args.batch_size_per_device,
                                 ctx.rank,ctx.world_size,args.seed)
    common = dict(num_workers=args.workers,pin_memory=ctx.device.type=='cuda',worker_init_fn=seed_worker,
                  persistent_workers=args.workers>0)
    train_loader = DataLoader(train_set,batch_sampler=sampler,
                              generator=torch.Generator().manual_seed(args.seed+ctx.rank),**common)
    val_loader = DataLoader(val_set,batch_size=args.eval_batch_size,
                           sampler=DistributedEvalSampler(val_set,ctx.rank,ctx.world_size),
                           generator=torch.Generator().manual_seed(args.seed+ctx.rank),**common)
    return train_loader,val_loader,sampler


def epoch_row(epoch, lr, train, val, seconds):
    row = dict(epoch=epoch,lr=lr,epoch_seconds=seconds)
    for prefix, values in [('train',train),('val',val)]:
        for key in ('loss','ce','dice','mIoU','mIoU_foreground','offroad_IoU','OA'):
            row[prefix+'_'+key] = values[key]
        for pc in values['per_class']:
            for key in ('IoU','Acc','Precision','F1'):
                row[f"{prefix}_{pc['name']}_{key}"] = pc[key]
    return row


def save_detailed(folder, metrics, matrices, boundaries):
    folder.mkdir(parents=True,exist_ok=True)
    keys = sorted(matrices)
    cm = np.stack([matrices[k] for k in keys]); bc = np.stack([boundaries[k] for k in keys])
    assert np.array_equal(cm[:,0].sum(0),np.array(metrics['confusion_matrix']))
    regions = {name:matrix_metrics(cm[:,i].sum(0),bc.sum(0) if i==0 else None,3)
               for i,name in enumerate(('all','core','boundary'))}
    write_json(folder/'metrics.json',dict(scope='FULL validation, best foreground-mIoU checkpoint; no test access',
                                          loss={k:metrics[k] for k in ('loss','ce','dice')},regions=regions))
    for name,values in regions.items():
        write_csv(folder/(name+'_per_class.csv'),values['per_class'])
        write_csv(folder/(name+'_confusion_matrix.csv'),[dict(class_name=CLASSES[i],**{CLASSES[j]:v for j,v in enumerate(row)}) for i,row in enumerate(values['confusion_matrix'])])
    tmp = folder/'per_source.npz.tmp'
    with tmp.open('wb') as handle:
        np.savez_compressed(handle,source_ids=np.array(keys),regions=np.array(['all','core','boundary']),
                            confusion_matrices=cm,boundary_counts=bc)
    tmp.replace(folder/'per_source.npz')


def run_candidate(name, args, samples, data_sha, ctx):
    folder = args.output_root/name/f'seed_{args.seed}'
    protocol_box = [make_protocol(name,args,data_sha,ctx) if ctx.is_main else None]
    if ctx.enabled: dist.broadcast_object_list(protocol_box,src=0)
    protocol = protocol_box[0]; digest = fingerprint(protocol)
    path = folder/'config.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))['protocol_sha256'] != digest:
            raise ValueError(f'D0-C protocol changed: {folder}; choose a NEW --output-root')
    elif folder.exists() and any(folder.iterdir()):
        raise ValueError(f'Refusing unknown nonempty candidate output: {folder}')
    completed = folder/'completion.json'
    if completed.exists():
        record = json.loads(completed.read_text(encoding='utf-8'))
        if record['protocol_sha256'] != digest: raise ValueError('Completion protocol mismatch')
        for file,expected in record['artifacts'].items():
            if sha256(folder/file) != expected: raise ValueError(f'Completed result changed: {folder/file}')
        if ctx.is_main: print('[reuse completed D0-C] '+name,flush=True)
        barrier(ctx); return
    last, best = folder/'checkpoints/last.pt',folder/'checkpoints/best.pt'
    if args.resume=='none' and last.exists(): raise ValueError('Existing last.pt; use --resume auto or a new output')
    if not last.exists() and (folder/'history.csv').exists():
        raise ValueError('history.csv exists without last.pt; use a new output or restore last.pt')
    # All ranks finish checking the initially absent folder before rank 0 creates
    # config.json. Otherwise a slower rank can mistake that new file for an
    # unknown pre-existing experiment.
    barrier(ctx)
    if ctx.is_main:
        folder.mkdir(parents=True,exist_ok=True)
        write_json(path,dict(protocol_sha256=digest,protocol=protocol,
                             runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,
                                          device=str(ctx.device),gpu=torch.cuda.get_device_name(ctx.device) if ctx.device.type=='cuda' else 'CPU')))
    barrier(ctx)
    backbone = build_model(name,args.weight_root,args.source_root).to(ctx.device)
    torch.manual_seed(args.seed)  # Do not let random backbone construction consume the head seed.
    probe = FrozenDinoLinearProbe(backbone,SPECS[name]['channels']).to(ctx.device)
    if ctx.enabled:
        probe.head = DDP(probe.head,device_ids=[ctx.local_rank] if ctx.device.type=='cuda' else None,
                         broadcast_buffers=False,find_unused_parameters=False)
    optimizer = torch.optim.AdamW(probe.head.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    train_loader,val_loader,sampler = make_loaders(samples,SPECS[name],args,ctx)
    updates = len(sampler)//sampler.accumulation
    scheduler = WarmupCosineScheduler(optimizer,base_lr=args.lr,total_steps=args.epochs*updates,
                                      warmup_steps=args.warmup_epochs*updates,start_lr=1e-6,min_lr=1e-6)
    criterion = CombinedSegmentationLoss(10,ce_weight=1.,dice_weight=1.,ignore_index=255,
                                         dice_present_classes_only=False).to(ctx.device)
    stop = EarlyStop(args.min_epochs,args.patience,args.min_delta)
    start, best_score, best_epoch, history, stopped = 0, -1., 0, [], False
    if last.exists():
        saved = torch.load(last,map_location='cpu',weights_only=True)
        if saved['protocol_sha256'] != digest: raise ValueError('Checkpoint identity mismatch')
        unwrap_model(probe.head).load_state_dict(saved['head'],strict=True)
        optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
        stop.__dict__.update(saved['early_stopping'])
        start,best_score,best_epoch,history,stopped = [saved[k] for k in ('epoch','best_score','best_epoch','history','stopped')]
        if ctx.is_main:
            write_csv(folder/'history.csv',history)  # Repair only uncommitted history rows after a crash.
            print(f'[D0-C resume] {name} after epoch {start}',flush=True)
    if ctx.is_main:
        nhead=sum(p.numel() for p in probe.head.parameters())
        print(f'[D0-C] {name}: head={nhead}, backbone frozen; micro={args.batch_size_per_device}, world={ctx.world_size}, accumulation={sampler.accumulation}, global={args.global_batch_size}; {updates} updates/epoch; omitted={len(samples["train"])-updates*args.global_batch_size} shuffled tail samples',flush=True)
    for epoch in range(start+1,args.epochs+1):
        if stopped: break
        sampler.set_epoch(epoch)
        stamp=time.perf_counter(); lr=scheduler.get_last_lr()[0]
        train = train_one_epoch_d0c(probe,train_loader,optimizer,scheduler,criterion,ctx,
                                   precision=args.precision,accumulation=sampler.accumulation,epoch=epoch)
        val = evaluate_d0c(probe,val_loader,criterion,ctx,precision=args.precision)
        score=val['mIoU_foreground']
        if score is None: raise ValueError('No foreground validation metric')
        improved = score>best_score
        if improved: best_score,best_epoch=score,epoch
        stopped=stop.update(epoch,score)
        history.append(epoch_row(epoch,lr,train,val,time.perf_counter()-stamp))
        if ctx.is_main:
            state=dict(version=VERSION,protocol_sha256=digest,model=name,backbone=protocol['backbone'],
                       head={k:v.detach().cpu() for k,v in unwrap_model(probe.head).state_dict().items()},
                       optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),early_stopping=dict(stop.__dict__),
                       epoch=epoch,best_score=best_score,best_epoch=best_epoch,history=history,stopped=stopped)
            if improved: atomic_torch_save(state,best)
            atomic_torch_save(state,last)
            write_csv(folder/'history.csv',history)
            print(f"{name} epoch={epoch} train_loss={train['loss']:.4f} val_loss={val['loss']:.4f} val_fg_mIoU={score:.4%} best_epoch={best_epoch} patience={stop.bad_epochs}/{stop.patience}",flush=True)
            print('val per-class IoU: '+' '.join(f"{r['name']}={r['IoU']:.2%}" if r['IoU'] is not None else f"{r['name']}=NA" for r in val['per_class']),flush=True)
            print('val per-class accuracy (recall): '+' '.join(f"{r['name']}={r['Acc']:.2%}" if r['Acc'] is not None else f"{r['name']}=NA" for r in val['per_class']),flush=True)
        barrier(ctx)
    if not best.is_file(): raise RuntimeError('No best checkpoint was produced')
    saved=torch.load(best,map_location='cpu',weights_only=True)
    if saved['protocol_sha256']!=digest: raise ValueError('Best checkpoint identity mismatch')
    unwrap_model(probe.head).load_state_dict(saved['head'],strict=True)
    metrics,matrices,boundaries=evaluate_d0c(probe,val_loader,criterion,ctx,precision=args.precision,detailed=True)
    if abs(metrics['mIoU_foreground']-best_score)>1e-5:
        raise RuntimeError('Best-checkpoint reevaluation differs from selected validation mIoU')
    if ctx.is_main:
        save_detailed(folder/'val_best',metrics,matrices,boundaries)
        write_json(folder/'summary.json',dict(model=name,seed=args.seed,best_epoch=best_epoch,
                     completed_epochs=history[-1]['epoch'],early_stopped=stopped,
                     best_val_mIoU_foreground=best_score,best_val_mIoU=metrics['mIoU'],
                     best_val_offroad_IoU=metrics['offroad_IoU'],trainable_parameters=sum(p.numel() for p in probe.head.parameters()),
                     backbone_parameters=sum(p.numel() for p in probe.backbone.parameters()),global_batch=args.global_batch_size))
        artifacts=['config.json','history.csv','summary.json','checkpoints/best.pt','checkpoints/last.pt']
        artifacts += [x.relative_to(folder).as_posix() for x in sorted((folder/'val_best').glob('*')) if x.is_file()]
        write_json(completed,dict(protocol_sha256=digest,status='complete',artifacts={f:sha256(folder/f) for f in artifacts}))
    barrier(ctx)
    del probe,backbone,optimizer,train_loader,val_loader
    gc.collect()
    if ctx.device.type=='cuda': torch.cuda.empty_cache()


def train_d0c(args):
    """Train all requested frozen candidates sequentially; entry point for torchrun."""
    load_optimizer_runtime()
    ctx=initialize(args.device)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark=False
    if ctx.device.type=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        if args.precision=='bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 unavailable; change ALL candidates to fp32 in a new output root')
    try:
        samples=discover(args.data_root)
        batch_plan(args.global_batch_size,args.batch_size_per_device,ctx.world_size)
        guard=experiment_lock(args.output_root) if ctx.is_main else nullcontext()
        with guard:
            digest=[prepare_data_manifest(samples,args.data_root,args.output_root) if ctx.is_main else None]
            if ctx.enabled: dist.broadcast_object_list(digest,src=0)
            for name in args.models:
                run_candidate(name,args,samples,digest[0],ctx)
            if ctx.is_main:
                write_csv(args.output_root/'model_comparison.csv',[
                    json.loads((args.output_root/name/f'seed_{args.seed}'/'summary.json').read_text(encoding='utf-8')) for name in args.models])
    finally:
        if ctx.enabled and dist.is_initialized(): dist.destroy_process_group()
