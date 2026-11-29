"""Shared training kernels extracted from historical experiments; model-specific experiments removed."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .dataset_10class import SegmentationDataset
from .dino_d0 import ROOT, CLASSES, SPECS, MEAN, STD, dense_features, fingerprint, sha256, write_json, build_model
from .dino_d0b_10class import discover, matrix_metrics, region_masks, save_npz, write_csv
from .dino_d0c_10class import (GlobalBatchSampler, batch_plan, initialize, barrier, all_sum,
    load_optimizer_runtime, loss_counts, scaled_global_loss, finish_epoch, EarlyStop)
from .distributed import DistributedEvalSampler, DistributedContext, unwrap_model, seed_everything, cleanup_distributed
from .engine import WarmupCosineScheduler
from .losses import CombinedSegmentationLoss
from .metrics import SegmentationMetrics
from .reporting import save_evaluation_report
from .utils import atomic_torch_save, seed_worker

DINO = "dinov3_vitl16"
REGIONS = ("all", "core", "boundary")
BOUNDARIES = ("boundary_pred_matched", "boundary_target_matched", "boundary_pred_total", "boundary_target_total")
PALETTE = [[0,0,0], [0,100,0], [124,252,0], [70,70,70], [190,190,190],
           [220,20,60], [139,69,19], [0,120,255], [255,215,0], [230,250,255]]
# Shared augmentation settings from the recorded benchmark runs.
AUGMENTATION = dict(crop_size=512, scale_range=[.75,1.5], horizontal_flip_prob=.5,
    vertical_flip_prob=.5, rotate90=True, rotate90_probability=.5,
    color_jitter=[.2,.2,.2,.05], color_jitter_probability=.5)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_output(output, extra=()):
    protected = [ROOT / name for name in ("data", "Pweight", "models", "terrainseg", "upstream_sources",
        "runs_10class", "runs_dicepresent", "runs_dino_d0c_10class", "inference_results",
        "inference_results_10class", "inference_results_dicepresent", "e1_diagnostics_10class",
        "analysis", "dino_d0_results", "dino_d0b_results_10class")]
    protected += list(extra)
    if output == ROOT or any(output == p or output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError("Use a separate E1 output directory outside original code/data/results/weights")


def resources(weight_root, source_root, fusion=True, training=True):
    paths = []
    if fusion:
        paths += [("DINO local checkpoint", weight_root / SPECS[DINO]["filename"]),
            ("DINO official backbone code", source_root / "dinov3/dinov3/hub/backbones.py"),
            ("DINO source provenance", source_root / "dinov3/D0_SOURCE.json")]
    return paths




@contextmanager
def experiment_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".e1_fusion.lock").open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0"); handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another E1 process is using {output}") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def source_identity(source_root):
    folder = source_root / "dinov3"
    files = {p.relative_to(folder).as_posix(): sha256(p) for p in sorted((folder / "dinov3").rglob("*.py"))}
    return dict(provenance=read_json(folder / "D0_SOURCE.json"), code_sha256=fingerprint(files))






def data_manifest(samples, data_root, output):
    entries = []
    for split, group in samples.items():
        for i, sample in enumerate(group):
            item = dict(split=split, key=sample.key)
            for kind, path in [("image", sample.image_path), ("mask", sample.mask_path)]:
                with Image.open(path) as image:
                    if image.size != (512,512) or image.getexif().get(274,1) != 1:
                        raise ValueError(f"Require aligned, unrotated 512x512 files: {path}")
                    if kind == "mask" and image.mode not in ("L", "P", "I", "I;16"):
                        raise ValueError(f"Expected class-ID mask10: {path}")
                item[kind] = dict(path=path.relative_to(data_root).as_posix(), sha256=sha256(path))
            entries.append(item)
            if (i+1) % 1000 == 0:
                print(f"[E1 input identity] {split} {i+1}/{len(group)}", flush=True)
    payload = dict(class_names=list(CLASSES), mask_folder="mask10", ignore_index=255, inputs=entries)
    payload = dict(sha256=fingerprint(payload), **payload)
    path = output / "data_manifest.json"
    if path.exists():
        if fingerprint(read_json(path)) != fingerprint(payload):
            raise ValueError("Train/val files changed; choose a NEW --output-root")
    else:
        write_json(path, payload)
    return payload["sha256"]




@contextmanager
def optional_import_isolation():
    absent = object(); old = sys.modules.get("transformers", absent)
    sys.modules["transformers"] = None
    try:
        yield
    finally:
        if old is absent:
            sys.modules.pop("transformers", None)
        else:
            sys.modules["transformers"] = old








def criterion():
    return CombinedSegmentationLoss(10,ce_weight=1.,dice_weight=1.,ignore_index=255,dice_present_classes_only=False)


def make_dataset(data_root, split, *, meta=True):
    return SegmentationDataset(data_root,split,training=split=="train",return_meta=meta,
                               num_classes=10,ignore_index=255,**AUGMENTATION)


def make_loader(dataset, args, ctx, *, epoch=None):
    train = epoch is not None
    generator = torch.Generator().manual_seed(args.seed+ctx.rank+(10007*epoch if train else 0))
    kw = dict(dataset=dataset, num_workers=args.workers, pin_memory=ctx.device.type=="cuda",
              worker_init_fn=seed_worker,generator=generator,persistent_workers=False)
    if train:
        sampler = GlobalBatchSampler(len(dataset),args.global_batch_size,args.batch_size_per_device,ctx.rank,ctx.world_size,args.seed)
        sampler.set_epoch(epoch); kw["batch_sampler"] = sampler
    else:
        sampler = DistributedEvalSampler(dataset,ctx.rank,ctx.world_size)
        kw.update(batch_size=args.eval_batch_size,sampler=sampler)
    return DataLoader(**kw), sampler


def train_epoch(network, loader, optimizer, scheduler, scaler, ctx, accumulation, epoch):
    network.train(); loss_fn = criterion().to(ctx.device)
    meter = SegmentationMetrics(10,class_names=CLASSES); totals = torch.zeros(4,dtype=torch.float64,device=ctx.device)
    iterator = iter(loader)
    if len(loader) % accumulation:
        raise ValueError("Incomplete global accumulation group")
    progress = tqdm(range(len(loader)//accumulation),desc=f"E1 train {epoch:03}",disable=not ctx.is_main)
    for _ in progress:
        batches = [next(iterator) for _ in range(accumulation)]
        counts = [loss_counts(b["mask"]) for b in batches]
        global_counts = all_sum(torch.tensor(np.sum(counts,axis=0),dtype=torch.float64,device=ctx.device),ctx)
        optimizer.zero_grad(set_to_none=True)
        for i,(batch,(pixels,images_count)) in enumerate(zip(batches,counts)):
            images, target = batch["image"].to(ctx.device),batch["mask"].to(ctx.device)
            sync = network.student.no_sync() if isinstance(network.student,DDP) and i < accumulation-1 else nullcontext()
            with sync:
                amp = torch.autocast("cuda",dtype=torch.float16) if ctx.device.type=="cuda" else nullcontext()
                with amp:
                    logits = network(images)
                with torch.autocast(ctx.device.type,enabled=False):
                    parts = loss_fn.compute_components(logits.float(),target)
                    loss = scaled_global_loss(parts,pixels,images_count,global_counts,ctx.world_size)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite E1 training loss")
                scaler.scale(loss).backward()
            totals[0] += parts["ce"].detach().double()*pixels; totals[1] += parts["dice"].detach().double()*images_count
            totals[2] += pixels; totals[3] += images_count
            meter.update(logits.detach(),target)
        scaler.unscale_(optimizer)
        norm = nn.utils.clip_grad_norm_(network.student.parameters(),1.)
        old_scale = scaler.get_scale(); scaler.step(optimizer); scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if ctx.is_main:
            progress.set_postfix(loss=f"{float(parts['loss']):.4f}",lr=f"{scheduler.get_last_lr()[0]:.2g}")
    return finish_epoch(totals,meter,ctx)


@torch.no_grad()
def evaluate_network(network, loader, ctx, detailed=False, callback=None, description="E1 val"):
    network.eval(); loss_fn = criterion().to(ctx.device)
    totals = torch.zeros(4,dtype=torch.float64,device=ctx.device)
    meter = SegmentationMetrics(10,class_names=CLASSES,compute_boundary=detailed,boundary_tolerance=3)
    matrices = defaultdict(lambda:np.zeros((3,10,10),np.int64))
    boundaries = defaultdict(lambda:np.zeros((4,10),np.int64))
    for batch in tqdm(loader,desc=description,disable=not ctx.is_main):
        images,target = batch["image"].to(ctx.device),batch["mask"].to(ctx.device)
        # No DDP forward/buffer broadcasts on uneven validation shards.
        student = network.student
        network.student = unwrap_model(student)
        try:
            with torch.autocast(ctx.device.type,enabled=False):
                logits = network(images).float()
                parts = loss_fn.compute_components(logits,target)
        finally:
            network.student = student
        if not torch.isfinite(parts["loss"]):
            raise FloatingPointError("Non-finite E1 evaluation loss")
        pixels,images_count = loss_counts(target)
        totals[0] += parts["ce"].double()*pixels; totals[1] += parts["dice"].double()*images_count
        totals[2] += pixels; totals[3] += images_count
        predictions = logits.argmax(1); meter.update(predictions,target)
        if callback is not None:
            callback(predictions,target,batch)
        if detailed:
            for key,pred,gt in zip(batch["key"],predictions.cpu().numpy(),target.cpu().numpy()):
                source = Path(key).name.split("__",1)[0]; regions = region_masks(gt,3)
                for ri,region in enumerate(REGIONS):
                    selected = ((gt>=0)&(gt<10)) if ri==0 else regions[region]
                    matrices[source][ri] += np.bincount(10*gt[selected].astype(np.int64)+pred[selected],minlength=100).reshape(10,10)
                one = SegmentationMetrics(10,class_names=CLASSES,compute_boundary=True,boundary_tolerance=3)
                one.update(torch.from_numpy(pred).unsqueeze(0),torch.from_numpy(gt).unsqueeze(0))
                boundaries[source] += np.stack([getattr(one,k).numpy() for k in BOUNDARIES])
    metrics = finish_epoch(totals,meter,ctx)
    metrics["loss_totals"] = totals.cpu().tolist()  # Already globally reduced by finish_epoch.
    if not detailed:
        return metrics
    payload = [None]*ctx.world_size; local = (dict(matrices),dict(boundaries))
    if ctx.enabled:
        dist.all_gather_object(payload,local)
    else:
        payload[0] = local
    combined = defaultdict(lambda:np.zeros((3,10,10),np.int64)); bc = defaultdict(lambda:np.zeros((4,10),np.int64))
    for m,b in payload:
        for key,value in m.items(): combined[key] += value
        for key,value in b.items(): bc[key] += value
    return metrics,dict(combined),dict(bc)


def synchronize_buffers(network,ctx):
    if ctx.enabled:
        for buf in unwrap_model(network.student).buffers():
            dist.broadcast(buf,src=0)


def save_source_report(output, metrics, matrices, boundaries, scope):
    output.mkdir(parents=True,exist_ok=True); ids = sorted(matrices)
    cm = np.stack([matrices[k] for k in ids]); bc = np.stack([boundaries[k] for k in ids])
    if not np.array_equal(cm[:,0].sum(0),metrics["confusion_matrix"]):
        raise ValueError("Source matrices do not reproduce full evaluation")
    regions = {r:matrix_metrics(cm[:,i].sum(0),bc.sum(0) if i==0 else None,3) for i,r in enumerate(REGIONS)}
    write_json(output/"regions.json",dict(scope=scope,regions=regions))
    save_npz(output/"per_source.npz",compressed=True,source_ids=np.array(ids),regions=np.array(REGIONS),confusion_matrices=cm,boundary_counts=bc)
    for r,m in regions.items(): write_csv(output/(r+"_per_class.csv"),m["per_class"])
    write_csv(output/"per_source.csv",[dict(source_id=s,**{k:matrix_metrics(cm[i,0])[k] for k in ("mIoU_foreground","offroad_IoU","offroad_precision","offroad_recall")},
        road_support=int(cm[i,0,6].sum()),road_TP=int(cm[i,0,6,6])) for i,s in enumerate(ids)])
    return regions


def epoch_row(epoch,lr,train,val,seconds):
    row = dict(epoch=epoch,learning_rate=lr,elapsed_seconds=seconds)
    for split,m in [("train",train),("val",val)]:
        row.update({split+"_"+k:m[k] for k in ("loss","ce","dice","mIoU","mIoU_foreground","mF1","mAcc","OA","offroad_IoU")})
        for c in m["per_class"]:
            row.update({f"{split}_IoU_{c['name']}":c["IoU"],f"{split}_Acc_{c['name']}":c["Acc"]})
    return row


def promote_committed_best(folder,state):
    """Recover an interruption between committing last.pt and promoting best.pt."""
    best = folder/"checkpoints/best.pt"; pending = folder/"checkpoints/best.pending.pt"
    expected = state["best_checkpoint_sha256"]
    if best.is_file() and sha256(best)==expected:
        return
    if pending.is_file() and sha256(pending)==expected:
        pending.replace(best); return
    raise ValueError("Committed best checkpoint missing/corrupt; restore it before resuming")


def commit_epoch(folder,state,improved):
    pending = folder/"checkpoints/best.pending.pt"
    if improved:
        keys = ("version","protocol_sha256","model_name","num_classes","class_names","epoch","best_score","best_epoch","student")
        atomic_torch_save({k:state[k] for k in keys},pending)
        state["best_checkpoint_sha256"] = sha256(pending)
    atomic_torch_save(state,folder/"checkpoints/last.pt")
    if improved:
        pending.replace(folder/"checkpoints/best.pt")
    write_csv(folder/"history.csv",state["history"])
    return state["best_checkpoint_sha256"]


def verify_completed(folder):
    complete = read_json(folder/"completion.json")
    if complete.get("status") != "complete":
        raise ValueError("Incomplete E1 completion record")
    for file,digest in complete["artifacts"].items():
        if sha256(folder/file)!=digest:
            raise ValueError("Completed artifact changed: "+str(folder/file))
    return complete






