"""Parallel ten-class training: shared img/, merged mask10/, runs_10class/.

Edit only the CONFIG block below, then run this file directly.  No command-line
configuration is required.
"""

from __future__ import annotations

import copy
import math
import platform
import socket
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler


# =============================================================================
# USER CONFIGURATION -- shared by train/test/infer_10class.py only
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG: dict[str, Any] = {
    # Choose exactly one of:
    # deeplabv3plus_r50 | segformer_mit_b2 | upernet_swin_b |
    # unetformer_r18 | sam2msnet | sffnet
    "model": "sam2msnet",
    "data_root": PROJECT_ROOT / "data",
    "output_root": PROJECT_ROOT / "runs_10class",
    "num_classes": 10,
    "mask_folder": "mask10",
    "class_schema": "terrain_10class_offroad_v1",
    "class_names": [
        "background",
        "forest",
        "grassland",
        "asphalt_road",
        "concrete_road",
        "building",
        "offroad_road",
        "water",
        "sand",
        "ice_snow",
    ],
    "palette": [
        [0, 0, 0],
        [0, 100, 0],
        [124, 252, 0],
        [70, 70, 70],
        [190, 190, 190],
        [220, 20, 60],
        [139, 69, 19],
        [0, 120, 255],
        [255, 215, 0],
        [230, 250, 255],
    ],
    "ignore_index": 255,
    "verify_source_disjoint": True,
    "crop_size": 512,
    # Shared train-only augmentation protocol.
    "scale_range": (0.75, 1.50),
    "horizontal_flip_probability": 0.5,
    "vertical_flip_probability": 0.5,
    "rotate90": True,
    "rotate90_probability": 0.5,
    "color_jitter": (0.2, 0.2, 0.2, 0.05),
    "color_jitter_probability": 0.5,
    # Optimization protocol.
    "epochs": 120,
    "seed": 42,
    "global_batch_size": 32,
    "batch_size_per_device": {
        "deeplabv3plus_r50": 4,
        "segformer_mit_b2": 4,
        "upernet_swin_b": 4,  # if 24 GB OOM: set 2 (accumulation becomes 2 on 8 GPUs)
        "unetformer_r18": 4,
        "sam2msnet": 4,
        "sffnet": 1,
    },
    "evaluation_batch_size_per_device": 1,
    "learning_rate": {
        "deeplabv3plus_r50": 1.0e-4,
        "segformer_mit_b2": 6.0e-5,
        "upernet_swin_b": 6.0e-5,
        "unetformer_r18": 1.0e-4,
        "sam2msnet": 1.0e-4,
        "sffnet": 6.0e-5,
    },
    "adamw_betas": (0.9, 0.999),
    "weight_decay": 0.01,
    "warmup_updates": 1500,
    "warmup_start_lr": 1.0e-6,
    "minimum_lr": 1.0e-6,
    "ce_weight": 1.0,
    "dice_weight": 1.0,
    "gradient_clip_norm": 1.0,
    # Runtime. Direct execution automatically uses one process per visible GPU.
    "auto_multi_gpu": True,
    "maximum_gpus": 8,  # e.g. 2; None means all visible GPUs
    "sync_batchnorm": True,
    "amp": True,
    "allow_tf32": True,
    "deterministic": False,
    "num_workers": 4,
    "pin_memory": True,
    "persistent_workers": True,
    "strict_global_batch": True,
    # Pretraining. All four ImageNet-1K backbones load local Pweight files.
    "pretrained": True,
    "sam2_checkpoint": PROJECT_ROOT / "Pweight" / "sam2_hiera_large.pt",
    "segformer_checkpoint": None,  # None uses Pweight/mit_b2_20220624-66e8bf70.pth
    # State/output behavior.
    "resume": "auto",  # "auto", None, or an explicit checkpoint path
    "allow_existing_run_without_resume": False,
    "validate_every_epochs": 1,
    "test_after_training": False,
    "compute_boundary_f1": True,
    "boundary_tolerance": 3,
    "error_examples": 20,
    "summary_seeds": [42],
    # Standalone test_10class.py efficiency protocol.
    "profile_efficiency": True,
    "profile_warmup": 50,
    "profile_runs": 300,
    # Standalone infer_10class.py. None selects the first image in data/test/img.
    "inference_input": None,
    "inference_output": None,
    "inference_tile_size": 512,
    "inference_stride": 384,
    "inference_batch_size": 1,
    "inference_overlay_alpha": 0.5,
    "inference_save_mask": False,  # optional class-ID PNGs in infer.py
    "inference_binary_masks": False,  # optional per-class 0/255 PNGs in infer.py
}
# =============================================================================


from models import build_model, canonical_model_name
from terrainseg import (
    CSVLogger,
    CombinedSegmentationLoss,
    atomic_torch_save,
    load_checkpoint,
    make_dataloader_generator,
    save_json,
    seed_worker,
)
from terrainseg.distributed import (
    DistributedContext,
    DistributedEvalSampler,
    cleanup_distributed,
    context_from_environment,
    init_distributed,
    seed_everything,
    unwrap_model,
)
from terrainseg.engine import WarmupCosineScheduler, evaluate, train_one_epoch
from terrainseg.reporting import save_evaluation_report
from terrainseg.dataset_10class import SegmentationDataset
from datacode.dataset_color_10class import CLASS_NAMES, PALETTE


def resolved_config() -> dict[str, Any]:
    cfg = copy.deepcopy(CONFIG)
    cfg["model"] = canonical_model_name(str(cfg["model"]))
    cfg["data_root"] = Path(cfg["data_root"]).expanduser().resolve()
    cfg["output_root"] = Path(cfg["output_root"]).expanduser().resolve()
    cfg["sam2_checkpoint"] = Path(cfg["sam2_checkpoint"]).expanduser().resolve()
    if cfg["segformer_checkpoint"]:
        cfg["segformer_checkpoint"] = Path(cfg["segformer_checkpoint"]).expanduser().resolve()
    if len(cfg["class_names"]) != cfg["num_classes"]:
        raise ValueError("class_names length must equal num_classes")
    if len(cfg["palette"]) != cfg["num_classes"]:
        raise ValueError("palette length must equal num_classes")
    if cfg["num_classes"] != 10 or cfg["class_names"] != CLASS_NAMES:
        raise ValueError("train_10class.py requires the fixed ten-class offroad schema")
    if cfg["palette"] != [list(PALETTE[i]) for i in range(10)] or cfg["mask_folder"] != "mask10":
        raise ValueError("Ten-class palette/mask_folder does not match dataset_color_10class.py")
    for split in ("train", "val", "test"):
        for folder in ("img", "mask10"):
            path = cfg["data_root"] / split / folder
            if not path.is_dir():
                raise FileNotFoundError(f"Missing dataset directory: {path}. Run python datacode/dataset_color_10class.py first.")
    if cfg["verify_source_disjoint"]:
        source_sets: dict[str, set[str]] = {}
        for split in ("train", "val", "test"):
            source_sets[split] = {
                path.stem.split("__", 1)[0]
                for path in (cfg["data_root"] / split / "img").rglob("*")
                if path.is_file()
                and path.suffix.lower()
                in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
            }
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = source_sets[left] & source_sets[right]
            if overlap:
                preview = ", ".join(sorted(overlap)[:10])
                raise RuntimeError(
                    f"Source leakage between {left} and {right}: {preview}"
                )
    return cfg


def run_directory(cfg: dict[str, Any]) -> Path:
    return cfg["output_root"] / cfg["model"] / f"seed_{cfg['seed']}"


def best_checkpoint_path(cfg: dict[str, Any]) -> Path:
    return run_directory(cfg) / "checkpoints" / "best.pt"


def _resume_path(cfg: dict[str, Any]) -> Path | None:
    setting = cfg["resume"]
    if setting is None or setting is False:
        return None
    if str(setting).lower() == "auto":
        candidate = run_directory(cfg) / "checkpoints" / "last.pt"
        return candidate if candidate.is_file() else None
    candidate = Path(setting).expanduser().resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {candidate}")
    return candidate


def _loader(
    cfg: dict[str, Any],
    split: str,
    ctx: DistributedContext,
    *,
    batch_size: int,
) -> tuple[DataLoader, Any]:
    training = split == "train"
    dataset = SegmentationDataset(
        cfg["data_root"],
        split,
        training=training,
        crop_size=cfg["crop_size"],
        scale_range=cfg["scale_range"],
        horizontal_flip_prob=cfg["horizontal_flip_probability"],
        vertical_flip_prob=cfg["vertical_flip_probability"],
        rotate90=cfg["rotate90"],
        rotate90_probability=cfg["rotate90_probability"],
        color_jitter=cfg["color_jitter"],
        color_jitter_probability=cfg["color_jitter_probability"],
        num_classes=cfg["num_classes"],
        ignore_index=cfg["ignore_index"],
    )
    sampler: Any = None
    if ctx.enabled and training:
        sampler = DistributedSampler(
            dataset,
            num_replicas=ctx.world_size,
            rank=ctx.rank,
            shuffle=True,
            seed=cfg["seed"],
            drop_last=False,
        )
    elif ctx.enabled:
        sampler = DistributedEvalSampler(dataset, ctx.rank, ctx.world_size)

    workers = int(cfg["num_workers"])
    sample_count = len(sampler) if sampler is not None else len(dataset)
    # Preserve the protocol's ~395 updates/epoch.  Only discard a singleton
    # final micro-batch, which would make ASPP/PPM 1x1 BatchNorm ill-defined.
    drop_last = bool(training and batch_size > 1 and sample_count % batch_size == 1)
    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": training and sampler is None,
        "sampler": sampler,
        "num_workers": workers,
        "pin_memory": bool(cfg["pin_memory"] and ctx.device.type == "cuda"),
        "drop_last": drop_last,
        "worker_init_fn": seed_worker,
        "generator": make_dataloader_generator(cfg["seed"] + ctx.rank),
    }
    if workers > 0:
        loader_kwargs["persistent_workers"] = bool(cfg["persistent_workers"])
        loader_kwargs["prefetch_factor"] = 2
    return DataLoader(**loader_kwargs), sampler


def _write_environment(cfg: dict[str, Any], ctx: DistributedContext, output: Path) -> None:
    if not ctx.is_main:
        return
    environment = {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "visible_gpu_count": torch.cuda.device_count(),
        "gpu_names": [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ],
        "world_size": ctx.world_size,
        "platform": platform.platform(),
    }
    save_json(cfg, output / "config.json")
    save_json(environment, output / "environment.json")


def _checkpoint_state(
    *,
    cfg: dict[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    best_miou: float,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "model_name": cfg["model"],
        "num_classes": cfg["num_classes"],
        "class_names": cfg["class_names"],
        "palette": cfg["palette"],
        "epoch": epoch,
        "best_miou": best_miou,
        "model": unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "config": cfg,
    }


def _load_model_state(
    model: torch.nn.Module, checkpoint: dict[str, Any], cfg: dict[str, Any]
) -> None:
    checkpoint_name = canonical_model_name(
        checkpoint.get("model_name", cfg["model"])
    )
    if checkpoint_name != cfg["model"]:
        raise ValueError(
            f"Checkpoint is for {checkpoint_name}, but CONFIG selects {cfg['model']}"
        )
    if int(checkpoint.get("num_classes", -1)) != int(cfg["num_classes"]):
        raise ValueError("Checkpoint and CONFIG use different num_classes")
    if list(checkpoint.get("class_names", [])) != list(cfg["class_names"]):
        raise ValueError("Checkpoint and CONFIG use a different semantic class order")
    model.load_state_dict(checkpoint["model"], strict=True)


def _train_worker(ctx: DistributedContext, cfg: dict[str, Any]) -> None:
    seed_everything(cfg["seed"], ctx.rank, cfg["deterministic"])
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg["allow_tf32"])
    torch.backends.cudnn.allow_tf32 = bool(cfg["allow_tf32"])
    output = run_directory(cfg)
    checkpoints = output / "checkpoints"
    if ctx.is_main:
        checkpoints.mkdir(parents=True, exist_ok=True)
    if ctx.enabled:
        dist.barrier()
    _write_environment(cfg, ctx, output)

    model_name = cfg["model"]
    micro_batch = int(cfg["batch_size_per_device"][model_name])
    micro_global = micro_batch * ctx.world_size
    requested_global = int(cfg["global_batch_size"])
    if requested_global % micro_global:
        message = (
            f"global_batch_size={requested_global} is not divisible by "
            f"batch_per_device({micro_batch}) * world_size({ctx.world_size})"
        )
        if cfg["strict_global_batch"]:
            raise ValueError(message)
        accumulation_steps = math.ceil(requested_global / micro_global)
    else:
        accumulation_steps = requested_global // micro_global
    effective_global = micro_global * accumulation_steps

    resume_path = _resume_path(cfg)
    if (
        resume_path is None
        and not cfg["allow_existing_run_without_resume"]
        and ((output / "history.csv").exists() or (checkpoints / "last.pt").exists())
    ):
        raise FileExistsError(
            f"Existing run artifacts found in {output}. Use resume='auto', "
            "change the seed/output path, or explicitly set "
            "allow_existing_run_without_resume=True."
        )
    model = build_model(
        model_name,
        num_classes=cfg["num_classes"],
        pretrained=bool(cfg["pretrained"] and resume_path is None),
        sam2_checkpoint=cfg["sam2_checkpoint"],
        segformer_checkpoint=cfg["segformer_checkpoint"],
    )
    if resume_path is not None:
        resume_checkpoint = load_checkpoint(resume_path, map_location="cpu")
        _load_model_state(model, resume_checkpoint, cfg)
    else:
        resume_checkpoint = None
    model.to(ctx.device)
    if ctx.enabled:
        if cfg["sync_batchnorm"] and ctx.device.type == "cuda":
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(
            model,
            device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None,
            output_device=ctx.local_rank if ctx.device.type == "cuda" else None,
            broadcast_buffers=True,
            find_unused_parameters=False,
        )

    train_loader, train_sampler = _loader(
        cfg, "train", ctx, batch_size=micro_batch
    )
    evaluation_batch = int(cfg["evaluation_batch_size_per_device"])
    val_loader, _ = _loader(cfg, "val", ctx, batch_size=evaluation_batch)
    accumulation_updates_per_epoch = math.ceil(len(train_loader) / accumulation_steps)
    total_updates = cfg["epochs"] * accumulation_updates_per_epoch
    if total_updates <= cfg["warmup_updates"]:
        raise ValueError(
            f"warmup_updates={cfg['warmup_updates']} must be below total updates={total_updates}"
        )

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg["learning_rate"][model_name],
        betas=tuple(cfg["adamw_betas"]),
        weight_decay=cfg["weight_decay"],
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        base_lr=cfg["learning_rate"][model_name],
        total_steps=total_updates,
        warmup_steps=cfg["warmup_updates"],
        start_lr=cfg["warmup_start_lr"],
        min_lr=cfg["minimum_lr"],
    )
    amp_enabled = bool(cfg["amp"] and ctx.device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    criterion = CombinedSegmentationLoss(
        cfg["num_classes"],
        ce_weight=cfg["ce_weight"],
        dice_weight=cfg["dice_weight"],
        ignore_index=cfg["ignore_index"],
        class_weights=None,
        dice_class_weights=None,
        dice_present_classes_only=False,
    ).to(ctx.device)

    start_epoch, best_miou = 1, float("-inf")
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        scheduler.load_state_dict(resume_checkpoint["scheduler"])
        scaler.load_state_dict(resume_checkpoint.get("scaler", {}))
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        best_miou = float(resume_checkpoint.get("best_miou", float("-inf")))

    writer = None
    history = None
    if ctx.is_main:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(output / "tensorboard")
        except ImportError:
            print("[warning] tensorboard is unavailable; CSV logging remains enabled.")
        history = CSVLogger(
            output / "history.csv",
            fieldnames=[
                "epoch",
                "learning_rate",
                "train_loss",
                "train_ce",
                "train_dice",
                "val_loss",
                "val_ce",
                "val_dice",
                "val_mIoU",
                "val_mF1",
                "val_mAcc",
                "val_OA",
                "elapsed_seconds",
            ],
        )
        print(
            f"model={model_name} device={ctx.device} world_size={ctx.world_size} "
            f"micro_batch={micro_batch} accumulation={accumulation_steps} "
            f"effective_global_batch={effective_global} epochs={cfg['epochs']}"
        )

    try:
        for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
            if isinstance(train_sampler, DistributedSampler):
                train_sampler.set_epoch(epoch)
            started = time.perf_counter()
            train_stats = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scheduler,
                scaler,
                device=ctx.device,
                accumulation_steps=accumulation_steps,
                amp=amp_enabled,
                gradient_clip_norm=cfg["gradient_clip_norm"],
                epoch=epoch,
                is_main=ctx.is_main,
            )
            if epoch % int(cfg["validate_every_epochs"]) != 0:
                continue
            val_stats = evaluate(
                unwrap_model(model),
                val_loader,
                criterion,
                device=ctx.device,
                num_classes=cfg["num_classes"],
                class_names=cfg["class_names"],
                ignore_index=cfg["ignore_index"],
                amp=amp_enabled,
                compute_boundary=False,
                description=f"val   {epoch:03d}",
                is_main=ctx.is_main,
            )
            elapsed = time.perf_counter() - started
            miou = float(val_stats["mIoU"] or 0.0)
            is_best = miou > best_miou
            best_miou = max(best_miou, miou)
            if ctx.is_main:
                state = _checkpoint_state(
                    cfg=cfg,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    best_miou=best_miou,
                )
                atomic_torch_save(state, checkpoints / "last.pt")
                if is_best:
                    atomic_torch_save(state, checkpoints / "best.pt")
                row = {
                    "epoch": epoch,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "train_loss": train_stats["loss"],
                    "train_ce": train_stats["ce"],
                    "train_dice": train_stats["dice"],
                    "val_loss": val_stats["loss"],
                    "val_ce": val_stats["ce"],
                    "val_dice": val_stats["dice"],
                    "val_mIoU": val_stats["mIoU"],
                    "val_mF1": val_stats["mF1"],
                    "val_mAcc": val_stats["mAcc"],
                    "val_OA": val_stats["OA"],
                    "elapsed_seconds": elapsed,
                }
                assert history is not None
                history.log(row)
                if writer is not None:
                    for key, value in row.items():
                        if key != "epoch" and value is not None:
                            writer.add_scalar(key, value, epoch)
                print(
                    f"epoch={epoch:03d} train_loss={train_stats['loss']:.4f} "
                    f"val_loss={val_stats['loss']:.4f} "
                    f"val_mIoU={miou:.4f} best={best_miou:.4f}"
                )
                print(f"{'val class':<24} {'IoU':>10} {'Acc':>10}")
                for item in val_stats["per_class"]:
                    iou = "N/A" if item["IoU"] is None else f"{item['IoU']:.2%}"
                    acc = "N/A" if item["Acc"] is None else f"{item['Acc']:.2%}"
                    print(f"{item['id']:>2} {item['name']:<21} {iou:>10} {acc:>10}")

        if ctx.enabled:
            dist.barrier()
        if cfg["test_after_training"]:
            best_path = best_checkpoint_path(cfg)
            if not best_path.is_file():
                raise FileNotFoundError(f"Best checkpoint was not created: {best_path}")
            best_checkpoint = load_checkpoint(best_path, map_location="cpu")
            _load_model_state(unwrap_model(model), best_checkpoint, cfg)
            test_loader, _ = _loader(cfg, "test", ctx, batch_size=evaluation_batch)
            test_stats = evaluate(
                unwrap_model(model),
                test_loader,
                criterion,
                device=ctx.device,
                num_classes=cfg["num_classes"],
                class_names=cfg["class_names"],
                ignore_index=cfg["ignore_index"],
                amp=amp_enabled,
                compute_boundary=cfg["compute_boundary_f1"],
                boundary_tolerance=cfg["boundary_tolerance"],
                description="test(best)",
                is_main=ctx.is_main,
            )
            if ctx.is_main:
                save_evaluation_report(
                    test_stats,
                    output / "test",
                    stem="test",
                    class_names=cfg["class_names"],
                )
                print(
                    f"test mIoU={test_stats['mIoU']:.4f} "
                    f"mF1={test_stats['mF1']:.4f} OA={test_stats['OA']:.4f}"
                )
    finally:
        if writer is not None:
            writer.close()


def _spawn_worker(rank: int, world_size: int, port: int, cfg: dict[str, Any]) -> None:
    ctx = init_distributed(rank, world_size, port=port)
    try:
        _train_worker(ctx, cfg)
    finally:
        cleanup_distributed()


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.bind(("127.0.0.1", 0))
        return int(connection.getsockname()[1])


def main() -> None:
    cfg = resolved_config()
    environment_context = context_from_environment()
    if environment_context is not None:
        try:
            _train_worker(environment_context, cfg)
        finally:
            cleanup_distributed()
        return

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    maximum = cfg["maximum_gpus"]
    if maximum is not None:
        gpu_count = min(gpu_count, int(maximum))
    world_size = gpu_count if cfg["auto_multi_gpu"] and gpu_count > 1 else 1
    if world_size > 1:
        mp.spawn(
            _spawn_worker,
            args=(world_size, _free_local_port(), cfg),
            nprocs=world_size,
            join=True,
        )
    else:
        _spawn_worker(0, 1, _free_local_port(), cfg)


if __name__ == "__main__":
    mp.freeze_support()
    main()
