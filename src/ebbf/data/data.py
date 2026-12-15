import logging

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ebbf.config import EBBFConfig
from ebbf.data.datasets import MultiNuclearPatchDataset, nuclear_patch_collate_fn
from ebbf.data.sampling import TranscriptSampler
from ebbf.data.st_dataset import STDataset, build_gene_panel

logger = logging.getLogger(__name__)

DATASET_WEIGHTINGS = ("area", "nuclei", "uniform")


def checkpoint_gene_panel(checkpoint_path: str | None) -> np.ndarray | None:
    """Gene panel stored in a checkpoint, or None (legacy checkpoint / no checkpoint)."""
    if not checkpoint_path:
        return None
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    genes = ckpt.get("genes") if isinstance(ckpt, dict) else None
    return np.asarray(genes).astype(str) if genes is not None else None


def dataset_weights(stdatas: list[STDataset], weighting: str) -> np.ndarray:
    if weighting == "area":
        w = np.array([s.tissue_area() for s in stdatas], dtype=np.float64)
    elif weighting == "nuclei":
        w = np.array([s.n_nuclei for s in stdatas], dtype=np.float64)
    elif weighting == "uniform":
        w = np.ones(len(stdatas), dtype=np.float64)
    else:
        raise ValueError(
            f"Unknown data.dataset_weighting {weighting!r}; expected one of {DATASET_WEIGHTINGS}"
        )
    if (w <= 0).any():
        raise ValueError(f"Every training dataset needs a positive {weighting} weight; got {w}")
    return w / w.sum()


def instantiate_train_dataloader(
    config: EBBFConfig,
    dataset_paths: str | list[str],
    distributed: bool,
    num_workers: int,
    world_size: int | None = None,
    rank: int | None = None,
    resume_from: str | None = None,
) -> tuple[DataLoader, np.ndarray]:
    """Training DataLoader over one or more STDatasets, plus the model's gene panel.

    With several datasets, each patch is drawn from one of them at random (weighted by
    ``config.data.dataset_weighting``) and gene indices are remapped into a shared panel:
    the panel of ``resume_from`` if it stores one, else the union of the datasets' panels.
    Sets ``config.n_genes`` to the panel size.
    """
    if isinstance(dataset_paths, str):
        dataset_paths = [dataset_paths]
    dataset_paths = list(dataset_paths)
    if not dataset_paths:
        raise ValueError("At least one training dataset is required")

    stdatas = [STDataset.load(p) for p in dataset_paths]
    drop_unknown = bool(getattr(config.data, "drop_unknown_genes", False))
    panel = build_gene_panel(
        stdatas, base_panel=checkpoint_gene_panel(resume_from), drop_unknown=drop_unknown
    )
    config.n_genes = int(len(panel))

    nuc_kwargs = dict(
        patch_size=config.data.patch_size,
        patch_padding=config.data.patch_padding,
        dataset_size=int(config.data.dataset_size),
        min_nucs=int(config.data.min_nucs),
        gene_panel=panel,
        drop_unknown_genes=drop_unknown,
    )
    if len(stdatas) == 1:
        dataset = stdatas[0].get_nuc_dataset(**nuc_kwargs)
    else:
        weights = dataset_weights(stdatas, config.data.dataset_weighting)
        if rank in (None, 0):
            logger.info(
                "Training on %d datasets with a %d-gene panel (weighting=%s):",
                len(stdatas),
                len(panel),
                config.data.dataset_weighting,
            )
            for path, s, w in zip(dataset_paths, stdatas, weights, strict=True):
                logger.info(
                    "  %s: %d genes, %d nuclei, %d boxes, area=%.3g, weight=%.3f",
                    path,
                    s.genes.shape[0],
                    s.n_nuclei,
                    len(s.boxes),
                    s.tissue_area(),
                    w,
                )
        dataset = MultiNuclearPatchDataset(
            [s.get_nuc_dataset(**nuc_kwargs) for s in stdatas],
            weights=weights,
            dataset_size=int(config.data.dataset_size),
        )
    collate_fn = nuclear_patch_collate_fn

    sampler = (
        DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        if distributed
        else None
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.train.batch_size,
        pin_memory=True,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        multiprocessing_context=("fork" if (distributed and num_workers > 0) else None),
        sampler=sampler,
    )
    return dataloader, panel


def instantiate_transcript_sampler(config: EBBFConfig, device: torch.device | None = None):
    return TranscriptSampler(
        patch_size=config.data.patch_size,
        patch_padding=config.data.patch_padding,
        max_tx=config.data.max_tx,
        min_tx_factor=config.data.min_tx_factor,
        max_tx_factor=config.data.max_tx_factor,
        oversample_tx_factor=config.data.oversample_tx_factor,
        img_resolution=config.model.img_resolution,
        n_genes=config.n_genes,
        draw_ellipse=(config.model.conditioned is not None),
        max_nuc_dropout_prob=config.data.max_nuc_dropout_prob,
        triangle_dirichlet_scale=config.data.triangle_dirichlet_scale,
        max_cell_expansion_factor=config.data.max_cell_expansion_factor,
        max_noise_prob=config.data.max_noise_prob,
        max_noise_scale=config.data.max_noise_scale,
        max_nucleus_swap_prob=config.data.max_nucleus_swap_prob,
        nucleus_swap_radius=config.data.nucleus_swap_radius,
        max_garbage_prob=config.data.max_garbage_prob,
        min_garbage_intercellular_ratio=config.data.min_garbage_intercellular_ratio,
        max_garbage_intercellular_ratio=config.data.max_garbage_intercellular_ratio,
        raster_resolution=config.data.raster_resolution,
        min_uniform_prob=config.data.min_uniform_prob,
        max_uniform_prob=config.data.max_uniform_prob,
        device=device,
    )
