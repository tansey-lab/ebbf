import logging
import os
import shutil
import tempfile
import uuid

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn.functional as F
import wandb
from omegaconf import OmegaConf
from torch.distributed import destroy_process_group, init_process_group
from torch.distributions.beta import Beta
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

from ebbf.config import EBBFConfig
from ebbf.data.data import instantiate_train_dataloader, instantiate_transcript_sampler
from ebbf.data.patch import NuclearBatch
from ebbf.model.model import has_legacy_nuc_embedding, instantiate_model

logger = logging.getLogger(__name__)


def make_rendezvous_init_method() -> str:
    """Return a fresh ``file://`` init method for single-node DDP.

    All ranks run on one node (``mp.spawn``), so the rendezvous file only has to be
    visible locally. It goes in ``$EBBF_DDP_RDZV_DIR`` if set, else the system temp
    dir (``$TMPDIR``, which SLURM usually points at job-local storage). The name is
    unique per launch, so concurrent jobs never share a file, and no TCP port is
    needed, so jobs on the same node cannot collide on one.

    Must be called once in the parent process and passed to every rank.
    """
    rdzv_dir = os.environ.get("EBBF_DDP_RDZV_DIR") or tempfile.gettempdir()
    os.makedirs(rdzv_dir, exist_ok=True)
    return "file://" + os.path.join(os.path.abspath(rdzv_dir), f"ebbf_ddp_rdzv_{uuid.uuid4().hex}")


def ddp_setup(rank, world_size, init_method: str | None = None):
    """
    Args:
        rank: Unique identifier of each process
        world_size: Total number of processes
        init_method: Shared rendezvous URL from make_rendezvous_init_method().
            If None, falls back to env:// (MASTER_ADDR/MASTER_PORT must be set,
            e.g. by torchrun).
    """
    torch.cuda.set_device(rank)
    init_process_group(
        backend="nccl",
        init_method=init_method or "env://",
        rank=rank,
        world_size=world_size,
    )


class Trainer:
    def __init__(
        self,
        config: EBBFConfig,
        model: torch.nn.Module,
        train_dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        output_dir: str,
        is_distributed: bool = False,
        is_main_process: bool = True,
        genes: "list[str] | None" = None,
        loss_history: "list[dict] | None" = None,
    ) -> None:
        self.device = device
        ## Per-epoch mean losses, carried across resumes in the checkpoint so reporting
        ## can plot the full training curve without wandb.
        self.loss_history: list[dict] = list(loss_history or [])
        ## Gene panel the model's gene embedding is indexed by; saved in every checkpoint
        ## so inference can map any slide's genes onto it.
        self.genes: list[str] | None = [str(g) for g in genes] if genes is not None else None
        self.config = config
        self.is_distributed = is_distributed
        self.is_main_process = is_main_process

        model = model.to(device)
        if is_distributed:
            self.model = DDP(model, device_ids=[device.index], find_unused_parameters=True)
        else:
            self.model = model

        logger.info("Instantiating transcript sampler...")
        self.tx_sampler = instantiate_transcript_sampler(config, device=device)
        logger.info(f"Transcript sampler ready (max_tx={config.data.max_tx})")
        self.time_distribution = Beta(
            torch.tensor(1.0, device=device).float(),
            torch.tensor(config.train.time_skew, device=device).float(),
        )
        self.train_dataloader = train_dataloader
        self.optimizer = optimizer
        self.patch_size: float = config.data.patch_size
        self.grad_accum_steps: int = config.train.grad_accum_steps
        self.n_epochs: int = config.train.n_epochs
        self.clip_grad: float = config.optim.clip_grad
        self.use_ema: bool = config.train.use_ema
        self.ema_warmup_epochs: int = config.train.ema_warmup_epochs
        self.save_freq: int = config.train.save_freq
        self.wandb_enabled: bool = config.train.wandb_enabled
        self.pred_noise: bool = config.model.get("pred_noise", True)
        self.noise_scale_factor: float = config.train.noise_scale_factor

        if is_main_process:
            if self.wandb_enabled:
                # Check if wandb API key is available; if not, run in offline mode
                wandb_mode = "online"
                if not torch.cuda.is_available():
                    wandb_mode = "offline"
                elif not os.environ.get("WANDB_API_KEY"):
                    # No API key configured, use offline mode
                    wandb_mode = "offline"
                else:
                    wandb.login()
                self.run = wandb.init(
                    project="Transcript diffusion",
                    config=OmegaConf.to_container(config, resolve=True),
                    mode=wandb_mode,
                )

            self.output_dir = output_dir
            os.makedirs(self.output_dir, exist_ok=True)

            ## Save out the configurations
            OmegaConf.save(config, os.path.join(self.output_dir, "config.yaml"))
            if self.genes is not None:
                with open(os.path.join(self.output_dir, "genes.txt"), "w") as f:
                    f.write("\n".join(self.genes) + "\n")

    def _get_model_module(self):
        """Get the underlying model (unwrap DDP if needed)."""
        if self.is_distributed:
            return self.model.module
        return self.model

    def _generate_path(self, batch: NuclearBatch):
        batch.to(self.device)
        tx_batch = self.tx_sampler.sample_transcripts(batch)
        tx_pos_0 = tx_batch["tx_xy"]
        tx_pos_1 = tx_batch["tx_nuc_xy"]
        tx_seqlens = tx_batch["tx_seqlens"]

        batch_size = tx_seqlens.shape[0]

        ## sample time
        t = self.time_distribution.sample((batch_size,))
        t_rep = torch.repeat_interleave(t, repeats=tx_seqlens, dim=0).unsqueeze(-1)

        ## interpolate
        tx_pos_t = t_rep * tx_pos_1 + (1 - t_rep) * tx_pos_0

        ## target
        target = tx_pos_1 - tx_pos_0

        tx_batch["tx_pos_t"] = tx_pos_t
        tx_batch["t"] = t.squeeze()
        tx_batch["target"] = target

        return tx_batch

    def _calculate_loss(self, batch):
        tx_batch = self._generate_path(batch)
        pred = self.model(
            tx_pos=tx_batch["tx_pos_t"],
            gene_idx=tx_batch["tx_gene_idx"],
            t=tx_batch["t"],
            tx_seqlens=tx_batch["tx_seqlens"],
            nuc_seqlens=(tx_batch["nuc_seqlens"] if "nuc_seqlens" in tx_batch else None),
            nuc_ellipse_pos=(
                tx_batch["nuc2ellipse_coordinates"]
                if "nuc2ellipse_coordinates" in tx_batch
                else None
            ),
            nuc_ellipse_seqlens=(
                tx_batch["nuc2ellipse_seqlens"] if "nuc2ellipse_seqlens" in tx_batch else None
            ),
        )

        ## Velocity loss on the first two output channels
        velocity_pred = pred[:, :2]
        vloss = torch.mean(torch.square(velocity_pred - tx_batch["target"].squeeze()))
        ## Scale to be on the absolute scale
        vloss = (0.25 * self.patch_size**2) * vloss

        if self.pred_noise:
            noise_pred = pred[:, 2]
            nloss = F.binary_cross_entropy_with_logits(
                noise_pred, target=tx_batch["tx_is_noise"], reduction="mean"
            )
            loss = vloss + self.noise_scale_factor * nloss
        else:
            loss = vloss

        ## gradient accumulation
        loss = loss / self.grad_accum_steps
        return loss, vloss.detach(), (nloss.detach() if self.pred_noise else None)

    def _run_batch(self, batch, step: int, epoch: int):
        ## Accumulate gradients
        if (step + 1) % self.grad_accum_steps == 0:
            loss, vloss, nloss = self._calculate_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
            self.optimizer.step()
            self.optimizer.zero_grad()
            if self.use_ema:
                self._get_model_module().update_ema(overwrite=(epoch < self.ema_warmup_epochs))
        else:
            if self.is_distributed:
                with self.model.no_sync():  ## No need to sync when we don't take a step
                    loss, vloss, nloss = self._calculate_loss(batch)
                    loss.backward()
            else:
                loss, vloss, nloss = self._calculate_loss(batch)
                loss.backward()
        return (
            loss.item() * self.grad_accum_steps,
            vloss.item() * self.grad_accum_steps,
            (nloss.item() if nloss is not None else None),
        )

    def _run_epoch(self, epoch):
        self.model.train(True)
        if self.is_distributed:
            self.train_dataloader.sampler.set_epoch(epoch)
        epoch_loss = 0.0
        epoch_vloss = 0.0
        epoch_nloss = 0.0
        n_batches = len(self.train_dataloader)

        # Use tqdm for progress tracking on main process
        if self.is_main_process:
            pbar = tqdm(
                enumerate(self.train_dataloader),
                total=n_batches,
                desc=f"Epoch {epoch}",
                leave=False,
            )
        else:
            pbar = enumerate(self.train_dataloader)

        for step, batch in pbar:
            loss, vloss, nloss = self._run_batch(batch, step, epoch)
            if self.is_main_process:
                if self.wandb_enabled:
                    log_dict = {"Train loss (step)": loss, "Velocity loss (step)": vloss}
                    if nloss is not None:
                        log_dict["Noise loss (step)"] = nloss
                    self.run.log(log_dict)
                epoch_loss += loss / n_batches
                epoch_vloss += vloss / n_batches
                if nloss is not None:
                    epoch_nloss += nloss / n_batches
                if hasattr(pbar, "set_postfix"):
                    pbar.set_postfix(loss=f"{loss:.4f}")

        if self.is_main_process:
            if self.wandb_enabled:
                self.run.log({"Train loss (epoch)": epoch_loss, "Epoch": epoch})
            self._record_epoch_loss(
                epoch, epoch_loss, epoch_vloss, epoch_nloss if self.pred_noise else None
            )

    def _record_epoch_loss(self, epoch, loss, vloss, nloss):
        ## A resumed run repeats the epoch it was interrupted in; keep the latest value.
        self.loss_history = [h for h in self.loss_history if h["epoch"] != epoch]
        self.loss_history.append(
            {
                "epoch": int(epoch),
                "loss": float(loss),
                "velocity_loss": float(vloss),
                "noise_loss": None if nloss is None else float(nloss),
            }
        )
        with open(os.path.join(self.output_dir, "loss_history.csv"), "w") as f:
            f.write("epoch,loss,velocity_loss,noise_loss\n")
            for h in self.loss_history:
                nl = "" if h["noise_loss"] is None else h["noise_loss"]
                f.write(f"{h['epoch']},{h['loss']},{h['velocity_loss']},{nl}\n")

    def _save_checkpoint(self, epoch):
        to_save = {
            "model": self._get_model_module().state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "loss_history": self.loss_history,
        }
        if self.genes is not None:
            to_save["genes"] = self.genes
        torch.save(to_save, os.path.join(self.output_dir, "chkpoint.pt"))

    def train(self, start_epoch: int = 0, resume_from: str | None = None):
        # Already trained to max epochs: nothing to do. Re-emit the resumed
        # checkpoint byte-for-byte (a plain file copy, NOT torch.save) so the
        # weights output is identical across resumes. Re-serializing here would
        # change the file and invalidate the downstream inference cache, causing
        # a completed pipeline to restart inference on every `-resume`.
        if start_epoch >= self.n_epochs:
            if self.is_main_process:
                logger.info(
                    "Checkpoint already at max epochs (%d); skipping training.",
                    self.n_epochs,
                )
                if resume_from:
                    dst = os.path.join(self.output_dir, "chkpoint.pt")
                    if os.path.abspath(resume_from) != os.path.abspath(dst):
                        shutil.copyfile(resume_from, dst)
            return

        if self.is_main_process:
            logger.info(
                f"Starting training: {self.n_epochs} epochs (from epoch {start_epoch}), "
                f"{len(self.train_dataloader)} batches/epoch"
            )
            logger.info("Waiting for first batch from DataLoader workers...")

        for epoch in range(start_epoch, self.n_epochs):
            self._run_epoch(epoch)
            if self.is_main_process and (epoch % self.save_freq == 0):
                self._save_checkpoint(epoch)
        # Final save
        if self.is_main_process:
            self._save_checkpoint(self.n_epochs - 1)


def main_distributed(
    rank: int,
    world_size: int,
    config: EBBFConfig,
    dataset_paths: str | list[str],
    output_dir: str,
    resume_from: str | None = None,
    init_method: str | None = None,
):
    """Distributed training entry point (multi-GPU)."""
    ddp_setup(rank, world_size, init_method)
    num_workers = config.train.num_workers
    dataloader, genes = instantiate_train_dataloader(
        config,
        dataset_paths=dataset_paths,
        distributed=True,
        num_workers=num_workers,
        world_size=world_size,
        rank=rank,
        resume_from=resume_from,
    )

    device = torch.device(f"cuda:{rank}")
    model = instantiate_model(config, device=device, checkpoint_path=resume_from)
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.optim.lr,
        betas=(config.optim.beta1, config.optim.beta2),
        eps=config.optim.eps,
    )

    # Restore optimizer state and get start epoch if resuming from checkpoint
    start_epoch = 0
    loss_history = None
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device)
        ## Adam moments of a legacy per-cell-type nucleus embedding don't fit the single
        ## embedding, so fine-tuning from a legacy checkpoint starts with a fresh optimizer.
        if "optimizer" in ckpt and not has_legacy_nuc_embedding(ckpt["model"]):
            optimizer.load_state_dict(ckpt["optimizer"])
            if rank == 0:
                logger.info("Restored optimizer state from checkpoint")
        if "epoch" in ckpt:
            start_epoch = ckpt["epoch"] + 1
            if rank == 0:
                logger.info(f"Resuming from epoch {start_epoch}")
        loss_history = ckpt.get("loss_history")

    trainer = Trainer(
        config=config,
        model=model,
        train_dataloader=dataloader,
        optimizer=optimizer,
        device=device,
        output_dir=output_dir,
        is_distributed=True,
        is_main_process=(rank == 0),
        genes=list(genes),
        loss_history=loss_history,
    )
    trainer.train(start_epoch=start_epoch, resume_from=resume_from)
    destroy_process_group()


def main_single(
    config: EBBFConfig,
    device: torch.device,
    dataset_paths: str | list[str],
    output_dir: str,
    resume_from: str | None = None,
):
    """Single-process training entry point (CPU or single GPU)."""
    num_workers = config.train.num_workers

    logger.info(
        f"Initializing DataLoader with {num_workers} workers, "
        f"max_tx={config.data.max_tx}, dataset_size={config.data.dataset_size}"
    )
    dataloader, genes = instantiate_train_dataloader(
        config,
        dataset_paths=dataset_paths,
        distributed=False,
        num_workers=num_workers,
        resume_from=resume_from,
    )
    logger.info("DataLoader initialized, workers starting to prefetch batches...")

    model = instantiate_model(config, device=device, checkpoint_path=resume_from)
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.optim.lr,
        betas=(config.optim.beta1, config.optim.beta2),
        eps=config.optim.eps,
    )

    # Restore optimizer state and get start epoch if resuming from checkpoint
    start_epoch = 0
    loss_history = None
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device)
        ## Adam moments of a legacy per-cell-type nucleus embedding don't fit the single
        ## embedding, so fine-tuning from a legacy checkpoint starts with a fresh optimizer.
        if "optimizer" in ckpt and not has_legacy_nuc_embedding(ckpt["model"]):
            optimizer.load_state_dict(ckpt["optimizer"])
            logger.info("Restored optimizer state from checkpoint")
        if "epoch" in ckpt:
            start_epoch = ckpt["epoch"] + 1
            logger.info(f"Resuming from epoch {start_epoch}")
        loss_history = ckpt.get("loss_history")

    trainer = Trainer(
        config=config,
        model=model,
        train_dataloader=dataloader,
        optimizer=optimizer,
        device=device,
        output_dir=output_dir,
        is_distributed=False,
        is_main_process=True,
        genes=list(genes),
        loss_history=loss_history,
    )
    trainer.train(start_epoch=start_epoch, resume_from=resume_from)


# Keep old name for backwards compatibility
main = main_distributed
