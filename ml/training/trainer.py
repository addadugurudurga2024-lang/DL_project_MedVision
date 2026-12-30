"""
MedVision AI - Phase 3: Objective 11 - Training & Validation Loop Engine
Location: ml/training/trainer.py

Implements modular, CPU-safe training and validation execution for DenseNet-121:
- Forward propagation, BCEWithLogitsLoss computation, backpropagation, optimizer stepping.
- Deterministic validation with torch.no_grad().
- Real-time RAM and throughput monitoring with safety thresholds.
- Metrics logging and checkpoint persistence.
"""

import time
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.training.metrics import MultiLabelMetricsCalculator
from ml.training.checkpoint import save_checkpoint
from ml.training.early_stopping import EarlyStopping
from ml.training.scheduler import step_scheduler

class Trainer:
    """
    Manages DenseNet-121 training, validation, checkpointing, and resource monitoring.
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[object] = None,
        early_stopping: Optional[EarlyStopping] = None,
        device: Optional[torch.device] = None,
        checkpoint_dir: Path | str = "artifacts/models/densenet121",
        model_config: Optional[Dict[str, Any]] = None,
        training_config: Optional[Dict[str, Any]] = None,
        memory_limit_mb: float = 12000.0,
        log_interval: int = 50,
        seed: int = 42
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.early_stopping = early_stopping
        self.device = device or torch.device("cpu")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model_config = model_config or {}
        self.training_config = training_config or {}
        self.memory_limit_mb = memory_limit_mb
        self.log_interval = log_interval
        self.seed = seed

        self.history: List[Dict[str, Any]] = []
        self.best_val_loss = float("inf")
        self.current_epoch = 0

    def check_memory(self):
        """Monitors current process RSS memory and guards against system crash."""
        rss_mb = psutil.Process().memory_info().rss / (1024 ** 2)
        if rss_mb > self.memory_limit_mb:
            raise MemoryError(
                f"Process RAM usage ({rss_mb:.1f} MB) exceeded configured safety ceiling "
                f"({self.memory_limit_mb:.1f} MB). Halting execution to protect host stability."
            )
        return rss_mb

    def train_epoch(
        self,
        epoch: int,
        max_batches: Optional[int] = None,
        start_batch: int = 0,
        initial_total_loss: float = 0.0,
        initial_samples: int = 0
    ) -> Tuple[float, float]:
        """
        Executes one complete training epoch over the training DataLoader.
        Args:
            epoch: Epoch index (1-based)
            max_batches: Optional limit for unit tests or benchmarking.
            start_batch: Batch index to resume from (skips earlier batches quickly).
            initial_total_loss: Cumulative loss from batches prior to start_batch.
            initial_samples: Cumulative sample count from batches prior to start_batch.
        Returns:
            (average_train_loss, epoch_duration_seconds)
        """
        self.model.train()
        total_loss = initial_total_loss
        num_batches = start_batch
        total_samples = initial_samples

        if start_batch > 0 and hasattr(self.train_loader.dataset, "fast_skip"):
            self.train_loader.dataset.fast_skip = True
            print(f"  [Resumption] Fast-skipping first {start_batch:,} batches to resume training...", flush=True)

        start_time = time.time()
        active_start_time = None

        for batch_idx, (images, targets) in enumerate(self.train_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            if start_batch > 0 and batch_idx < start_batch:
                if batch_idx == start_batch - 1:
                    if hasattr(self.train_loader.dataset, "fast_skip"):
                        self.train_loader.dataset.fast_skip = False
                    active_start_time = time.time()
                    print(f"  [Resumption] Fast-skip complete. Resuming forward & backward passes at batch {start_batch + 1}...", flush=True)
                continue

            if active_start_time is None:
                active_start_time = time.time()

            images = images.to(self.device, non_blocking=False)
            targets = targets.to(self.device, non_blocking=False)
            batch_size = images.size(0)

            # Gradient zeroing
            self.optimizer.zero_grad()

            # Forward pass
            logits = self.model(images)

            # Multi-label loss
            loss = self.criterion(logits, targets)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss ({loss.item()}) at epoch {epoch}, batch {batch_idx}")

            # Backward pass & optimizer step
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * batch_size
            total_samples += batch_size
            num_batches += 1

            # Logging, ETA, and intermediate checkpointing
            if (batch_idx + 1) % self.log_interval == 0 or (batch_idx + 1) == len(self.train_loader):
                rss_mb = self.check_memory()
                avg_b_loss = total_loss / total_samples
                active_batches = (batch_idx + 1) - start_batch
                elapsed_active = time.time() - active_start_time if active_start_time else 1.0
                sec_per_b = elapsed_active / max(1, active_batches)
                rem_sec = sec_per_b * (len(self.train_loader) - (batch_idx + 1))
                eta_hrs = rem_sec / 3600.0
                print(
                    f"Epoch [{epoch}] Batch [{batch_idx + 1}/{len(self.train_loader)}] "
                    f"Train Loss: {avg_b_loss:.4f} | Speed: {sec_per_b:.2f}s/batch | "
                    f"ETA: {eta_hrs:.2f}h | RAM: {rss_mb:.1f} MB",
                    flush=True
                )

                # Save intermediate in-progress checkpoint every 1,000 batches
                if (batch_idx + 1) % 1000 == 0:
                    in_prog = self.checkpoint_dir / "in_progress_checkpoint.pth"
                    save_checkpoint(
                        in_prog,
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        epoch=epoch,
                        val_loss=avg_b_loss,
                        seed=self.seed
                    )

        duration = time.time() - start_time
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        return avg_loss, duration

    def validate(self, epoch: int, max_batches: Optional[int] = None) -> Tuple[float, Dict[str, Any], float]:
        """
        Executes deterministic evaluation over the validation DataLoader.
        Returns:
            (average_val_loss, metrics_dict, duration_seconds)
        """
        self.model.eval()
        calculator = MultiLabelMetricsCalculator()
        total_loss = 0.0
        total_samples = 0
        start_time = time.time()

        with torch.no_grad():
            for batch_idx, (images, targets) in enumerate(self.val_loader):
                if max_batches is not None and batch_idx >= max_batches:
                    break

                images = images.to(self.device, non_blocking=False)
                targets = targets.to(self.device, non_blocking=False)
                batch_size = images.size(0)

                logits = self.model(images)
                loss = self.criterion(logits, targets)

                total_loss += loss.item() * batch_size
                total_samples += batch_size

                calculator.update(logits, targets)

        duration = time.time() - start_time
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        metrics = calculator.compute()

        return avg_loss, metrics, duration

    def fit(
        self,
        num_epochs: int = 10,
        max_train_batches: Optional[int] = None,
        max_val_batches: Optional[int] = None,
        start_batch: int = 0,
        initial_total_loss: float = 0.0,
        initial_samples: int = 0
    ) -> List[Dict[str, Any]]:
        """
        Full training and validation execution loop with checkpointing and early stopping.
        """
        print(f"\nBeginning DenseNet-121 Training Pipeline ({num_epochs} epochs)...", flush=True)

        for epoch in range(1, num_epochs + 1):
            self.current_epoch = epoch
            print(f"\n--- Epoch {epoch}/{num_epochs} ---", flush=True)

            # 1. Training step
            train_loss, train_dur = self.train_epoch(
                epoch,
                max_batches=max_train_batches,
                start_batch=start_batch if epoch == 1 else 0,
                initial_total_loss=initial_total_loss if epoch == 1 else 0.0,
                initial_samples=initial_samples if epoch == 1 else 0
            )

            # 2. Validation step
            val_loss, val_metrics, val_dur = self.validate(epoch, max_batches=max_val_batches)

            # 3. Learning rate update
            current_lr = step_scheduler(self.scheduler, val_loss)

            # 4. Record history
            epoch_summary = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "train_duration_sec": round(train_dur, 2),
                "val_duration_sec": round(val_dur, 2),
                "learning_rate": current_lr,
                "macro_auroc": val_metrics.get("macro_auroc"),
                "macro_auprc": val_metrics.get("macro_auprc"),
                "classes": val_metrics.get("classes", {})
            }
            self.history.append(epoch_summary)

            print(
                f"[EPOCH {epoch} SUMMARY] Train Loss: {train_loss:.4f} ({train_dur:.1f}s) | "
                f"Val Loss: {val_loss:.4f} ({val_dur:.1f}s) | "
                f"Macro AUROC: {val_metrics.get('macro_auroc')} | LR: {current_lr}",
                flush=True
            )

            # 5. Checkpointing
            last_path = self.checkpoint_dir / "last_checkpoint.pth"
            save_checkpoint(
                last_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=epoch,
                val_loss=val_loss,
                metrics=val_metrics,
                model_config=self.model_config,
                training_config=self.training_config,
                training_history=self.history,
                seed=self.seed
            )

            # Check if best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_path = self.checkpoint_dir / "best_model.pth"
                save_checkpoint(
                    best_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    val_loss=val_loss,
                    metrics=val_metrics,
                    model_config=self.model_config,
                    training_config=self.training_config,
                    training_history=self.history,
                    seed=self.seed
                )
                print(f"  [SAVED] New best validation checkpoint: {best_path}")

            # 6. Early stopping evaluation
            if self.early_stopping:
                improved = self.early_stopping.step(val_loss)
                if self.early_stopping.early_stop:
                    print(f"\n[EARLY STOPPING TRIGGERED] Validation loss has not improved for {self.early_stopping.patience} epochs. Terminating training.")
                    break

        return self.history

