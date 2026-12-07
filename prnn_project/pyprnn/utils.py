"""
Utility classes and functions for data processing, training, 
and evaluating PRNN models.
"""

import os
import time
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from typing import Any, Optional, List, Tuple



class Normalizer:
    """
    Min-Max normalization for strain features.
    Scales strain data to a [-1, 1] interval while guarding against constant zero channels.
    """

    def __init__(self, x_tensor: torch.Tensor):
        self.min = x_tensor.min(dim=0).values
        self.max = x_tensor.max(dim=0).values
        self.span = torch.clamp(self.max - self.min, min=1e-12)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Applies Min-Max scaling to map features to [-1, 1]."""
        return 2.0 * ((x - self.min) / self.span) - 1.0


class StressStrainDataset(Dataset):
    """
    Custom dataset for handling stress-strain paths.
    Data is loaded with pandas, and stress-strain pairs are split 
    into paths of 'seq_length' time steps. 
    """
    def __init__(
        self,
        filename: str,
        features: List[int],
        targets: List[int],
        seq_length: int,
        normalize_features: bool = False,
        normalizer: Optional[Normalizer] = None,
        dtype: torch.dtype = torch.float64,
    ):
        df = pd.read_csv(filename, sep=r"\s+", header=None)
        self.seq_length = seq_length

        self.X = torch.tensor(df[features].values, dtype=dtype)
        self.T = torch.tensor(df[targets].values, dtype=dtype)

        self.normalize_features = normalize_features
        if self.normalize_features:
            self._normalizer = normalizer if normalizer is not None else Normalizer(self.X)

    def __len__(self) -> int:
        """Returns the total number of complete load paths (sequences) in the dataset."""
        return int(self.X.shape[0] / self.seq_length)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts a full temporal load path for the given index.
        Returns a tuple of (strain_path, stress_path).
        """
        start = idx * self.seq_length
        end = start + self.seq_length

        strain_path = self.X[start:end, :]
        stress_path = self.T[start:end, :]

        if self.normalize_features:
            return self._normalizer(strain_path), stress_path
        else:
            return strain_path, stress_path

    def get_normalizer(self) -> Optional[Normalizer]:
        """Returns the normalizer instance if feature normalization is enabled."""
        return self._normalizer if self.normalize_features else None


class RelativeError(nn.Module):
    """
    Custom loss function computing the mean relative error.
    Includes a minimum norm floor to prevent division by zero near unloaded states.
    """

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Computes the mean relative L2 error with a minimum norm floor `self.eps`."""
        numerator = torch.norm(y_pred - y_true, dim=-1)
        denominator = torch.clamp(torch.norm(y_true, dim=-1), min=self.eps)
        return torch.mean(numerator / denominator)

class RobustRelativeError(nn.Module):
    """
    Custom loss function combining absolute and relative error properties.
    Prevents instability by regularizing the denominator with a reference stress.
    """

    def __init__(self, sigma_ref: float = 1.0):
        super().__init__()
        self.sigma_ref = sigma_ref

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        diff = torch.norm(y_true - y_pred, p=2, dim=-1)
        denominator = torch.norm(y_true, p=2, dim=-1) + self.sigma_ref
        return torch.mean(diff / denominator)


class Trainer:
    """
    Class for handling standard network training tasks.
    Wraps an existing PyTorch model and performs training and evaluation.
    Early stopping is implemented with adjustable patience.
    """
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        loss: Optional[nn.Module] = None,
        scheduler: Optional[Any] = None,
    ):
        self._model = model
        self._epoch = 0
        self._criterion = loss if loss is not None else nn.MSELoss()
        self._optimizer = (
            optimizer if optimizer is not None else torch.optim.Adam(self._model.parameters())
        )
        self.device = next(self._model.parameters()).device
        self.scheduler = scheduler
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []

        self._best_val = float("inf")
        self._best_state_dict = copy.deepcopy(self._model.state_dict())

        total_params = sum(p.numel() for p in self._model.parameters() if p.requires_grad)
        print(f"Total trainable parameter count: {total_params}\n")

    def train(
        self,
        training_loader: torch.utils.data.DataLoader,
        validation_loader: torch.utils.data.DataLoader,
        epochs: int = 100,
        patience: int = 20,
        interval: int = 1,
        verbose: bool = True,
    ) -> None:
        """
        Executes the main training loop with periodic validation and early stopping.

        This method handles device placement (CPU/GPU), performs forward and backward 
        passes, applies gradient clipping to prevent exploding gradients in recurrent 
        paths, and tracks the best model state based on validation loss.

        Args:
            training_loader (DataLoader): DataLoader providing batches of strain and stress paths for training.
            validation_loader (DataLoader): DataLoader providing batches for validation.
            epochs (int, optional): Maximum number of training epochs. Defaults to 100.
            patience (int, optional): Number of validation intervals to wait for an improvement 
                in validation loss before stopping the training. Defaults to 20.
            interval (int, optional): Frequency (in epochs) at which the validation set 
                is evaluated. Defaults to 1.
            verbose (bool, optional): If True, prints loss progression and early stopping 
                messages to the console. Defaults to True.
        """
        self._model.train()
        stall_iters = 0
        torch.autograd.set_detect_anomaly(False)

        for i in range(epochs):
            running_loss_total = 0.0
            total_train_samples = 0

            for inputs, targets in training_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                predictions = self._model(inputs)
                loss = self._criterion(predictions, targets)

                self._optimizer.zero_grad(set_to_none=True)
                loss.backward()

                # Gradient clipping to prevent exploding gradients in PRNN temporal unrolling
                nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=0.1)

                self._optimizer.step()

                current_batch_size = inputs.size(0)
                running_loss_total += loss.item() * current_batch_size
                total_train_samples += current_batch_size

            epoch_train_loss = running_loss_total / total_train_samples
            self._epoch += 1

            if i < interval or i % interval == 0:
                with torch.no_grad():
                    self._model.eval()
                    running_val_loss_total = 0.0
                    total_val_samples = 0

                    for x, t in validation_loader:
                        x = x.to(self.device, non_blocking=True)
                        t = t.to(self.device, non_blocking=True)
                        y = self._model(x)
                        loss = self._criterion(y, t)

                        current_batch_size = x.size(0)
                        running_val_loss_total += loss.item() * current_batch_size
                        total_val_samples += current_batch_size

                    epoch_val_loss = running_val_loss_total / total_val_samples

                    self.train_losses.append(epoch_train_loss)
                    self.val_losses.append(epoch_val_loss)
                    self._model.train()

                if self.scheduler is not None:
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(epoch_val_loss)
                    else:
                        self.scheduler.step()

                if verbose:
                    print(
                        f"Epoch {self._epoch} | Training Loss: {epoch_train_loss:.6e} | "
                        f"Validation Loss: {epoch_val_loss:.6e}"
                    )

                if epoch_val_loss <= self._best_val:
                    self._best_val = epoch_val_loss
                    self._best_state_dict = copy.deepcopy(self._model.state_dict())
                    stall_iters = 0

                    if verbose:
                        print("The best historical model has been updated. Resetting early stop counter.")
                else:
                    stall_iters += interval if i > interval else 1

                if stall_iters >= patience:
                    if verbose:
                        print("Early stopping criterion reached.")
                    break

        print("End of training.")

    def eval(
        self, test_loader: torch.utils.data.DataLoader, verbose: bool = True
    ) -> Tuple[float, float, torch.Tensor, torch.Tensor]:
        """
        Evaluates the model on a test/validation loader using the best historical weights.
        
        Returns:
            Tuple[float, float, torch.Tensor, torch.Tensor]:
                - mse_loss: Mean Squared Error across all sequences.
                - rmse_loss: Root Mean Squared Error (in MPa).
                - all_predictions: Concatenated predicted stresses [N_samples, seq_len, 6].
                - all_targets: Concatenated ground-truth stresses [N_samples, seq_len, 6].
        """
        # Restaura temporariamente os melhores pesos salvos durante o treino
        
        live_state = copy.deepcopy(self._model.state_dict())
        self._model.load_state_dict(self._best_state_dict)
        self._model.eval()

        running_loss_total = 0.0
        total_samples = 0
        predictions_list = []
        targets_list = []

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                predicted_stress = self._model(inputs)
                loss = self._criterion(predicted_stress, targets)

                current_batch_size = inputs.size(0)
                running_loss_total += loss.item() * current_batch_size
                total_samples += current_batch_size

                predictions_list.append(predicted_stress.detach().cpu())
                targets_list.append(targets.detach().cpu())

        self._model.load_state_dict(live_state)
        self._model.train()

        mse_loss = running_loss_total / total_samples
        rmse_loss = float(np.sqrt(mse_loss))
        all_predictions = torch.cat(predictions_list, dim=0)
        all_targets = torch.cat(targets_list, dim=0)

        if verbose:
            print(f"\n{'=' * 50}")
            print("EVALUATION RESULTS (Best Model Checkpoint):")
            print(f"  Total Sequences Evaluated : {total_samples}")
            print(f"  Aggregated MSE            : {mse_loss:.6e} MPa²")
            print(f"  Aggregated RMSE           : {rmse_loss:.4f} MPa")
            print(f"{'=' * 50}\n")

        return mse_loss, rmse_loss, all_predictions, all_targets

    def save(self, filename: str) -> None:
        """
        Saves model weights, best validation weights, optimizer state, and
        self-describing architectural `config` (for Jive `checkpoint.py`).
        """
        extra = {
            "epoch": self._epoch,
            "best_val": self._best_val,
            "best_state_dict": self._best_state_dict,
            "optimizer_state_dict": self._optimizer.state_dict(),
        }
        if hasattr(self._model, "save_checkpoint"):
            self._model.save_checkpoint(filename, extra=extra)
        else:
            torch.save({"model_state_dict": self._model.state_dict(), **extra}, filename)

    def load(self, filename: str) -> None:
        """Loads a saved checkpoint and restores training/optimizer states."""
        try:
            checkpoint = torch.load(filename, map_location=self.device, weights_only=True)
        except Exception:
            checkpoint = torch.load(filename, map_location=self.device, weights_only=False)

        self._epoch = checkpoint.get("epoch", 0)
        self._best_val = checkpoint.get("best_val", float("inf"))
        self._model.load_state_dict(checkpoint["model_state_dict"])
        self._best_state_dict = checkpoint.get(
            "best_state_dict", copy.deepcopy(self._model.state_dict())
        )
        if "optimizer_state_dict" in checkpoint:
            self._optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            for state in self._optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(self.device)


def train_and_save_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    weight_path: str,
    csv_path: str,
    lr: float = 1e-3,
    epochs: int = 100000,
    patience: int = 1000,
) -> Tuple[Trainer, float, int]:
    
    """Convenience helper to train a PRNN model, save its Jive checkpoint, and log losses to CSV."""

    print(f"Starting training... Destination for weights: {weight_path}")
    print(f"Hyperparameters: LR={lr}, Epochs={epochs}, Patience={patience}")
    
    if os.path.dirname(weight_path):
        os.makedirs(os.path.dirname(weight_path), exist_ok=True)
    if os.path.dirname(csv_path):
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    trainer = Trainer(model, optimizer=optimizer)

    start_time = time.time()
    trainer.train(train_loader, val_loader, epochs=epochs, patience=patience)
    total_time_sec = time.time() - start_time

    epochs_run = len(trainer.train_losses)
    time_per_epoch_sec = total_time_sec / epochs_run if epochs_run > 0 else 0.0

    trainer.save(weight_path)

    history_data = np.column_stack((trainer.train_losses, trainer.val_losses))
    header = (
        f"Hyperparameters - LR: {lr} | Patience: {patience} | Max Epochs: {epochs}\n"
        f"Total_Time_sec: {total_time_sec:.4f}\n"
        f"Epochs_run: {epochs_run}\n"
        f"Time_per_epoch_sec: {time_per_epoch_sec:.6f}\n"
        f"Train_Loss,Val_Loss"
    )
    np.savetxt(csv_path, history_data, delimiter=",", header=header, comments="# ")

    print(f"[OK] Training completed in {total_time_sec:.2f} s ({epochs_run} epochs).")
    print(f"[OK] Data saved to: {csv_path}\n")

    return trainer, total_time_sec, epochs_run


def inspect_human_readable_weights(cell: Any, num_points: Optional[int] = None) -> None:
    """
    Prints trained Encoder and Decoder weights in human-readable algebraic form,
    adapting automatically to 2D/3D dimensions and all unified layer topologies
    (Linear, Consistent/TC, Dense, Sparse, Point).
    """
    dim = getattr(cell, "tensor_components", 6)
    n_pts = num_points if num_points is not None else cell.num_material_points

    col_indices = [f"Col {j}" for j in range(1, dim + 1)]
    header = "          " + " ".join([f"{c:>9}" for c in col_indices])

    print("\n" + "=" * 78)
    print("MATRIZES DE PESOS TREINADOS DA PRNN (ÁLGEBRA LINEAR CONSTITUTIVA)")
    print("=" * 78)

    # 1. ENCODER
    if hasattr(cell.encoder, "E_raw"):
        enc_np = cell.encoder.E_raw.detach().cpu().numpy()
    else:
        enc_w = getattr(
            cell.encoder,
            "weight",
            getattr(getattr(cell.encoder, "linear", None), "weight", None),
        )
        enc_np = (
            enc_w.detach().cpu().numpy().reshape(n_pts, dim, dim)
            if enc_w is not None
            else None
        )

    if enc_np is not None:
        print(f"\n[ENCODER] Matriz E^(k): eps_micro^(k) = E^(k) @ eps_macro [{dim}x{dim}]")
        for k in range(n_pts):
            print(f"\n>> Ponto Material k = {k + 1} | Matriz E^({k + 1}) [{dim}x{dim}]:")
            print(header)
            print("-" * len(header))
            for i, row in enumerate(enc_np[k]):
                row_str = " ".join([f"{val:9.4f}" for val in row])
                print(f" Linha {i + 1} | {row_str}")

    # 2. DECODER
    print("\n" + "-" * 78)
    dec = cell.decoder
    if hasattr(dec, "volume_weights"):
        w_np = dec.volume_weights().detach().cpu().numpy().flatten()
        print(
            "[DECODER CONSISTENTE] Frações de Volume w_k (D_k = w_k * E_k^T):"
            f" {np.round(w_np, 6)}"
        )
        print(f"Soma dos pesos: {w_np.sum():.6f}")
    elif hasattr(dec, "raw_weight"):
        w_np = dec.effective_weights().detach().cpu().numpy().flatten()
        print(
            f"[DECODER POINT] Pesos Escalares por Ponto w_k (W_k = w_k * I_{dim}):"
            f" {np.round(w_np, 6)}"
        )
        print(f"Soma dos pesos: {w_np.sum():.6f}")
    elif hasattr(dec, "effective_weights"):
        eff_w = dec.effective_weights().detach().cpu().numpy()
        if eff_w.shape == (dim, n_pts):
            print(f"[DECODER SPARSE] Pesos Diagonais por Componente [{dim} x {n_pts}]:")
            for comp in range(dim):
                vals = " ".join([f"{eff_w[comp, k]:9.4f}" for k in range(n_pts)])
                print(f" Comp {comp + 1} | {vals}")
        else:
            print(f"[DECODER DENSO] Matriz W^(k) [{dim}x{dim}]:")
            for k in range(n_pts):
                print(f"\n>> Ponto Material k = {k + 1} | Matriz W^({k + 1}) [{dim}x{dim}]:")
                block = eff_w[:, k * dim : (k + 1) * dim]
                print(header)
                print("-" * len(header))
                for i, row in enumerate(block):
                    row_str = " ".join([f"{val:9.4f}" for val in row])
                    print(f" Linha {i + 1} | {row_str}")

    print("=" * 78 + "\n")


def inspect_checkpoint_structure(
    weight_path: str,
    materials: Optional[Any] = None,
    show_matrices: bool = False,
) -> dict:
    """
    Inspects the complete internal structure of a saved checkpoint file (.pth / .pt),
    displaying root keys, architectural metadata ('config'), material phases, training
    metrics, and shapes/dtypes of all tensors stored in the state_dicts.

    Args:
        weight_path: Path to the trained checkpoint file.
        materials: Optional ConstitutiveModel or MaterialFactory instance if you want
            to reconstruct the network and also print the E^(k) and W^(k) matrices.
        show_matrices: If True and `materials` is provided, invokes
            `inspect_human_readable_weights` at the end.

    Returns:
        Raw dictionary loaded from the checkpoint file.
    """
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Checkpoint file not found: {weight_path}")

    try:
        ckpt = torch.load(weight_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)

    file_size_kb = os.path.getsize(weight_path) / 1024.0
    print("\n" + "=" * 82)
    print(f"CHECKPOINT FILE STRUCTURE: {weight_path} ({file_size_kb:.2f} KB)")
    print("=" * 82)

    # 1. Root-level keys
    if isinstance(ckpt, dict):
        print("\n[1] ROOT-LEVEL KEYS:")
        for k, v in ckpt.items():
            type_name = type(v).__name__
            if isinstance(v, dict):
                detail = f"{len(v)} entries"
            elif isinstance(v, torch.Tensor):
                detail = f"Tensor {tuple(v.shape)} ({v.dtype})"
            else:
                detail = repr(v)
            print(f"  - {k:<22} : {type_name:<14} | {detail}")
    else:
        print(f"Unexpected root format: {type(ckpt)}")
        return {"raw": ckpt}

    # 2. Architectural Metadata ('config')
    print("\n[2] ARCHITECTURAL METADATA ('config'):")
    if "config" in ckpt and isinstance(ckpt["config"], dict):
        cfg = ckpt["config"]
        for k, v in cfg.items():
            if k == "phases":
                print(f"  - phases ({len(v)} phase(s)):")
                for phase in v:
                    print(f"      * {phase}")
            else:
                print(f"  - {k:<22} : {v}")
    else:
        print("  [WARNING] 'config' key missing (legacy fc1/fc2 checkpoint format).")

    # 3. Tensors inside best_state_dict / model_state_dict
    state_key = (
        "best_state_dict"
        if "best_state_dict" in ckpt and ckpt["best_state_dict"] is not None
        else ("model_state_dict" if "model_state_dict" in ckpt else None)
    )
    state_dict = ckpt[state_key] if state_key is not None else ckpt

    print(f"\n[3] STORED TENSORS ({state_key or 'root'} - {type(state_dict).__name__}):")
    total_params = 0
    for name, tensor in state_dict.items():
        if isinstance(tensor, torch.Tensor):
            n_el = tensor.numel()
            total_params += n_el
            t_min = tensor.min().item()
            t_max = tensor.max().item()
            print(
                f"  - {name:<32} | shape: {str(tuple(tensor.shape)):<14} | "
                f"{str(tensor.dtype):<13} | min={t_min:+.4e}, max={t_max:+.4e}"
            )
    print(f"  >> Total scalar parameters stored: {total_params}")

    # 4. Training Metrics and Optimizer State
    print("\n[4] TRAINING HISTORY & OPTIMIZER:")
    print(f"  - Final saved epoch       : {ckpt.get('epoch', 'N/A')}")
    best_val = ckpt.get("best_val", None)
    if isinstance(best_val, (int, float)):
        print(f"  - Best validation loss    : {best_val:.6e}")
    else:
        print(f"  - Best validation loss    : {best_val}")
    print(f"  - Optimizer state saved   : {'Yes' if 'optimizer_state_dict' in ckpt else 'No'}")
    print("=" * 82 + "\n")

    # 5. Optional reconstruction + human-readable weight matrices
    if show_matrices and materials is not None:
        from .checkpoint import load_model

        model = load_model(weight_path, material_factory=materials)
        inspect_human_readable_weights(model.cell)

    return ckpt