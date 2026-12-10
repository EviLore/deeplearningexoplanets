"""PyTorch models, exact legacy baseline parity, multi-task loss, and calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    """Set deterministic seeds across NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class OriginalNotebookMLP(nn.Module):
    """Exact PyTorch equivalent of the original Keras Sequential architecture.

    Layers (for input_dim=12 -> 6,817 trainable + 64 BN buffer params = 6,881 total):
      Dense(32, relu) -> BatchNorm(32) -> Dense(64, relu) -> Dropout(0.2)
      -> Dense(64, relu) -> Dense(1, logit)
    """

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, 32)
        self.bn1 = nn.BatchNorm1d(32)
        self.fc2 = nn.Linear(32, 64)
        self.drop = nn.Dropout(0.2)
        self.fc3 = nn.Linear(64, 64)
        self.out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = F.relu(self.fc1(x))
        h = self.bn1(h)
        h = F.relu(self.fc2(h))
        h = self.drop(h)
        h = F.relu(self.fc3(h))
        logit = self.out(h).squeeze(-1)
        return {"hab_logit": logit}


class _ResBlock(nn.Module):
    """Pre-LayerNorm Residual Tabular block with SwiGLU-like gating and feature SE."""

    def __init__(self, d_model: int, hidden_mult: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        hidden = d_model * hidden_mult
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop2 = nn.Dropout(dropout)
        # Lightweight squeeze-and-excitation feature gate
        gate_dim = max(16, d_model // 4)
        self.gate = nn.Sequential(
            nn.Linear(d_model, gate_dim),
            nn.SiLU(),
            nn.Linear(gate_dim, d_model),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.drop1(F.silu(self.fc1(h)))
        h = self.drop2(self.fc2(h))
        h = h * self.gate(h)
        return x + h


class MultiTaskHead(nn.Module):
    """Shared multi-task prediction heads for habitability + astrophysical auxiliaries."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.hab_head = nn.Linear(d_model, 1)
        self.hab3_head = nn.Linear(d_model, 3)
        self.esi_head = nn.Linear(d_model, 1)
        self.hz_head = nn.Linear(d_model, 2)  # [habzone_opt, habzone_con]

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.norm(h)
        return {
            "hab_logit": self.hab_head(h).squeeze(-1),
            "hab3_logits": self.hab3_head(h),
            "esi_pred": torch.sigmoid(self.esi_head(h)).squeeze(-1),
            "hz_logits": self.hz_head(h),
        }


class PeriodicNumericalEmbedding(nn.Module):
    """Learnable periodic (Fourier) + linear embeddings for numerical tabular features.

    Inspired by Gorishniy et al. (NeurIPS 2022, 'On Embeddings for Numerical Features in
    Tabular Deep Learning'): maps each scalar feature x_j into smooth periodic harmonics
    [sin(2*pi*c*x), cos(2*pi*c*x), x] followed by a feature-wise linear projection + SiLU,
    enabling residual networks to resolve sharp physical intervals (e.g. Habitable Zone edges
    and the 1.6 R_earth rocky radius transition).
    """

    def __init__(self, in_features: int, n_freqs: int = 8, d_embed: int = 12, sigma: float = 0.25) -> None:
        super().__init__()
        self.in_features = in_features
        self.coeffs = nn.Parameter(torch.randn(in_features, n_freqs) * sigma)
        # Per-feature projection: (2 * n_freqs + 1) -> d_embed
        in_per_feat = 2 * n_freqs + 1
        self.proj_w = nn.Parameter(torch.empty(in_features, in_per_feat, d_embed))
        self.proj_b = nn.Parameter(torch.zeros(in_features, d_embed))
        bound = 1.0 / math.sqrt(in_per_feat)
        nn.init.uniform_(self.proj_w, -bound, bound)

    @property
    def out_features(self) -> int:
        return self.in_features * self.proj_b.shape[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, F]
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.coeffs.unsqueeze(0)  # [B, F, K]
        periodic = torch.cat([torch.sin(angles), torch.cos(angles), x.unsqueeze(-1)], dim=-1)
        # Feature-wise linear map: [B, F, 2K+1] x [F, 2K+1, D_e] -> [B, F, D_e]
        emb = torch.einsum("bfi,fid->bfd", periodic, self.proj_w) + self.proj_b.unsqueeze(0)
        return F.silu(emb).reshape(x.size(0), -1)


class TabResNet(nn.Module):
    """Physics-informed PLR-TabResNet with periodic numerical embeddings, SE gating, and multi-task heads."""

    def __init__(
        self,
        in_features: int,
        d_model: int = 128,
        n_blocks: int = 3,
        dropout: float = 0.2,
        use_periodic: bool = True,
    ) -> None:
        super().__init__()
        self.periodic = PeriodicNumericalEmbedding(in_features, n_freqs=8, d_embed=12) if use_periodic else None
        proj_in = self.periodic.out_features if self.periodic is not None else in_features
        self.input_proj = nn.Sequential(
            nn.Linear(proj_in, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.blocks = nn.ModuleList(
            [_ResBlock(d_model=d_model, hidden_mult=2, dropout=dropout) for _ in range(n_blocks)]
        )
        self.head = MultiTaskHead(d_model)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.periodic(x) if self.periodic is not None else x
        h = self.input_proj(h)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class _TransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention block for tabular feature tokens."""

    def __init__(self, d_token: int, n_heads: int = 4, ffn_mult: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_token)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_token,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_token * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token * ffn_mult, d_token),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class FTTransformer(nn.Module):
    """Feature Tokenizer + Transformer (Gorishniy et al., NeurIPS 2021) with multi-task heads.

    Each scalar astrophysical feature x_j is embedded as t_j = x_j * W_j + b_j in R^d,
    allowing self-attention to learn multiplicative physics interactions and route around
    missingness indicator tokens.
    """

    def __init__(
        self,
        in_features: int,
        d_token: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, d_token))
        self.bias = nn.Parameter(torch.empty(in_features, d_token))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        bound = 1.0 / math.sqrt(d_token)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)
        nn.init.normal_(self.cls_token, std=0.02)

        self.layers = nn.ModuleList(
            [_TransformerBlock(d_token=d_token, n_heads=n_heads, ffn_mult=2, dropout=dropout) for _ in range(n_layers)]
        )
        self.head = MultiTaskHead(d_token)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: [B, F] -> tokens: [B, F, d]
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        seq = torch.cat([cls, tokens], dim=1)
        for layer in self.layers:
            seq = layer(seq)
        return self.head(seq[:, 0])


@dataclass
class LossConfig:
    """Loss configuration supporting standard BCE, focal BCE, and multi-task supervision."""

    use_focal: bool = True
    focal_gamma: float = 1.5
    pos_weight: float = 10.0
    multitask: bool = True
    w_esi: float = 0.30
    w_hz: float = 0.25
    w_hab3: float = 0.20


class HabitabilityLoss(nn.Module):
    """Imbalance-aware focal + auxiliary astrophysical multi-task loss."""

    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def _binary_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        t = targets.float()
        if not self.cfg.use_focal:
            pw = torch.tensor(self.cfg.pos_weight, device=logits.device, dtype=logits.dtype)
            return F.binary_cross_entropy_with_logits(logits, t, pos_weight=pw)

        bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        prob = torch.sigmoid(logits)
        pt = torch.where(t > 0.5, prob, 1.0 - prob)
        focal_mod = torch.pow(torch.clamp(1.0 - pt, min=1e-6), self.cfg.focal_gamma)
        weights = torch.where(t > 0.5, self.cfg.pos_weight, 1.0)
        return (weights * focal_mod * bce).mean()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        y_hab: torch.Tensor,
        y_hab3: torch.Tensor | None = None,
        y_esi: torch.Tensor | None = None,
        y_hz: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = self._binary_loss(outputs["hab_logit"], y_hab)
        if not self.cfg.multitask:
            return loss

        if "esi_pred" in outputs and y_esi is not None and self.cfg.w_esi > 0:
            valid = torch.isfinite(y_esi)
            if valid.any():
                loss = loss + self.cfg.w_esi * F.smooth_l1_loss(
                    outputs["esi_pred"][valid], y_esi[valid].float(), beta=0.05
                )

        if "hz_logits" in outputs and y_hz is not None and self.cfg.w_hz > 0:
            pw_hz = torch.tensor([6.0, 8.0], device=outputs["hz_logits"].device, dtype=outputs["hz_logits"].dtype)
            loss = loss + self.cfg.w_hz * F.binary_cross_entropy_with_logits(
                outputs["hz_logits"], y_hz.float(), pos_weight=pw_hz
            )

        if "hab3_logits" in outputs and y_hab3 is not None and self.cfg.w_hab3 > 0:
            cls_w = torch.tensor([1.0, 12.0, 10.0], device=outputs["hab3_logits"].device)
            loss = loss + self.cfg.w_hab3 * F.cross_entropy(outputs["hab3_logits"], y_hab3.long(), weight=cls_w)

        return loss


class PlattCalibrator:
    """Post-hoc temperature + bias logistic calibration fit strictly on inner validation logits."""

    def __init__(self) -> None:
        self.scale_: float = 1.0
        self.bias_: float = 0.0

    def fit(self, val_logits: np.ndarray, val_y: np.ndarray) -> "PlattCalibrator":
        logits_t = torch.tensor(np.asarray(val_logits, dtype=np.float32))
        y_t = torch.tensor(np.asarray(val_y, dtype=np.float32))
        log_temp = nn.Parameter(torch.zeros(1))
        bias = nn.Parameter(torch.zeros(1))

        opt = torch.optim.LBFGS([log_temp, bias], lr=0.1, max_iter=60)

        def closure() -> torch.Tensor:
            opt.zero_grad()
            temp = torch.exp(torch.clamp(log_temp, -3.0, 3.0))
            scaled = logits_t / temp + bias
            loss = F.binary_cross_entropy_with_logits(scaled, y_t)
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            self.scale_ = float(1.0 / torch.exp(torch.clamp(log_temp, -3.0, 3.0)).item())
            self.bias_ = float(bias.item())
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        z = np.clip(self.scale_ * np.asarray(logits, dtype=np.float64) + self.bias_, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))
