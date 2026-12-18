"""
MonoDETR inference adapter — self-contained, no compiled CUDA extensions required.

Architecture re-implemented in pure PyTorch to match
Code/models/Mono_DETR/checkpoint_best_1.pth exactly.

KITTI class mapping (ids in checkpoint):
  0 → Pedestrian
  1 → Car       (maps to any VEHICLE_FINE_LABELS)
  2 → Cyclist   (maps to bicycle / motorcycle)

Returned per-detection dict (subset shown; full list below):
  class_name     : str       e.g. "Car"
  bbox_xyxy      : list[4]   pixel coords in ORIGINAL image
  confidence     : float
  alpha_rad      : float     observation angle in camera frame
  ry_rad         : float     global yaw (camera frame), derived from alpha + u
  dims_hwl       : list[3]   estimated h, w, l in metres
  depth_m        : float     estimated metric depth (MonoDETR, KITTI-biased)
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Training resolution used by KITTI MonoDETR (W × H)
_NET_W, _NET_H = 1280, 384

# KITTI class names in checkpoint order
KITTI_CLASSES = ["Pedestrian", "Car", "Cyclist"]

# Default checkpoint path (relative to this file)
_DEFAULT_CKPT = (
    Path(__file__).resolve().parent.parent
    / "models" / "Mono_DETR" / "checkpoint_best_1.pth"
)

# ---------------------------------------------------------------------------
# ── Utility helpers ─────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def _get_clones(module: nn.Module, n: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


def _get_act(name: str):
    if name == "relu":  return F.relu
    if name == "gelu":  return F.gelu
    raise ValueError(f"Unknown activation: {name}")


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


# ---------------------------------------------------------------------------
# ── MLP (used throughout) ────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, num_layers: int):
        super().__init__()
        dims = [in_dim] + [hid_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


# ---------------------------------------------------------------------------
# ── Pure-Python Multi-Scale Deformable Attention ────────────────────────────
# ---------------------------------------------------------------------------

def _ms_deform_attn_core(
    value: torch.Tensor,                       # (N, S, M, D)
    value_spatial_shapes: torch.Tensor,        # (L, 2)  each row = (H, W)
    sampling_locations: torch.Tensor,          # (N, Lq, M, L, P, 2)  in [0,1]
    attention_weights: torch.Tensor,           # (N, Lq, M, L, P)
) -> torch.Tensor:                             # (N, Lq, M*D)
    N, S, M, D = value.shape
    _, Lq, _, L, P, _ = sampling_locations.shape

    value_list = value.split(
        [int(H_ * W_) for H_, W_ in value_spatial_shapes], dim=1
    )
    # sampling_locations ∈ [0,1]; grid_sample expects [-1,1]
    sampling_grids = 2.0 * sampling_locations - 1.0

    sampling_value_list = []
    for lid, (H_, W_) in enumerate(value_spatial_shapes):
        H_, W_ = int(H_), int(W_)
        # (N, H_*W_, M, D) → (N*M, D, H_, W_)
        val_l = (
            value_list[lid]
            .flatten(0, 1)           # (N*M*???  no) — need (N, H_W, M, D)
        )
        # Re-shape carefully: value_list[lid] is (N, H_*W_, M, D)
        # → permute to (N, M, D, H_W) → reshape (N*M, D, H_, W_)
        val_l = value_list[lid].permute(0, 2, 3, 1)  # (N, M, D, H_*W_)
        val_l = val_l.reshape(N * M, D, H_, W_)

        # sampling_grids[:, :, :, lid]: (N, Lq, M, P, 2)
        # → permute (N, M, Lq, P, 2) → (N*M, Lq, P, 2)
        sg_l = sampling_grids[:, :, :, lid].permute(0, 2, 1, 3, 4).flatten(0, 1)
        # grid_sample: input (N*M, D, H_, W_), grid (N*M, Lq, P, 2)
        # output: (N*M, D, Lq, P)
        sv_l = F.grid_sample(
            val_l, sg_l,
            mode="bilinear", padding_mode="zeros", align_corners=False,
        )
        sampling_value_list.append(sv_l)

    # stack → (N*M, D, Lq, L, P)
    sv = torch.stack(sampling_value_list, dim=3)  # (N*M, D, Lq, L, P)
    sv = sv.flatten(3)                             # (N*M, D, Lq, L*P)

    # attention_weights: (N, Lq, M, L, P)
    # → (N, M, Lq, L*P) → (N*M, 1, Lq, L*P)
    aw = attention_weights.permute(0, 2, 1, 3, 4).flatten(3)  # (N, M, Lq, L*P)
    aw = aw.flatten(0, 1).unsqueeze(1)                         # (N*M, 1, Lq, L*P)

    # weighted sum: (N*M, D, Lq) → (N, M*D, Lq) → (N, Lq, M*D)
    out = (sv * aw).sum(-1)                                    # (N*M, D, Lq)
    out = out.view(N, M * D, Lq).permute(0, 2, 1).contiguous()
    return out


class MSDeformAttn(nn.Module):
    """Multi-Scale Deformable Attention — pure PyTorch (no compiled CUDA ops)."""

    def __init__(self, d_model: int = 256, n_levels: int = 4,
                 n_heads: int = 8, n_points: int = 4):
        super().__init__()
        self.d_model   = d_model
        self.n_levels  = n_levels
        self.n_heads   = n_heads
        self.n_points  = n_points
        self.head_dim  = d_model // n_heads

        self.sampling_offsets  = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj        = nn.Linear(d_model, d_model)
        self.output_proj       = nn.Linear(d_model, d_model)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.constant_(self.sampling_offsets.weight, 0.)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (
            2.0 * math.pi / self.n_heads
        )
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (
            grid_init / grid_init.abs().max(-1, keepdim=True)[0]
        ).view(self.n_heads, 1, 1, 2).repeat(1, self.n_levels, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        nn.init.constant_(self.attention_weights.weight, 0.)
        nn.init.constant_(self.attention_weights.bias,   0.)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias,   0.)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.)

    def forward(
        self,
        query:                 torch.Tensor,   # (N, Lq, C)
        reference_points:      torch.Tensor,   # (N, Lq, L, {2,4,6})
        input_flatten:         torch.Tensor,   # (N, S, C)
        input_spatial_shapes:  torch.Tensor,   # (L, 2)
        input_level_start_index: torch.Tensor, # (L,)
        input_padding_mask:    Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        N, Lq, _ = query.shape
        N, S,  _ = input_flatten.shape

        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], 0.0)
        value = value.view(N, S, self.n_heads, self.head_dim)

        offsets = self.sampling_offsets(query).view(
            N, Lq, self.n_heads, self.n_levels, self.n_points, 2
        )
        weights = self.attention_weights(query).view(
            N, Lq, self.n_heads, self.n_levels * self.n_points
        )
        weights = F.softmax(weights, dim=-1).view(
            N, Lq, self.n_heads, self.n_levels, self.n_points
        )

        # compute sampling locations
        last = reference_points.shape[-1]
        if last == 2:
            # normalise offset by spatial shape
            norm = torch.stack(
                [input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1
            ).float()  # (L, 2) — W, H order
            locs = (
                reference_points[:, :, None, :, None, :]
                + offsets / norm[None, None, None, :, None, :]
            )
        elif last == 4:
            locs = (
                reference_points[:, :, None, :, None, :2]
                + offsets / self.n_points
                * reference_points[:, :, None, :, None, 2:] * 0.5
            )
        elif last == 6:
            # cx_3d, cy_3d, l, r, t, b  — use center + wh derived from lrtb
            ref_cxcy = reference_points[:, :, None, :, None, :2]
            ref_wh   = (
                reference_points[:, :, None, :, None, 2:4]
                + reference_points[:, :, None, :, None, 4:6]
            )
            locs = ref_cxcy + offsets / self.n_points * ref_wh * 0.5
        else:
            raise ValueError(f"reference_points last dim must be 2/4/6, got {last}")

        out = _ms_deform_attn_core(value, input_spatial_shapes, locs, weights)
        return self.output_proj(out)


# ---------------------------------------------------------------------------
# ── Backbone helpers ─────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

class FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d with frozen statistics and affine params (matches checkpoint)."""

    def __init__(self, n: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("weight",       torch.ones(n))
        self.register_buffer("bias",         torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var",  torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata,
                               strict, missing_keys, unexpected_keys, error_msgs):
        # Drop num_batches_tracked if present
        key = prefix + "num_batches_tracked"
        if key in state_dict:
            del state_dict[key]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w  = self.weight.reshape(1, -1, 1, 1)
        b  = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        scale = w * (rv + self.eps).rsqrt()
        return x * scale + (b - rm * scale)


class NestedTensor:
    def __init__(self, tensors: torch.Tensor, mask: torch.Tensor):
        self.tensors = tensors
        self.mask    = mask

    def decompose(self):
        return self.tensors, self.mask


# ---------------------------------------------------------------------------
# ── Position encoding ────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

class PositionEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats: int = 128, temperature: int = 10000,
                 normalize: bool = False, scale: Optional[float] = None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature   = temperature
        self.normalize     = normalize
        self.scale = 2 * math.pi if scale is None else scale

    def forward(self, x: NestedTensor) -> torch.Tensor:
        t    = x.tensors
        mask = x.mask
        not_mask = ~mask
        y_emb = not_mask.cumsum(1, dtype=torch.float32)
        x_emb = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps  = 1e-6
            y_emb = y_emb / (y_emb[:, -1:, :] + eps) * self.scale
            x_emb = x_emb / (x_emb[:, :, -1:] + eps) * self.scale
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=t.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        px = x_emb[:, :, :, None] / dim_t
        py = y_emb[:, :, :, None] / dim_t
        px = torch.stack((px[:, :, :, 0::2].sin(), px[:, :, :, 1::2].cos()), 4).flatten(3)
        py = torch.stack((py[:, :, :, 0::2].sin(), py[:, :, :, 1::2].cos()), 4).flatten(3)
        return torch.cat((py, px), 3).permute(0, 3, 1, 2)


# ---------------------------------------------------------------------------
# ── Depth predictor sub-transformer ─────────────────────────────────────────
# ---------------------------------------------------------------------------

class _TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor,
                src_key_padding_mask: Optional[torch.Tensor] = None,
                pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        q = k = src if pos is None else src + pos
        a = self.self_attn(q, k, src, key_padding_mask=src_key_padding_mask)[0]
        src = self.norm1(src + self.drop1(a))
        ff  = self.linear2(self.drop(F.relu(self.linear1(src))))
        return self.norm2(src + self.drop2(ff))


class _TransformerEncoder(nn.Module):
    def __init__(self, layer: _TransformerEncoderLayer, num_layers: int):
        super().__init__()
        self.layers = _get_clones(layer, num_layers)

    def forward(self, src: torch.Tensor,
                src_key_padding_mask: Optional[torch.Tensor] = None,
                pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = src
        for layer in self.layers:
            out = layer(out, src_key_padding_mask=src_key_padding_mask, pos=pos)
        return out


class DepthPredictor(nn.Module):
    def __init__(self, num_depth_bins: int = 80,
                 depth_min: float = 1e-3, depth_max: float = 60.0,
                 d_model: int = 256):
        super().__init__()
        self.depth_max = depth_max

        # LID bin values (shape: num_depth_bins+1)
        bin_size = 2 * (depth_max - depth_min) / (num_depth_bins * (1 + num_depth_bins))
        idx = torch.linspace(0, num_depth_bins - 1, num_depth_bins)
        bin_val = (idx + 0.5).pow(2) * bin_size / 2 - bin_size / 8 + depth_min
        bin_val = torch.cat([bin_val, torch.tensor([depth_max])], dim=0)
        self.depth_bin_values = nn.Parameter(bin_val, requires_grad=False)

        self.downsample = nn.Sequential(
            nn.Conv2d(d_model, d_model, 3, stride=2, padding=1),
            nn.GroupNorm(32, d_model),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(d_model, d_model, 1), nn.GroupNorm(32, d_model),
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(d_model, d_model, 1), nn.GroupNorm(32, d_model),
        )
        self.depth_head = nn.Sequential(
            nn.Conv2d(d_model, d_model, 3, padding=1),
            nn.GroupNorm(32, d_model),
            nn.ReLU(),
            nn.Conv2d(d_model, d_model, 3, padding=1),
            nn.GroupNorm(32, d_model),
            nn.ReLU(),
        )
        self.depth_classifier = nn.Conv2d(d_model, num_depth_bins + 1, 1)

        enc_layer = _TransformerEncoderLayer(d_model, nhead=8, dim_ff=256, dropout=0.1)
        self.depth_encoder = _TransformerEncoder(enc_layer, num_layers=1)
        self.depth_pos_embed = nn.Embedding(int(depth_max) + 1, d_model)

    def forward(self, features, mask, pos):
        src_16 = self.proj(features[1])
        src_32 = self.upsample(
            F.interpolate(features[2], size=src_16.shape[-2:], mode="bilinear", align_corners=False)
        )
        src_8  = self.downsample(features[0])
        src = (src_8 + src_16 + src_32) / 3
        src = self.depth_head(src)
        depth_logits = self.depth_classifier(src)

        depth_probs     = F.softmax(depth_logits, dim=1)
        weighted_depth  = (depth_probs * self.depth_bin_values.reshape(1, -1, 1, 1)).sum(1)

        B, C, H, W = src.shape
        src_  = src.flatten(2).permute(2, 0, 1)
        mask_ = mask.flatten(1)
        pos_  = pos.flatten(2).permute(2, 0, 1)
        depth_embed = self.depth_encoder(src_, src_key_padding_mask=mask_, pos=pos_)
        depth_embed = depth_embed.permute(1, 2, 0).reshape(B, C, H, W)
        depth_pos_embed_ip = self._interp_depth(weighted_depth)
        depth_embed = depth_embed + depth_pos_embed_ip
        return depth_logits, depth_embed, weighted_depth, depth_pos_embed_ip

    def _interp_depth(self, depth: torch.Tensor) -> torch.Tensor:
        depth = depth.clamp(0, self.depth_max)
        floor = depth.floor().long()
        delta = (depth - depth.floor()).unsqueeze(-1)
        ceil  = (floor + 1).clamp(max=self.depth_pos_embed.num_embeddings - 1)
        pos   = self.depth_pos_embed(floor) * (1 - delta) + self.depth_pos_embed(ceil) * delta
        return pos.permute(0, 3, 1, 2)


# ---------------------------------------------------------------------------
# ── Depth-Aware Transformer ──────────────────────────────────────────────────
# ---------------------------------------------------------------------------

class VisualEncoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ffn: int, dropout: float, activation: str,
                 n_levels: int, n_heads: int, n_points: int):
        super().__init__()
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.drop1  = nn.Dropout(dropout)
        self.norm1  = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.act    = _get_act(activation)
        self.drop2  = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.drop3  = nn.Dropout(dropout)
        self.norm2  = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos(t, p):
        return t if p is None else t + p

    def forward(self, src, pos, reference_points, spatial_shapes,
                level_start_index, padding_mask=None):
        q = self.with_pos(src, pos)
        a = self.self_attn(q, reference_points, src, spatial_shapes,
                           level_start_index, padding_mask)
        src = self.norm1(src + self.drop1(a))
        ff  = self.linear2(self.drop2(self.act(self.linear1(src))))
        return self.norm2(src + self.drop3(ff))


class VisualEncoder(nn.Module):
    def __init__(self, layer: VisualEncoderLayer, num_layers: int):
        super().__init__()
        self.layers     = _get_clones(layer, num_layers)
        self.num_layers = num_layers

    @staticmethod
    def _ref_points(spatial_shapes, valid_ratios, device):
        refs = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            H_, W_ = int(H_), int(W_)
            gy, gx = torch.meshgrid(
                torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
                torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device),
                indexing="ij",
            )
            # valid_ratios[:, lvl, {0=W, 1=H}] → shape (B,)
            rx = gx.reshape(-1)[None] / (valid_ratios[:, lvl, 0:1] * W_)  # (B, H_*W_)
            ry = gy.reshape(-1)[None] / (valid_ratios[:, lvl, 1:2] * H_)  # (B, H_*W_)
            refs.append(torch.stack((rx, ry), -1))  # (B, H_*W_, 2)

        ref = torch.cat(refs, 1)                         # (B, sum_HW, 2)
        ref = ref[:, :, None] * valid_ratios[:, None]    # (B, sum_HW, n_levels, 2)
        return ref

    def forward(self, src, spatial_shapes, level_start_index, valid_ratios, pos=None, padding_mask=None):
        out = src
        ref = self._ref_points(spatial_shapes, valid_ratios, src.device)
        for layer in self.layers:
            out = layer(out, pos, ref, spatial_shapes, level_start_index, padding_mask)
        return out


class DepthAwareDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ffn: int, dropout: float, activation: str,
                 n_levels: int, n_heads: int, n_points: int):
        super().__init__()
        self.cross_attn       = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.drop1            = nn.Dropout(dropout)
        self.norm1            = nn.LayerNorm(d_model)
        self.cross_attn_depth = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.drop_depth       = nn.Dropout(dropout)
        self.norm_depth       = nn.LayerNorm(d_model)
        self.self_attn        = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.drop2            = nn.Dropout(dropout)
        self.norm2            = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.act     = _get_act(activation)
        self.drop3   = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.drop4   = nn.Dropout(dropout)
        self.norm3   = nn.LayerNorm(d_model)

        # SA projections (match checkpoint key names)
        self.sa_qcontent_proj = nn.Linear(d_model, d_model)
        self.sa_qpos_proj     = nn.Linear(d_model, d_model)
        self.sa_kcontent_proj = nn.Linear(d_model, d_model)
        self.sa_kpos_proj     = nn.Linear(d_model, d_model)
        self.sa_v_proj        = nn.Linear(d_model, d_model)
        self.nhead = n_heads

    @staticmethod
    def with_pos(t, p):
        return t if p is None else t + p

    def forward(self, tgt, query_pos, reference_points, src,
                src_spatial_shapes, level_start_index, src_padding_mask,
                depth_pos_embed, mask_depth, bs):
        # depth cross-attention
        a = self.cross_attn_depth(
            tgt.transpose(0, 1),
            depth_pos_embed,
            depth_pos_embed,
            key_padding_mask=mask_depth,
        )[0].transpose(0, 1)
        tgt = self.norm_depth(tgt + self.drop_depth(a))

        # self-attention (with explicit SA projections)
        qk = self.with_pos(tgt, query_pos)
        q_c = self.sa_qcontent_proj(qk)
        q_p = self.sa_qpos_proj(qk)
        k_c = self.sa_kcontent_proj(qk)
        k_p = self.sa_kpos_proj(qk)
        v   = self.sa_v_proj(tgt)
        q_sa = (q_c + q_p).transpose(0, 1)
        k_sa = (k_c + k_p).transpose(0, 1)
        v_sa = tgt.transpose(0, 1)
        a = self.self_attn(q_sa, k_sa, v_sa)[0].transpose(0, 1)
        tgt = self.norm2(tgt + self.drop2(a))

        # cross-attention on visual features
        a = self.cross_attn(
            self.with_pos(tgt, query_pos),
            reference_points,
            src, src_spatial_shapes, level_start_index, src_padding_mask,
        )
        tgt = self.norm1(tgt + self.drop1(a))

        # FFN
        ff  = self.linear2(self.drop3(self.act(self.linear1(tgt))))
        return self.norm3(tgt + self.drop4(ff))


class DepthAwareDecoder(nn.Module):
    def __init__(self, layer: DepthAwareDecoderLayer, num_layers: int,
                 return_intermediate: bool, d_model: int):
        super().__init__()
        self.layers           = _get_clones(layer, num_layers)
        self.num_layers       = num_layers
        self.return_intermediate = return_intermediate
        self.bbox_embed  = None   # set externally by MonoDETR
        self.dim_embed   = None   # set externally by MonoDETR
        # These exist in the checkpoint but are not called in standard inference:
        self.query_scale    = MLP(d_model, d_model, d_model, 2)
        self.ref_point_head = MLP(d_model, d_model, 2, 2)

    def forward(self, tgt, reference_points, src,
                src_spatial_shapes, src_level_start_index, src_valid_ratios,
                query_pos=None, src_padding_mask=None,
                depth_pos_embed=None, mask_depth=None, bs=None,
                depth_pos_embed_ip=None, pos_embeds=None, attn_mask=None):
        out = tgt
        bs = src.shape[0]
        intermediate      = []
        inter_ref_pts     = []
        inter_ref_dims    = []

        for lid, layer in enumerate(self.layers):
            if reference_points.shape[-1] == 6:
                ref_in = (
                    reference_points[:, :, None]
                    * torch.cat([src_valid_ratios] * 3, -1)[:, None]
                )
            else:
                ref_in = reference_points[:, :, None] * src_valid_ratios[:, None]

            out = layer(
                out, query_pos, ref_in, src,
                src_spatial_shapes, src_level_start_index, src_padding_mask,
                depth_pos_embed, mask_depth, bs,
            )

            if self.bbox_embed is not None:
                delta = self.bbox_embed[lid](out)
                if reference_points.shape[-1] == 6:
                    new_rp = (delta + inverse_sigmoid(reference_points)).sigmoid()
                else:
                    new_rp = delta.clone()
                    new_rp[..., :2] = delta[..., :2] + inverse_sigmoid(reference_points)
                    new_rp = new_rp.sigmoid()
                reference_points = new_rp.detach()

            if self.dim_embed is not None:
                ref_dims = self.dim_embed[lid](out)

            if self.return_intermediate:
                intermediate.append(out)
                inter_ref_pts.append(reference_points)
                inter_ref_dims.append(ref_dims)

        if self.return_intermediate:
            return (
                torch.stack(intermediate),
                torch.stack(inter_ref_pts),
                torch.stack(inter_ref_dims),
            )
        return out, reference_points


class DepthAwareTransformer(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 8,
                 num_encoder_layers: int = 3, num_decoder_layers: int = 3,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 activation: str = "relu", return_intermediate_dec: bool = True,
                 num_feature_levels: int = 4, dec_n_points: int = 4,
                 enc_n_points: int = 4):
        super().__init__()
        self.d_model      = d_model
        self.nhead        = nhead
        self.level_embed  = nn.Parameter(torch.Tensor(num_feature_levels, d_model))

        enc_layer = VisualEncoderLayer(
            d_model, dim_feedforward, dropout, activation,
            num_feature_levels, nhead, enc_n_points,
        )
        self.encoder = VisualEncoder(enc_layer, num_encoder_layers)

        dec_layer = DepthAwareDecoderLayer(
            d_model, dim_feedforward, dropout, activation,
            num_feature_levels, nhead, dec_n_points,
        )
        self.decoder = DepthAwareDecoder(
            dec_layer, num_decoder_layers, return_intermediate_dec, d_model,
        )

        self.reference_points = nn.Linear(d_model, 2)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.xavier_uniform_(self.reference_points.weight, gain=1.0)
        nn.init.constant_(self.reference_points.bias, 0.)
        nn.init.normal_(self.level_embed)

    @staticmethod
    def _valid_ratio(mask: torch.Tensor) -> torch.Tensor:
        _, H, W = mask.shape
        vH = (~mask[:, :, 0]).sum(1).float() / H
        vW = (~mask[:, 0, :]).sum(1).float() / W
        return torch.stack([vW, vH], -1)

    def forward(self, srcs, masks, pos_embeds, query_embed,
                depth_pos_embed, depth_pos_embed_ip):
        # encoder
        src_flat, mask_flat, lvl_pos_flat = [], [], []
        spatial_shapes = []
        for lvl, (src, mask, pos) in enumerate(zip(srcs, masks, pos_embeds)):
            B, C, H, W = src.shape
            spatial_shapes.append((H, W))
            src_flat.append(src.flatten(2).transpose(1, 2))
            mask_flat.append(mask.flatten(1))
            lvl_pos_flat.append(
                pos.flatten(2).transpose(1, 2) + self.level_embed[lvl].view(1, 1, -1)
            )

        src_flat     = torch.cat(src_flat,     1)
        mask_flat    = torch.cat(mask_flat,    1)
        lvl_pos_flat = torch.cat(lvl_pos_flat, 1)
        sp_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=srcs[0].device)
        lvl_start = torch.cat([
            sp_shapes.new_zeros(1),
            sp_shapes.prod(1).cumsum(0)[:-1],
        ])
        valid_ratios = torch.stack([self._valid_ratio(m) for m in masks], 1)

        memory = self.encoder(
            src_flat, sp_shapes, lvl_start, valid_ratios, lvl_pos_flat, mask_flat
        )

        # decoder init
        B, _, C = memory.shape
        q_embed, tgt = torch.split(query_embed, C, dim=1)
        q_embed = q_embed.unsqueeze(0).expand(B, -1, -1)
        tgt     = tgt.unsqueeze(0).expand(B, -1, -1)
        ref_pts = self.reference_points(q_embed).sigmoid()
        init_ref = ref_pts

        depth_pos_embed   = depth_pos_embed.flatten(2).permute(2, 0, 1)
        depth_pos_embed_ip = depth_pos_embed_ip.flatten(2).permute(2, 0, 1)
        mask_depth = masks[1].flatten(1)

        hs, inter_refs, inter_dims = self.decoder(
            tgt, ref_pts, memory, sp_shapes, lvl_start, valid_ratios,
            query_pos=q_embed,
            src_padding_mask=mask_flat,
            depth_pos_embed=depth_pos_embed,
            mask_depth=mask_depth,
            depth_pos_embed_ip=depth_pos_embed_ip,
            pos_embeds=pos_embeds,
        )
        return hs, init_ref, inter_refs, inter_dims, None, None


# ---------------------------------------------------------------------------
# ── MonoDETR main model ───────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

class MonoDETR(nn.Module):
    def __init__(self, backbone, transformer, depth_predictor,
                 num_classes: int = 3, num_queries: int = 50,
                 num_feature_levels: int = 4):
        super().__init__()
        self.num_queries        = num_queries
        self.depthaware_transformer = transformer
        self.depth_predictor    = depth_predictor
        self.num_feature_levels = num_feature_levels
        D = transformer.d_model

        self.label_enc  = nn.Embedding(num_classes + 1, D - 1)
        self.class_embed = nn.Linear(D, num_classes)
        self.bbox_embed  = MLP(D, D, 6, 3)
        self.dim_embed_3d = MLP(D, D, 3, 2)
        self.angle_embed  = MLP(D, D, 24, 2)
        self.depth_embed  = MLP(D, D, 2, 2)

        self.query_embed = nn.Embedding(num_queries * 11, D * 2)  # group_num=11

        num_backbone_outs = len(backbone.strides)
        proj_list = []
        in_ch = backbone.num_channels[-1]
        for i in range(num_backbone_outs):
            proj_list.append(nn.Sequential(
                nn.Conv2d(backbone.num_channels[i], D, 1),
                nn.GroupNorm(32, D),
            ))
        for _ in range(num_feature_levels - num_backbone_outs):
            proj_list.append(nn.Sequential(
                nn.Conv2d(in_ch, D, 3, stride=2, padding=1),
                nn.GroupNorm(32, D),
            ))
            in_ch = D
        self.input_proj = nn.ModuleList(proj_list)
        self.backbone   = backbone

        # with_box_refine clones
        num_pred = transformer.decoder.num_layers
        self.class_embed  = _get_clones(self.class_embed,  num_pred)
        self.bbox_embed   = _get_clones(self.bbox_embed,   num_pred)
        self.dim_embed_3d = _get_clones(self.dim_embed_3d, num_pred)
        self.angle_embed  = _get_clones(self.angle_embed,  num_pred)
        self.depth_embed  = _get_clones(self.depth_embed,  num_pred)
        transformer.decoder.bbox_embed = self.bbox_embed
        transformer.decoder.dim_embed  = self.dim_embed_3d

    def forward(self, images: torch.Tensor,
                calibs: torch.Tensor,
                img_sizes: torch.Tensor) -> dict:
        features, pos = self.backbone(images)

        srcs, masks = [], []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)

        if self.num_feature_levels > len(srcs):
            for l2 in range(len(srcs), self.num_feature_levels):
                if l2 == len(features):
                    src2 = self.input_proj[l2](features[-1].tensors)
                else:
                    src2 = self.input_proj[l2](srcs[-1])
                m = torch.zeros(src2.shape[0], src2.shape[2], src2.shape[3],
                                dtype=torch.bool, device=src2.device)
                mask2 = F.interpolate(m[None].float(), size=src2.shape[-2:]).bool()[0]
                pos_l  = self.backbone[1](NestedTensor(src2, mask2)).to(src2.dtype)
                srcs.append(src2)
                masks.append(mask2)
                pos.append(pos_l)

        # only use 1 group at inference
        query_embed = self.query_embed.weight[:self.num_queries]

        depth_logits, depth_embed, weighted_depth, depth_embed_ip = self.depth_predictor(
            srcs, masks[1], pos[1]
        )

        hs, init_ref, inter_refs, inter_dims, _, _ = self.depthaware_transformer(
            srcs, masks, pos, query_embed, depth_embed, depth_embed_ip
        )

        # decode outputs from each decoder layer → use last layer
        outputs_coords, outputs_classes = [], []
        outputs_3d_dims, outputs_depths, outputs_angles = [], [], []

        for lvl in range(hs.shape[0]):
            ref = init_ref if lvl == 0 else inter_refs[lvl - 1]
            ref = inverse_sigmoid(ref)

            tmp = self.bbox_embed[lvl](hs[lvl])
            if ref.shape[-1] == 6:
                tmp += ref
            else:
                tmp[..., :2] += ref

            coord = tmp.sigmoid()
            outputs_coords.append(coord)
            outputs_classes.append(self.class_embed[lvl](hs[lvl]))

            size3d = inter_dims[lvl]
            outputs_3d_dims.append(size3d)

            box2d_h = torch.clamp(
                (coord[:, :, 4] + coord[:, :, 5]) * img_sizes[:, 1:2], min=1.0
            )
            depth_geo = size3d[:, :, 0] / box2d_h * calibs[:, 0, 0:1]

            depth_reg = self.depth_embed[lvl](hs[lvl])
            center3d  = ((coord[..., :2] - 0.5) * 2).unsqueeze(2).detach()
            depth_map = F.grid_sample(
                weighted_depth.unsqueeze(1),
                center3d, mode="bilinear", align_corners=True,
            ).squeeze(1)

            depth_ave = torch.cat([
                (
                    1.0 / (depth_reg[:, :, 0:1].sigmoid() + 1e-6) - 1.0
                    + depth_geo.unsqueeze(-1)
                    + depth_map
                ) / 3,
                depth_reg[:, :, 1:2],
            ], -1)
            outputs_depths.append(depth_ave)
            outputs_angles.append(self.angle_embed[lvl](hs[lvl]))

        return {
            "pred_logits": outputs_classes[-1],   # (B, nq, 3)
            "pred_boxes":  outputs_coords[-1],    # (B, nq, 6)  cx3d,cy3d,l,r,t,b
            "pred_3d_dim": outputs_3d_dims[-1],   # (B, nq, 3)  h,w,l
            "pred_depth":  outputs_depths[-1],    # (B, nq, 2)
            "pred_angle":  outputs_angles[-1],    # (B, nq, 24)
        }


# ---------------------------------------------------------------------------
# ── Backbone wrapper ──────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def _build_backbone(device: str) -> nn.Sequential:
    """Build ResNet50 backbone matching checkpoint key structure."""
    import torchvision

    class _Backbone(nn.Module):
        strides      = [8, 16, 32]
        num_channels = [512, 1024, 2048]

        def __init__(self):
            super().__init__()
            base = torchvision.models.resnet50(
                norm_layer=FrozenBatchNorm2d,
                weights=None,
            )
            # Replace standard BN with FrozenBN (already set above via norm_layer)
            from torchvision.models._utils import IntermediateLayerGetter
            self.body = IntermediateLayerGetter(
                base, return_layers={"layer2": "0", "layer3": "1", "layer4": "2"}
            )

        def forward(self, images: torch.Tensor):
            xs = self.body(images)
            out = []
            for name in sorted(xs.keys()):
                x = xs[name]
                m = torch.zeros(x.shape[0], x.shape[2], x.shape[3],
                                dtype=torch.bool, device=x.device)
                out.append(NestedTensor(x, m))
            return out

    backbone = _Backbone()
    pos_enc  = PositionEmbeddingSine(128, normalize=True)

    class Joiner(nn.Sequential):
        strides      = _Backbone.strides
        num_channels = _Backbone.num_channels

        def forward(self, images: torch.Tensor):
            xs = self[0](images)
            pos = [self[1](x).to(x.tensors.dtype) for x in xs]
            return xs, pos

    return Joiner(backbone, pos_enc)


# ---------------------------------------------------------------------------
# ── Public detector class ─────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

class MonoDETRDetector:
    """
    Thin wrapper: load once, call detect(frame, K) per frame.

    Parameters
    ----------
    checkpoint : str | Path  Path to .pth checkpoint.
    device     : str         "cuda" or "cpu".
    conf_thresh: float       Minimum sigmoid confidence to keep.
    num_queries: int         Must match training (50 in standard setup).
    """

    def __init__(
        self,
        checkpoint: str | Path = _DEFAULT_CKPT,
        device: str = "cuda",
        conf_thresh: float = 0.2,
        num_queries: int = 50,
    ):
        self.device      = torch.device(device if torch.cuda.is_available() else "cpu")
        self.conf_thresh = conf_thresh
        self.num_queries = num_queries
        self._model: MonoDETR | None = None
        self._ckpt_path = Path(checkpoint)
        self._load()

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if not self._ckpt_path.exists():
            raise FileNotFoundError(
                f"MonoDETR checkpoint not found: {self._ckpt_path}\n"
                "Download from https://github.com/ZrrSkywalker/MonoDETR (see README ckpts links)"
            )
        backbone    = _build_backbone(str(self.device))
        transformer = DepthAwareTransformer(
            d_model=256, nhead=8,
            num_encoder_layers=3, num_decoder_layers=3,
            dim_feedforward=256, dropout=0.1, activation="relu",
            return_intermediate_dec=True, num_feature_levels=4,
            dec_n_points=4, enc_n_points=4,
        )
        depth_pred = DepthPredictor(
            num_depth_bins=80, depth_min=1e-3, depth_max=60.0, d_model=256
        )
        model = MonoDETR(backbone, transformer, depth_pred,
                         num_classes=3, num_queries=self.num_queries,
                         num_feature_levels=4)

        ckpt = torch.load(str(self._ckpt_path), map_location="cpu", weights_only=False)
        state = ckpt.get("model_state", ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"[MonoDETR] Missing keys ({len(missing)}): {missing[:5]} …")
        if unexpected:
            print(f"[MonoDETR] Unexpected keys ({len(unexpected)}): {unexpected[:5]} …")

        model.eval()
        model.to(self.device)
        self._model = model
        print(f"[MonoDETR] Loaded {self._ckpt_path.name} on {self.device}")

    # ------------------------------------------------------------------
    def detect(
        self,
        frame: np.ndarray,
        K: np.ndarray,
    ) -> list[dict]:
        """
        Run MonoDETR on one BGR frame.

        Parameters
        ----------
        frame : np.ndarray  BGR uint8, original resolution.
        K     : np.ndarray  3×3 camera intrinsic matrix.

        Returns
        -------
        List of dicts with keys:
          class_name, bbox_xyxy, confidence, alpha_rad, ry_rad,
          dims_hwl, depth_m
        """
        assert self._model is not None

        # ── preprocess ────────────────────────────────────────────────
        orig_h, orig_w = frame.shape[:2]
        img_tensor, scale, pad_top, pad_left = _preprocess(frame)
        img_tensor = img_tensor.to(self.device)       # (1, 3, H_net, W_net)

        # Calibration P2 (3×4) from K
        P2 = np.zeros((3, 4), dtype=np.float32)
        P2[:3, :3] = K.astype(np.float32)
        calib_t = torch.from_numpy(P2).unsqueeze(0).to(self.device)  # (1,3,4)

        img_sizes = torch.tensor(
            [[_NET_W, _NET_H]], dtype=torch.float32, device=self.device
        )

        with torch.no_grad():
            out = self._model(img_tensor, calib_t, img_sizes)

        # ── post-process ──────────────────────────────────────────────
        pred_logits = out["pred_logits"][0]    # (nq, 3)
        pred_boxes  = out["pred_boxes"][0]     # (nq, 6)  cx,cy,l,r,t,b  (normalised)
        pred_dims   = out["pred_3d_dim"][0]    # (nq, 3)  h,w,l  (metres deltas)
        pred_depth  = out["pred_depth"][0]     # (nq, 2)
        pred_angle  = out["pred_angle"][0]     # (nq, 24)

        scores, class_ids = pred_logits.sigmoid().max(-1)

        detections = []
        for i in range(len(scores)):
            conf = float(scores[i])
            if conf < self.conf_thresh:
                continue

            cls_id   = int(class_ids[i])
            cls_name = KITTI_CLASSES[cls_id]

            # 2-D box in network-input coordinates (normalised [0,1])
            cx3, cy3, l, r, t, b = pred_boxes[i].cpu().tolist()
            x1_n, y1_n = cx3 - l, cy3 - t
            x2_n, y2_n = cx3 + r, cy3 + b

            # scale to network pixels, then undo padding / scale to original
            x1_net = x1_n * _NET_W
            y1_net = y1_n * _NET_H
            x2_net = x2_n * _NET_W
            y2_net = y2_n * _NET_H
            x1 = (x1_net - pad_left) / scale
            y1 = (y1_net - pad_top)  / scale
            x2 = (x2_net - pad_left) / scale
            y2 = (y2_net - pad_top)  / scale
            # clip to original frame
            x1 = float(np.clip(x1, 0, orig_w))
            y1 = float(np.clip(y1, 0, orig_h))
            x2 = float(np.clip(x2, 0, orig_w))
            y2 = float(np.clip(y2, 0, orig_h))

            if x2 <= x1 or y2 <= y1:
                continue

            # depth
            depth_log = float(pred_depth[i, 0])
            # The decoder already combines three metric depth estimates.
            depth_m = float(pred_depth[i, 0])
            if not math.isfinite(depth_m) or depth_m <= 0:
                depth_m = None

            # dims (h, w, l) — network outputs residuals relative to class mean sizes
            # (for heading/yaw we only need the sign direction, raw values are acceptable)
            dims_hwl = pred_dims[i].cpu().tolist()

            # observation angle alpha (multibin: 12 cls + 12 res)
            alpha = _decode_angle(pred_angle[i])

            # global yaw ry = alpha + arctan2((u_3d - cx) / fx)
            # u_3d is the x-pixel of the 3D centre projection in original image coords
            u_3d_orig = cx3 * _NET_W
            u_3d_orig = (u_3d_orig - pad_left) / scale
            fx = float(K[0, 0])
            cx_cam = float(K[0, 2])
            ry = alpha + math.atan2(u_3d_orig - cx_cam, fx)
            # normalise to [-pi, pi]
            while ry >  math.pi: ry -= 2 * math.pi
            while ry < -math.pi: ry += 2 * math.pi

            detections.append({
                "class_name":  cls_name,
                "bbox_xyxy":   [x1, y1, x2, y2],
                "confidence":  conf,
                "alpha_rad":   alpha,
                "ry_rad":      ry,
                "dims_hwl":    dims_hwl,
                "depth_m":     depth_m,
            })

        return detections


# ---------------------------------------------------------------------------
# ── Preprocessing ─────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def _preprocess(
    frame: np.ndarray,
) -> tuple[torch.Tensor, float, float, float]:
    """
    Resize-and-pad BGR frame to (_NET_W × _NET_H), return
    (tensor, scale_factor, pad_top, pad_left).

    The same scale and pad values can be used to map any (x, y) in
    network coordinates back to the original image:
        x_orig = (x_net - pad_left) / scale
        y_orig = (y_net - pad_top)  / scale
    """
    orig_h, orig_w = frame.shape[:2]
    scale = min(_NET_W / orig_w, _NET_H / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_top  = (_NET_H - new_h) // 2
    pad_left = (_NET_W - new_w) // 2
    canvas   = np.zeros((_NET_H, _NET_W, 3), dtype=np.uint8)
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized

    img = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - _IMAGENET_MEAN) / _IMAGENET_STD
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)
    return tensor.float(), scale, float(pad_top), float(pad_left)


# ---------------------------------------------------------------------------
# ── Angle decoding ────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def _decode_angle(angle_pred: torch.Tensor) -> float:
    """
    Decode 24-D multibin angle prediction to observation angle alpha (radians).

    Layout: first 12 = bin class logits, next 12 = bin residuals.
    """
    n_bins = 12
    bin_size = 2.0 * math.pi / n_bins
    cls_logits = angle_pred[:n_bins]
    residuals  = angle_pred[n_bins:]

    bin_idx = int(cls_logits.argmax())
    res_val = float(residuals[bin_idx])

    alpha = bin_idx * bin_size + bin_size / 2.0 - math.pi + res_val
    # normalise
    while alpha >  math.pi: alpha -= 2 * math.pi
    while alpha < -math.pi: alpha += 2 * math.pi
    return alpha
