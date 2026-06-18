"""Model definitions for the ViT vs Kernel-ViT benchmark.

Faithful, ``codpy``-free port of the architecture in
``docs/ch6/vit_standardized.py``.  The per-image Python loops in the original
kernel modules have been vectorised to batched matmuls so the whole thing runs
efficiently on a GPU (the numerics are identical).

Two variants, selected by ``build_model``:

* ``"vit"``  -- standard transformer blocks + a cosine-kernel attention head.
* ``"kvit"`` -- transformer blocks that additionally carry a kernel-FFN branch,
                plus the same cosine-kernel attention head.

The "kernel" is a differentiable cosine-similarity kernel
``k(q, k) = 1 / (2 - cos(q, k))`` followed by a temperature softmax -- a drop-in,
fully-trainable replacement for scaled dot-product attention.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
class CLSToken(nn.Module):
    """Select the classification (CLS) token: [B, N+1, E] -> [B, E]."""

    def forward(self, x):
        return x[:, 0]


def cosine_kernel(q, k):
    """Cauchy-on-cosine kernel: 1 / (2 - cos_sim). Shapes [..., n, d] -> [..., n, n]."""
    q = F.normalize(q, dim=-1)
    k = F.normalize(k, dim=-1)
    cos_sim = q @ k.transpose(-2, -1)
    return 1.0 / (2.0 - cos_sim)


# ---------------------------------------------------------------------
# Patch embedding
# ---------------------------------------------------------------------
class PatchEmbedding(nn.Module):
    def __init__(self, patch_size, img_size, in_channels, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        self.N = img_size ** 2 // patch_size ** 2
        self.proj = nn.Linear(patch_size ** 2 * in_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.positional_embedding = nn.Parameter(torch.zeros(1, self.N + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.positional_embedding, std=0.02)

    def forward(self, x):
        B, C, H, W = x.shape
        p = self.patch_size
        patches = x.view(B, C, H // p, p, W // p, p)
        patches = patches.permute(0, 2, 4, 1, 3, 5)          # [B, nH, nW, C, p, p]
        patches = patches.contiguous().view(B, self.N, p ** 2 * C)
        patches = self.proj(patches)                          # [B, N, E]
        cls = self.cls_token.expand(B, -1, -1)
        patches = torch.cat([cls, patches], dim=1)            # [B, N+1, E]
        patches = patches + self.positional_embedding
        return patches


# ---------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    """Standard scaled dot-product multi-head self-attention."""

    def __init__(self, embed_dim, num_heads, dropout, out_dim=None):
        super().__init__()
        out_dim = embed_dim if out_dim is None else out_dim
        self.num_heads = num_heads
        self.d = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, out_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.proj_out = nn.Linear(out_dim, out_dim)

    def forward(self, x):
        B, n, _ = x.shape
        q = self.q_proj(x).view(B, n, self.num_heads, self.d).permute(0, 2, 1, 3)
        k = self.k_proj(x).view(B, n, self.num_heads, self.d).permute(0, 2, 1, 3)
        v = self.v_proj(x).view(B, n, self.num_heads, self.d).permute(0, 2, 1, 3)

        scores = q @ k.transpose(-2, -1) / (self.d ** 0.5)
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = attn @ v
        out = out.transpose(1, 2).contiguous().reshape(B, n, -1)
        return self.proj_out(self.proj_drop(out))


class KernelMultiHeadAttention(nn.Module):
    """Cosine-kernel attention head (Variant A: single head over full embed dim).

    Replaces ``softmax(QK^T/sqrt(d)) @ V`` with ``softmax(k(Q,K)/tau) @ V`` where
    ``k`` is the cosine kernel.  Used as the classification head in both variants.
    """

    def __init__(self, embed_dim, num_heads, dropout, out_dim=None):
        super().__init__()
        out_dim = embed_dim if out_dim is None else out_dim
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, out_dim)
        self.tau = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, y=None):
        q = self.q_proj(x)            # [B, n, E]
        k = self.k_proj(x)            # [B, n, E]
        v = self.v_proj(x)            # [B, n, out_dim]
        K_zx = cosine_kernel(q, k)    # [B, n, n]  (batched)
        attn = F.softmax(K_zx / self.tau, dim=-1)
        return attn @ v               # [B, n, out_dim]


# ---------------------------------------------------------------------
# Feed-forward blocks
# ---------------------------------------------------------------------
class FFN(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.up_proj = nn.Linear(embed_dim, 4 * embed_dim)
        self.gelu = nn.GELU()
        self.down_proj = nn.Linear(4 * embed_dim, embed_dim)

    def forward(self, x):
        return self.down_proj(self.gelu(self.up_proj(x)))


class KernelFFN(nn.Module):
    """Kernel-attention FFN branch.

    Projects tokens to a query/key space, builds the [n, n] cosine-kernel
    attention matrix, then maps it back to the output dim with a linear layer.

    Note: the value projection acts on the *token axis* (size ``num_tokens``),
    so it must know ``num_tokens`` explicitly.  The original code hard-coded
    ``embed_dim + 1`` and only worked because ``num_tokens == embed_dim + 1`` for
    the CIFAR-10 / patch-4 setup; passing ``num_tokens`` makes it dataset-agnostic.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_tokens):
        super().__init__()
        self.q_proj = nn.Linear(input_dim, hidden_dim)
        self.k_proj = nn.Linear(input_dim, hidden_dim)
        self.v_proj = nn.Linear(num_tokens, output_dim)
        self.tau = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, y=None):
        q = self.q_proj(x)            # [B, n, hidden]
        k = self.k_proj(x)            # [B, n, hidden]
        K_zx = cosine_kernel(q, k)    # [B, n, n]
        attn = F.softmax(K_zx / self.tau, dim=-1)
        return self.v_proj(attn)      # [B, n, output_dim]


# ---------------------------------------------------------------------
# Transformer blocks
# ---------------------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout):
        super().__init__()
        self.MHA = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ffn = FFN(embed_dim)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        out = self.ln1(x)
        out = self.MHA(out) + x
        out = self.ln2(out)
        out = self.ffn(out) + out
        return out


class KernelTransformerBlock(nn.Module):
    """Transformer block with an extra parallel kernel-FFN branch."""

    def __init__(self, embed_dim, num_heads, dropout, num_tokens):
        super().__init__()
        self.MHA = KernelMultiHeadAttention(embed_dim, num_heads, dropout)
        self.kernel_ffn = KernelFFN(
            input_dim=embed_dim, hidden_dim=4 * embed_dim,
            output_dim=embed_dim, num_tokens=num_tokens,
        )
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        out = self.ln1(x)
        out = self.MHA(out) + x
        out = self.ln2(out)
        out = self.kernel_ffn(out) + out
        return out


# ---------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------
class VisionTransformer(nn.Module):
    """ViT with a cosine-kernel attention classification head.

    ``kernel_blocks=False`` -> standard transformer blocks ("vit").
    ``kernel_blocks=True``  -> kernel-FFN transformer blocks ("kvit").
    """

    def __init__(self, cfg: Config, kernel_blocks: bool):
        super().__init__()
        self.embedding = PatchEmbedding(
            cfg.patch_size, cfg.img_size, cfg.in_channels, cfg.embed_dim
        )
        if kernel_blocks:
            blocks = [
                KernelTransformerBlock(
                    cfg.embed_dim, cfg.num_heads, cfg.dropout, cfg.num_tokens
                )
                for _ in range(cfg.num_layers)
            ]
        else:
            blocks = [
                TransformerBlock(cfg.embed_dim, cfg.num_heads, cfg.dropout)
                for _ in range(cfg.num_layers)
            ]
        self.blocks = nn.Sequential(*blocks)

        # Classification head: LayerNorm -> kernel attention -> CLS token.
        if kernel_blocks:
            self.head = nn.Sequential(
                nn.LayerNorm(cfg.embed_dim),
                KernelMultiHeadAttention(
                    cfg.embed_dim, cfg.num_heads, cfg.dropout, out_dim=cfg.num_classes
                ),
                CLSToken(),
            )
        else: 
            self.head = nn.Sequential(
                nn.LayerNorm(cfg.embed_dim),
                nn.Linear(cfg.embed_dim, cfg.num_classes),
                CLSToken()
            )

    def forward(self, x):
        x = self.embedding(x)
        x = self.blocks(x)
        return self.head(x)          # [B, num_classes]


def build_model(cfg: Config, variant: str) -> VisionTransformer:
    """``variant`` is ``"vit"`` or ``"kvit"``."""
    if variant not in ("vit", "kvit"):
        raise ValueError(f"variant must be 'vit' or 'kvit', got {variant!r}")
    return VisionTransformer(cfg, kernel_blocks=(variant == "kvit"))
