"""Frozen Qwen3-VL image features, mean-pooled per surface block.

Each RGB frame is resized to IMAGE_WIDTH x IMAGE_HEIGHT (the VSI-Bench video resolution) and encoded by
the vision encoder of the Qwen3-VL model that will be fine-tuned. Its output tokens (`pooler_output`, the
embeddings the language model receives for an image) cover 32 x 32 pixel patches in row-major order:
token `row * GRID_W + col` covers pixels [32 row, 32 row + 32) x [32 col, 32 col + 32).

Every valid depth pixel is back-projected to 3-D; if it lies in a surface block, the feature of the
image patch containing that pixel is added to the block. Depth and RGB cover the same field of view,
so depth pixel (u, v) maps to image position ((u + 0.5) * IMAGE_WIDTH / 256, (v + 0.5) * IMAGE_HEIGHT / 192).
A block's feature is the mean over all its depth pixels in all frames (patches weighted by how many of
the block's pixels they contain).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .geometry.backprojection import depth_to_points

IMAGE_WIDTH, IMAGE_HEIGHT = 640, 480
PATCH = 32  # pixels per output token side (16-pixel ViT patches, 2 x 2 merged)
GRID_W, GRID_H = IMAGE_WIDTH // PATCH, IMAGE_HEIGHT // PATCH


class VisionEncoder:
    """The frozen vision encoder (incl. merger) of a Qwen3-VL checkpoint."""

    def __init__(self, model_name: str, device: str):
        from transformers import AutoImageProcessor, Qwen3VLForConditionalGeneration
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, dtype=torch.bfloat16)
        self.visual = model.model.visual.to(device, dtype).eval()
        del model  # only the vision encoder is needed
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.device = device
        self.dim = self.visual.config.out_hidden_size

    @torch.no_grad()
    def encode_with_deepstack(self, rgb: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """((GRID_H * GRID_W, dim), list of (GRID_H * GRID_W, dim)) float32 merger + DeepStack features."""
        image = rgb if rgb.shape[:2] == (IMAGE_HEIGHT, IMAGE_WIDTH) else cv2.resize(
            rgb, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA
        )
        n = IMAGE_WIDTH * IMAGE_HEIGHT  # fixes the size: no further resizing by the processor
        inputs = self.processor(images=[image], size={"shortest_edge": n, "longest_edge": n}, return_tensors="pt")
        grid = inputs["image_grid_thw"]
        assert grid.tolist() == [[1, GRID_H * 2, GRID_W * 2]], grid
        pixels = inputs["pixel_values"].to(self.device, self.visual.dtype)
        out = self.visual(pixels, grid_thw=grid.to(self.device), return_dict=True)
        tokens = out.pooler_output
        assert tokens.shape == (GRID_H * GRID_W, self.dim), tokens.shape
        deep = [d.float().cpu().numpy() for d in (out.deepstack_features or [])]
        for d in deep:
            assert d.shape == (GRID_H * GRID_W, self.dim), d.shape
        return tokens.float().cpu().numpy(), deep

    @torch.no_grad()
    def encode(self, rgb: np.ndarray) -> np.ndarray:
        """(GRID_H * GRID_W, dim) float32 features of one RGB uint8 image."""
        return self.encode_with_deepstack(rgb)[0]


def depth_pixel_patches(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Image-patch index of every valid depth pixel (same row-major order as `depth_to_points`)."""
    v, u = np.nonzero(mask)
    h, w = depth.shape
    col = np.floor((u + 0.5) * IMAGE_WIDTH / w / PATCH).astype(np.int64)
    row = np.floor((v + 0.5) * IMAGE_HEIGHT / h / PATCH).astype(np.int64)
    return row * GRID_W + col


def frame_block_patch_weights(frame, index: np.ndarray, origin: np.ndarray, block_size_m: float,
                              shape_blocks, min_depth: float = 0.1, max_depth: float = 4.0):
    """Sparse exact (block_idx, patch_idx, pixel_count) for one depth frame (bit-exact to depth-pixel pooling)."""
    points, mask = depth_to_points(frame.depth, frame.K_depth, frame.cam_to_world, min_depth, max_depth)
    patch = depth_pixel_patches(frame.depth, mask)
    block = np.floor((points - origin) / block_size_m).astype(np.int64)
    inside = ((block >= 0) & (block < np.array(shape_blocks))).all(1)
    token = np.full(len(points), -1, np.int64)
    token[inside] = index[tuple(block[inside].T)]
    keep = token >= 0
    if not keep.any():
        return np.zeros(0, np.int32), np.zeros(0, np.int16), np.zeros(0, np.int32)
    keys = token[keep] * (GRID_H * GRID_W) + patch[keep]
    uniq, cnt = np.unique(keys, return_counts=True)
    tok_u, pat_u = np.divmod(uniq, GRID_H * GRID_W)
    return tok_u.astype(np.int32), pat_u.astype(np.int16), cnt.astype(np.int32)


def pool_block_features(frames, encoder: VisionEncoder, surface_block: np.ndarray, origin: np.ndarray,
                        block_size_m: float, shape_blocks, min_depth: float = 0.1, max_depth: float = 4.0):
    """Mean feature (Ns, dim) of every surface block and its number of contributing depth pixels (Ns,)."""
    feats, _, counts = pool_block_features_with_deepstack(
        frames, encoder, surface_block, origin, block_size_m, shape_blocks, min_depth, max_depth, include_deepstack=False
    )
    return feats, counts


def pool_block_features_with_deepstack(frames, encoder: VisionEncoder, surface_block: np.ndarray, origin: np.ndarray,
                                       block_size_m: float, shape_blocks, min_depth: float = 0.1,
                                       max_depth: float = 4.0, include_deepstack: bool = True):
    """Mean merger feature (Ns, dim), DeepStack features (L, Ns, dim) or None, and pixel counts (Ns,)."""
    index = np.full(tuple(shape_blocks), -1, np.int64)  # block -> surface-token index
    index[tuple(surface_block.T)] = np.arange(len(surface_block))
    ns = len(surface_block)
    sums = torch.zeros(ns, encoder.dim, dtype=torch.float64)
    deep_sums: list[torch.Tensor] | None = None
    counts = np.zeros(ns, np.int64)
    for f in frames:
        feats_np, deep_np = encoder.encode_with_deepstack(f.rgb)
        feats = torch.from_numpy(feats_np).double()
        tok_u, pat_u, cnt_u = frame_block_patch_weights(f, index, origin, block_size_m, shape_blocks,
                                                        min_depth, max_depth)
        if not len(tok_u):
            continue
        t_idx = torch.from_numpy(tok_u.astype(np.int64))
        p_idx = torch.from_numpy(pat_u.astype(np.int64))
        w = torch.from_numpy(cnt_u.astype(np.float64))[:, None]
        sums.index_add_(0, t_idx, feats[p_idx] * w)
        if include_deepstack and deep_np:
            if deep_sums is None:
                deep_sums = [torch.zeros(ns, encoder.dim, dtype=torch.float64) for _ in deep_np]
            for ds, d_np in zip(deep_sums, deep_np):
                ds.index_add_(0, t_idx, torch.from_numpy(d_np).double()[p_idx] * w)
        counts += np.bincount(tok_u, weights=cnt_u, minlength=ns).astype(np.int64)
    denom = torch.from_numpy(np.maximum(counts, 1))[:, None]
    mean = (sums / denom).float().numpy()
    deep_mean = np.stack([(ds / denom).float().numpy() for ds in deep_sums], axis=0) if deep_sums is not None else None
    return mean, deep_mean, counts
