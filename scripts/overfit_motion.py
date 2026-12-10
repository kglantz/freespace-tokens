"""Overfitting / training experiments for the VLA head: frozen Qwen3-VL vector (+ position) -> next pelvis step.

    image + "walk." -> frozen Qwen3-VL -> last-token hidden state (2048)
    [vector, position or goal offset] -> Head (linear or MLP) -> standardized step to the next frame

Experiments (examples at the bottom):
    overfit          memorize one walk, or one step of it, and measure how low the loss gets
    train_motions    train on many placed motions in one scene, validate on held-out motion types
    solution_space   how the optimizer moves through weight space, for several momentum values

Every run gets its own folder  outputs/overfit_motion/<date>_<time>_<experiment>_<settings>/  with
    config.json      every setting of the run
    results.json     the numbers (floors, final losses, errors in cm)
    head.pt          the trained head (+ its Model settings)
    history.pt       loss curves (and optimizer state, if logged)
    *.png            plots
VLM vectors are computed once and cached in outputs/cache/vlm_vectors/.
"""

import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from PIL import Image
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor

from plot_functionality import (plot_loss, plot_motion_rollouts, plot_optimizer_state, plot_per_step_error,
                                plot_solution_space)
from volumetric_reasoning.config import load_config, resolve_path
from volumetric_reasoning.datasets.scannetpp import ScanNetPPIphoneScene
from volumetric_reasoning.geometry.tsdf_cache import fuse_scene_cached
from volumetric_reasoning.geometry.tsdf_open3d import extract_mesh, integrate_open3d
from volumetric_reasoning.motion import load_amass
from volumetric_reasoning.motion.placement import (VoxelStates, canonicalize, estimate_floor_height,
                                                   facing_direction, search_placement)
from volumetric_reasoning.motion.smpl import JOINT_INDEX
from volumetric_reasoning.visualization.scene_motion import show_scene_motion

VLM = "Qwen/Qwen3-VL-2B-Instruct"
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
SCENE = "1ada7a0617"
CLIP = "data/motion/ACCAD/Female1Walking_c3d/B3 - walk1_poses.npz"   # B2 - walk to stand: ends with a stop
WALK_SEED = 1                                                          # placement of the single walk in the scene
PLACEMENTS = "outputs/overfit_2d_motion/placements/motions_1ada7a0617_x5.pt"   # many placed motions (old place_motions)
VAL_MOTIONS = ("turn right 45", "fast turn left 90", "walk and stop")          # each has a similar motion in training
OUT_DIR = "outputs/overfit_motion_week4"
CACHE_DIR = "outputs/cache"
PELVIS = JOINT_INDEX["pelvis"]


# ---------------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Model:
    hidden: int = 256           # hidden units of the MLP; 0 = a single linear layer
    norm: str = "fixed"         # LayerNorm on the VLM vector: "fixed" (no learnable scale/shift) | "learnable" | "none"
    siren_width: int = 64       # position="siren" only: width of the 2 sine layers that encode the position
    omega_0: float = 30.0       # position="siren" only: SIREN frequency


@dataclass(frozen=True)
class Training:
    optimizer: str = "adam"             # "adam" | "rmsprop" | "sgd" | "lbfgs" (L-BFGS runs in float64 on the CPU)
    lr: float = 1e-3                    # constant, no schedule (unused by L-BFGS: its line search picks the step)
    epochs: int = 1000                  # L-BFGS: one epoch = one L-BFGS step of up to lbfgs_iters iterations
    momentum: float | None = None       # None = optimizer default (Adam beta1 = 0.9, SGD/RMSprop 0)
    beta2: float | None = None          # squared-gradient average; None = default (Adam 0.999, RMSprop alpha 0.99)
    batch_size: int | None = None       # None = full batch (one update per epoch); L-BFGS needs full batch
    lbfgs_iters: int = 20               # L-BFGS only: iterations per epoch
    init_from: str | None = None        # start from a saved head.pt (e.g. Adam run -> L-BFGS) instead of a fresh init
    seed: int = 0
    log_optimizer: bool = False         # record the optimizer's state every epoch -> optimizer_state.png
    record_weights: bool = False        # keep all weights every epoch (used by solution_space)


def describe_model(m: Model, position: str = "") -> str:
    s = "linear" if m.hidden == 0 else f"mlp{m.hidden}"
    if position == "siren":
        s += f"-siren{m.siren_width}"
    if m.norm != "fixed":
        s += f"-norm-{m.norm}"
    return s


def describe_training(t: Training) -> str:
    s = f"lbfgs-it{t.lbfgs_iters}" if t.optimizer == "lbfgs" else f"{t.optimizer}-lr{t.lr:g}"
    if t.momentum is not None:
        s += f"-mom{t.momentum:g}"
    if t.beta2 is not None:
        s += f"-b2-{t.beta2:g}"
    if t.batch_size:
        s += f"-bs{t.batch_size}"
    return s + f"-{t.epochs}ep" + ("-init" if t.init_from else "")


# ---------------------------------------------------------------------------------------------------------------
# Runs: folders, saving, caching
# ---------------------------------------------------------------------------------------------------------------
def run_folder(*parts: str) -> Path:
    """outputs/overfit_motion/<date>_<time>_<parts joined by _>/ (empty parts are skipped)."""
    name = "_".join([datetime.now().strftime("%Y-%m-%d_%H-%M-%S"), *[p for p in parts if p]])
    folder = resolve_path(OUT_DIR) / name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"run folder: {folder}")
    return folder


def save_run(folder: Path, config: dict, results: dict, head: nn.Module, model: Model, history: dict):
    to_json = lambda o: o.item() if hasattr(o, "item") else o.tolist() if hasattr(o, "tolist") else str(o)
    (folder / "config.json").write_text(json.dumps(config, indent=2, default=to_json))
    (folder / "results.json").write_text(json.dumps(results, indent=2, default=to_json))
    torch.save({"head": head.state_dict(), "model": asdict(model)}, folder / "head.pt")
    torch.save({k: v for k, v in history.items() if k != "weights"}, folder / "history.pt")
    # to load: ckpt = torch.load(folder / "head.pt"); head = Head(pos_dim, Model(**ckpt["model"]))
    #          (.double() first if the run used L-BFGS), then head.load_state_dict(ckpt["head"])


def cached(name: str, make):
    """torch.load(outputs/cache/vlm_vectors/<name>.pt), or make() it and save it there first."""
    path = resolve_path(CACHE_DIR) / "vlm_vectors" / f"{name.replace(' ', '')}.pt"
    if path.exists():
        return torch.load(path)
    value = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(value, path)
    print(f"cached {path}")
    return value


# ---------------------------------------------------------------------------------------------------------------
# Scene, motion, images
# ---------------------------------------------------------------------------------------------------------------
@lru_cache
def load_scene(scene_id: str = SCENE):
    """TSDF voxel states (free / occupied / unknown), floor height and mesh of the scene."""
    cfg = load_config()
    cfg["dataset"]["scene_id"] = scene_id
    grid = fuse_scene_cached(cfg)
    states = VoxelStates(grid.classify(cfg["tsdf"]["weight_threshold"]), grid.origin, grid.voxel_size)
    return states, estimate_floor_height(states), grid.extract_mesh(cfg["tsdf"]["weight_threshold"])


@lru_cache
def place_walk(clip: str = CLIP, n_frames: int = 60, fps: float = 20.0, seed: int = WALK_SEED,
               visualize: bool = False) -> np.ndarray:
    """Joints (n_frames, 22, 3) of the clip's last n_frames, placed in the scene (world frame, meters)."""
    states, floor_z, mesh = load_scene()
    motion = load_amass(resolve_path(clip), resolve_path("data/motion/smplh"), fps)
    placement = search_placement(canonicalize(motion.joints[-n_frames:]), states, floor_z, seed=seed)
    assert placement is not None and placement.accepted, "no clean placement, try another seed"
    if visualize:
        print(placement.report)
        show_scene_motion(placement.joints, fps=fps, scene_mesh=mesh, max_height=floor_z + 2.0)
    return placement.joints


@lru_cache
def iphone_cameras(scene_id: str = SCENE):
    """The scan's iPhone frames and their camera-to-world poses (N, 4, 4)."""
    scene = ScanNetPPIphoneScene(resolve_path(load_config()["dataset"]["root"]), scene_id)
    return scene, np.array([scene.cam_to_world(i) for i in range(scene.num_frames)])


def nearest_photo(position: np.ndarray, facing: np.ndarray, max_angle: float = 35.0, size=(448, 336)) -> Image.Image:
    """The recorded iPhone photo whose camera stood closest to `position` while looking within max_angle of `facing`."""
    scene, poses = iphone_cameras()
    dist = np.linalg.norm(poses[:, :3, 3] - position, axis=1)
    looks = poses[:, :3, 2] / np.linalg.norm(poses[:, :3, 2], axis=1, keepdims=True)   # camera viewing directions
    d = np.array([facing[0], facing[1], 0.0]) / np.linalg.norm(facing[:2])
    dist[looks @ d < np.cos(np.radians(max_angle))] = np.inf
    i = int(np.argmin(dist))
    assert np.isfinite(dist[i]), "no camera looks in that direction, increase max_angle"
    _, rgb = next(scene.iter_rgb([i]))
    return Image.fromarray(rgb).resize(size)


@lru_cache
def colored_mesh(scene_id: str = SCENE):
    """Ray-casting scene, vertex colors and triangles of the colored room mesh (cached as a .ply)."""
    path = resolve_path(CACHE_DIR) / f"mesh_color_{scene_id}.ply"
    if path.exists():
        mesh = o3d.io.read_triangle_mesh(str(path))
    else:
        cfg = load_config()
        scene = ScanNetPPIphoneScene(resolve_path(cfg["dataset"]["root"]), scene_id)
        frames = scene.load_frames(scene.select_frames(stride=cfg["tsdf"]["frame_stride"]))
        vbg = integrate_open3d(frames, cfg["tsdf"]["voxel_size"], cfg["tsdf"]["trunc_voxels"],
                               cfg["depth"]["min_depth"], cfg["depth"]["max_depth"])
        mesh = extract_mesh(vbg, cfg["tsdf"]["weight_threshold"])
        path.parent.mkdir(parents=True, exist_ok=True)
        o3d.io.write_triangle_mesh(str(path), mesh)
    raycaster = o3d.t.geometry.RaycastingScene()
    raycaster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return raycaster, np.asarray(mesh.vertex_colors), np.asarray(mesh.triangles)


def render_eye_view(joints_t: np.ndarray, size=(448, 336), hfov_deg: float = 70.0, pitch_deg: float = 15.0) -> Image.Image:
    """The view from the person's eyes at one frame: a pinhole camera 8 cm in front of the head joint, looking where
    the hips face, tilted pitch_deg down, ray-cast into the colored room mesh (no hit = black)."""
    raycaster, colors, triangles = colored_mesh()
    forward, up = facing_direction(joints_t), np.array([0.0, 0.0, 1.0])
    pitch = np.radians(pitch_deg)
    z = np.cos(pitch) * forward - np.sin(pitch) * up                      # camera axes, OpenCV: x right, y down, z forward
    x = np.cross(forward, up)
    x /= np.linalg.norm(x)
    cam_to_world = np.eye(4)
    cam_to_world[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    cam_to_world[:3, 3] = joints_t[JOINT_INDEX["head"]] + 0.08 * forward

    w, h = size
    f = w / 2 / np.tan(np.radians(hfov_deg) / 2)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    hit = raycaster.cast_rays(o3d.t.geometry.RaycastingScene.create_rays_pinhole(K, np.linalg.inv(cam_to_world), w, h))
    ids = hit["primitive_ids"].numpy().astype(np.int64)
    uv = hit["primitive_uvs"].numpy()
    valid = ids != o3d.t.geometry.RaycastingScene.INVALID_ID
    weights = np.stack([1 - uv[..., 0] - uv[..., 1], uv[..., 0], uv[..., 1]], axis=-1)[..., None]
    rgb = (colors[triangles[np.where(valid, ids, 0)]] * weights).sum(axis=2) * valid[..., None]
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


@lru_cache
def load_vlm():
    processor = AutoProcessor.from_pretrained(VLM)
    model = AutoModelForImageTextToText.from_pretrained(VLM, dtype=torch.bfloat16).to(DEVICE).eval()
    return model, processor


@torch.no_grad()
def vlm_vector(image: Image.Image, prompt: str = "walk.") -> torch.Tensor:
    """Last-layer hidden state of the frozen VLM at the last token (where it would start answering), (2048,)."""
    model, processor = load_vlm()
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(DEVICE)
    return model(**inputs, output_hidden_states=True).hidden_states[-1][0, -1].float().cpu()


# ---------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------
def fourier_features(pos: np.ndarray, n_freqs: int = 8, min_wavelength: float = 0.1, max_wavelength: float = 8.0):
    """Position (meters) as sin/cos at n_freqs wavelengths, log-spaced from max_wavelength (~where in the room) down to
    min_wavelength (~2 steps: tells neighbouring frames apart). (N, 3) -> (N, 6 * n_freqs), all in [-1, 1]."""
    wavelengths = np.geomspace(max_wavelength, min_wavelength, n_freqs)
    angles = 2 * np.pi * pos[:, :, None] / wavelengths
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=-1).reshape(len(pos), -1)


def encode_position(pos: np.ndarray, kind: str) -> np.ndarray:
    """pos (n, 3) meters -> what the head gets as its position input."""
    if kind == "standardized":       # per axis: mean 0, std 1
        return (pos - pos.mean(0)) / (pos.std(0) + 1e-8)
    if kind == "siren":              # one scale for all axes into [-1, 1] (keeps the path's shape); encoded by the head
        centered = pos - pos.mean(0)
        return centered / (np.abs(centered).max() + 1e-8)
    if kind == "fourier":
        return fourier_features(pos)
    if kind == "one_hot":            # step i -> ID i: no position information, just "which step"
        return np.eye(len(pos))
    if kind == "fixed":              # the same (zero) input for every step: position carries nothing
        return np.zeros_like(pos)
    raise ValueError(f"unknown position encoding {kind!r}")


def walk_inputs(n_steps: int = 50, images: str = "fixed", position: str = "standardized", clip: str = CLIP,
                prompt: str = "walk.") -> dict:
    """The (frame t -> t+1) steps of one placed walk as rows for train():
        vectors (n, 2048) and position (n, pos_dim) = inputs, targets (n, 3) = standardized steps, all on DEVICE;
        steps_m (n, 3) = the true steps in meters, step_mean / step_std to convert predictions back to meters.
    images: "fixed" = nearest photo to the start, for every step | "nearest" = nearest photo per step
            | "render" = view rendered from the person's eyes per step."""
    joints = place_walk(clip)[:n_steps + 1]
    pelvis = joints[:, PELVIS]

    def make_vectors():
        if images == "fixed":
            v = vlm_vector(nearest_photo(pelvis[0], facing_direction(joints[0])), prompt)
            return v.expand(n_steps, -1).clone()
        image_at = {"nearest": lambda t: nearest_photo(pelvis[t], facing_direction(joints[t])),
                    "render": lambda t: render_eye_view(joints[t])}[images]
        return torch.stack([vlm_vector(image_at(t), prompt) for t in range(n_steps)])

    vectors = cached(f"{SCENE}_{Path(clip).stem}_seed{WALK_SEED}_{images}_{n_steps}steps_{prompt}", make_vectors)
    steps_m = pelvis[1:] - pelvis[:-1]
    mean, std = steps_m.mean(0), steps_m.std(0)
    as_tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=DEVICE)
    return dict(vectors=vectors.to(DEVICE), position=as_tensor(encode_position(pelvis[:-1], position)),
                targets=as_tensor((steps_m - mean) / std), steps_m=steps_m, step_mean=mean, step_std=std)


def report_floors(x_img: torch.Tensor, x_pos: torch.Tensor, y: torch.Tensor, norm: str) -> dict:
    """Lower bounds for the training loss, computed before training (float64):
        data floor:   rows with identical inputs but different targets can't be fit by ANY model
        linear floor: the best a single linear layer can do on these inputs (least squares, exact)
        condition:    ratio of the largest to the smallest singular value of the input matrix (how ill-conditioned)"""
    img = x_img.cpu().double()
    if norm != "none":
        img = nn.functional.layer_norm(img, img.shape[-1:])                # what the head sees (LayerNorm at init)
    X = torch.cat([img, x_pos.cpu().double(), torch.ones(len(img), 1, dtype=torch.float64)], dim=1).numpy()
    Y = y.cpu().double().numpy()
    _, group = np.unique(X, axis=0, return_inverse=True)
    group = group.ravel()
    data_floor = sum(((Y[group == g] - Y[group == g].mean(0)) ** 2).sum() for g in np.unique(group)) / Y.size
    w, *_ = np.linalg.lstsq(X, Y, rcond=None)
    s = np.linalg.svd(X, compute_uv=False)
    s = s[s > s.max() * 1e-12]
    floors = dict(rows=len(Y), distinct_inputs=int(group.max()) + 1, data_floor=float(data_floor),
                  linear_floor=float(((X @ w - Y) ** 2).mean()), condition_number=float(s.max() / s.min()))
    print("floors: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in floors.items()))
    return floors


# ---------------------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------------------
class SineLayer(nn.Module):
    """SIREN layer (Sitzmann et al. 2020): sin(omega_0 * (W x + b)), with SIREN's init (inputs ~[-1, 1])."""

    def __init__(self, in_dim: int, out_dim: int, omega_0: float = 30.0, first: bool = False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_dim, out_dim)
        bound = 1 / in_dim if first else np.sqrt(6 / in_dim) / omega_0
        nn.init.uniform_(self.linear.weight, -bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class Head(nn.Module):
    """[VLM vector (2048), position input (pos_dim)] -> standardized step (3).
    The output layer starts near zero (= predicting the mean step), so the loss at init is ~1."""

    def __init__(self, pos_dim: int, model: Model = Model(), siren: bool = False, dim: int = 2048, out_dim: int = 3):
        super().__init__()
        self.norm = (nn.LayerNorm(dim, elementwise_affine=False) if model.norm == "fixed" else
                     nn.LayerNorm(dim) if model.norm == "learnable" else nn.Identity())
        self.pos_enc = (nn.Sequential(SineLayer(pos_dim, model.siren_width, model.omega_0, first=True),
                                      SineLayer(model.siren_width, model.siren_width, model.omega_0))
                        if siren else nn.Identity())
        in_dim = dim + (model.siren_width if siren else pos_dim)
        self.fc = (nn.Sequential(nn.Linear(in_dim, model.hidden), nn.GELU(), nn.Linear(model.hidden, out_dim))
                   if model.hidden else nn.Linear(in_dim, out_dim))
        last = self.fc[-1] if model.hidden else self.fc
        nn.init.zeros_(last.bias)
        last.weight.data *= 0.01

    def forward(self, vlm, pos):
        return self.fc(torch.cat([self.norm(vlm), self.pos_enc(pos)], dim=-1))


@torch.no_grad()
def predict(head: nn.Module, x_img: torch.Tensor, x_pos: torch.Tensor) -> torch.Tensor:
    """head(x) on whatever device/dtype the head is on (L-BFGS leaves it float64 on CPU); returns float32 on CPU."""
    p = next(head.parameters())
    return head(x_img.to(p.device).to(p.dtype), x_pos.to(p.device).to(p.dtype)).float().cpu()


# ---------------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------------
def make_optimizer(params, t: Training) -> torch.optim.Optimizer:
    if t.optimizer == "adam":
        b1 = 0.9 if t.momentum is None else t.momentum
        b2 = 0.999 if t.beta2 is None else t.beta2
        return torch.optim.Adam(params, lr=t.lr, betas=(b1, b2))
    if t.optimizer == "rmsprop":
        return torch.optim.RMSprop(params, lr=t.lr, alpha=0.99 if t.beta2 is None else t.beta2,
                                   momentum=t.momentum or 0.0)
    if t.optimizer == "sgd":
        return torch.optim.SGD(params, lr=t.lr, momentum=t.momentum or 0.0)
    if t.optimizer == "lbfgs":
        # lr=1 lets the line search choose the step; tolerances off on purpose (they set an artificial floor ~1e-13)
        return torch.optim.LBFGS(params, lr=1, max_iter=t.lbfgs_iters, history_size=100,
                                 line_search_fn="strong_wolfe", tolerance_grad=0.0, tolerance_change=0.0)
    raise ValueError(f"unknown optimizer {t.optimizer!r}")


@torch.no_grad()
def log_optimizer_state(log: dict, head: nn.Module, opt: torch.optim.Optimizer, before: list):
    """Append the optimizer's state after one step (Adam, RMSprop, SGD; for L-BFGS only g, update, cos):
        gradient |g|     norm of the gradient over all weights
        momentum |m|     norm of the momentum buffer (= g when there is no momentum)
        sqrt(v)          norm of the running RMS that divides the step (NaN for SGD)
        update |dw|      norm of the weight change of this step
        cos(g_t, g_t-1)  gradient direction vs. the previous one: +1 same, -1 reversed (= jumped past the minimum)
        g[i], m[i]       gradient and momentum of 3 single output-layer weights"""
    params = list(head.parameters())
    norm = lambda ts: torch.sqrt(sum((t.float() ** 2).sum() for t in ts)).item()
    def momentum(p):  # Adam: exp_avg, SGD/RMSprop: momentum_buffer (None without momentum -> the gradient itself)
        m = opt.state[p].get("exp_avg", opt.state[p].get("momentum_buffer"))
        return p.grad if m is None else m

    sq_avg = lambda p: opt.state[p].get("exp_avg_sq", opt.state[p].get("square_avg"))   # None for SGD

    g = torch.cat([p.grad.flatten() for p in params]).float()
    prev = log.pop("_prev_g", None)
    rows = {"gradient |g|": g.norm().item(),
            "momentum |m|": norm(momentum(p) for p in params),
            "sqrt(v)": norm(sq_avg(p).sqrt() for p in params) if sq_avg(params[0]) is not None else float("nan"),
            "update |dw|": norm(p - b for p, b in zip(params, before)),
            "cos(g_t, g_t-1)": float("nan") if prev is None else nn.functional.cosine_similarity(g, prev, dim=0).item()}
    last = head.fc[-1] if isinstance(head.fc, nn.Sequential) else head.fc
    for i in range(3):
        rows[f"g[{i}]"] = last.weight.grad[i, 0].item()
        rows[f"m[{i}]"] = momentum(last.weight)[i, 0].item()
    for k, v in rows.items():
        log.setdefault(k, []).append(v)
    log["_prev_g"] = g.clone()


def train(x_img, x_pos, y, model: Model = Model(), t: Training = Training(), siren: bool = False,
          train_mask=None, val_mask=None):
    """Train a fresh Head on the rows in train_mask (None = all), MSE loss, constant lr.
    After every epoch: full train (and val) loss with the same weights. Inputs can be on any device: they are moved
    to DEVICE (float32), or to the CPU in float64 for L-BFGS (its curvature estimates need the extra digits).
    Returns (head, history): history["train loss"], ["val loss"], ["optimizer"], ["weights"], ["loss at init"], ..."""
    lbfgs = t.optimizer == "lbfgs"
    assert not (lbfgs and t.batch_size), "L-BFGS needs full batch (batch_size=None)"
    device, dtype = ("cpu", torch.float64) if lbfgs else (DEVICE, torch.float32)
    x_img, x_pos, y = (a.to(device).to(dtype) for a in (x_img, x_pos, y))
    tr = torch.ones(len(y), dtype=torch.bool) if train_mask is None else train_mask
    tr = tr.to(device)
    val_mask = None if val_mask is None else val_mask.to(device)
    train_idx = tr.nonzero().squeeze(1)

    torch.manual_seed(t.seed)
    head = Head(x_pos.shape[1], model, siren).to(device).to(dtype)
    if t.init_from:
        head.load_state_dict(torch.load(resolve_path(t.init_from), map_location="cpu")["head"])   # casts to dtype
        print(f"initialized from {t.init_from}")
    opt = make_optimizer(head.parameters(), t)
    loss_fn = nn.MSELoss()
    hist = {"train loss": [], "val loss": [], "optimizer": {}, "weights": []}

    with torch.no_grad():
        hist["loss at init"] = loss_fn(head(x_img, x_pos)[tr], y[tr]).item()
        hist["expected at init"] = (y[tr] ** 2).mean().item()     # output ~0 at init -> loss = mean of targets^2
    print(f"loss at init {hist['loss at init']:.4e}, expected {hist['expected at init']:.4e}")
    if t.record_weights:
        hist["weights"].append(nn.utils.parameters_to_vector(head.parameters()).detach().cpu())

    def closure(rows=train_idx):
        opt.zero_grad()
        loss = loss_fn(head(x_img[rows], x_pos[rows]), y[rows])
        loss.backward()
        return loss

    for epoch in range(t.epochs):
        before = [p.detach().clone() for p in head.parameters()] if t.log_optimizer else None
        if lbfgs:
            opt.step(closure)                                       # up to lbfgs_iters iterations on all train rows
        else:
            order = train_idx[torch.randperm(len(train_idx), device=device)]
            for batch in order.split(t.batch_size or len(order)):
                if t.log_optimizer:
                    before = [p.detach().clone() for p in head.parameters()]
                closure(batch)
                opt.step()
        if t.log_optimizer:
            log_optimizer_state(hist["optimizer"], head, opt, before)

        with torch.no_grad():
            pred = head(x_img, x_pos)
            hist["train loss"].append(loss_fn(pred[tr], y[tr]).item())
            if val_mask is not None:
                hist["val loss"].append(loss_fn(pred[val_mask], y[val_mask]).item())
            if t.record_weights:
                hist["weights"].append(nn.utils.parameters_to_vector(head.parameters()).cpu())
        if epoch % max(1, t.epochs // 10) == 0 or epoch == t.epochs - 1:
            val = f"  val {hist['val loss'][-1]:.4e}" if val_mask is not None else ""
            print(f"epoch {epoch}: train {hist['train loss'][-1]:.4e}{val}")

    hist["optimizer"].pop("_prev_g", None)
    return head, hist


# ---------------------------------------------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------------------------------------------
def overfit(n_steps: int = 50, only_step: int | None = None, images: str = "fixed", position: str = "standardized",
            model: Model = Model(), training: Training = Training(), clip: str = CLIP, prompt: str = "walk.",
            tag: str = ""):
    """Memorize one walk (or one step of it) and measure how low the loss gets.

    n_steps:   (frame t -> t+1) steps of the walk to use (at most 59)
    only_step: train on this single step only (the "overfit one frame" check); None = all n_steps
    images:    "fixed" | "nearest" | "render"   (see walk_inputs)
    position:  "standardized" | "fourier" | "siren" | "one_hot" | "fixed"   (see encode_position)
    """
    d = walk_inputs(n_steps, images, position, clip, prompt)
    rows = slice(None) if only_step is None else slice(only_step, only_step + 1)
    x_img, x_pos, y, steps_m = d["vectors"][rows], d["position"][rows], d["targets"][rows], d["steps_m"][rows]
    print(f"rows: {len(y)}, distinct images: {torch.unique(x_img, dim=0).shape[0]}")

    what = f"step{only_step}" if only_step is not None else f"{n_steps}steps"
    folder = run_folder("overfit", what, f"img-{images}", f"pos-{position}", describe_model(model, position),
                        describe_training(training), tag)
    floors = report_floors(x_img, x_pos, y, model.norm)
    head, hist = train(x_img, x_pos, y, model, training, siren=position == "siren")

    pred_m = predict(head, x_img, x_pos).numpy() * d["step_std"] + d["step_mean"]   # back to meters
    err_cm = np.linalg.norm(pred_m - steps_m, axis=1) * 100
    print(f"step error: mean {err_cm.mean():.3e} cm, max {err_cm.max():.3e} cm (step {err_cm.argmax()})")

    title = f"overfit {what}, img {images}, pos {position}, {describe_model(model, position)}, {describe_training(training)}"
    config = dict(experiment="overfit", n_steps=n_steps, only_step=only_step, images=images, position=position,
                  clip=clip, prompt=prompt, scene=SCENE, walk_seed=WALK_SEED, model=asdict(model), training=asdict(training))
    results = dict(floors=floors, loss_at_init=hist["loss at init"], expected_at_init=hist["expected at init"],
                   final_train_loss=hist["train loss"][-1], best_train_loss=min(hist["train loss"]),
                   step_error_cm=dict(mean=err_cm.mean(), max=err_cm.max(), worst_step=int(err_cm.argmax())))
    save_run(folder, config, results, head, model, hist)

    refs = {"data floor": floors["data_floor"], "linear floor (lstsq)": floors["linear_floor"]}
    plot_loss(hist, folder / "loss.png", title, refs)
    plot_per_step_error(pred_m, steps_m, folder / "per_step_error.png", title)
    if training.log_optimizer:
        plot_optimizer_state(hist["optimizer"], folder / "optimizer_state.png", title)
    return head, hist, folder


def train_motions(images: str = "same", model: Model = Model(), training: Training = Training(epochs=5000),
                  val_motions=VAL_MOTIONS, val_on_train: bool = False, random_inputs: bool = False, tag: str = ""):
    """Train one head on many placed motions in one scene, validate on held-out motion TYPES.

        [VLM vector, goal offset (target - current pelvis)] -> standardized step to the next frame

    The placed motions come from PLACEMENTS (14 motion types x up to 5 placements, 50 frames each, world frame);
    target = the motion's last pelvis position. Goal offset and step are standardized with TRAINING statistics only.
    images:        "same" = one image for every motion (can't act as a path ID) | "start" = nearest photo to each start
    val_on_train:  sanity check: val rows = train rows -> both curves must be identical (else the val code is wrong)
    random_inputs: sanity check: inputs replaced by noise -> val can't beat predicting the mean step
    """
    placed = torch.load(resolve_path(PLACEMENTS), weights_only=False)
    assert len({len(m["pelvis"]) for m in placed}) == 1, "all placed motions need the same number of frames"
    is_val = np.array([m["name"] in val_motions for m in placed])
    print(f"{len(placed)} placed motions: train {(~is_val).sum()}, val {is_val.sum()} ({', '.join(val_motions)})")

    def make_vectors():
        photo = lambda m: vlm_vector(nearest_photo(m["pelvis"][0], facing_direction(m["joints"][0])))
        if images == "same":
            return photo(placed[0]).expand(len(placed), -1).clone()
        return torch.stack([photo(m) for m in placed])

    vectors = cached(f"{SCENE}_motions{len(placed)}_{images}", make_vectors)

    # all (frame t -> t+1) steps of all placed motions as one table; row = (motion i, frame t)
    pelvis = torch.tensor(np.stack([m["pelvis"] for m in placed]), dtype=torch.float32)   # (M, T, 3) meters
    M, T = pelvis.shape[:2]
    goal = (pelvis[:, -1:] - pelvis[:, :-1]).reshape(-1, 3)
    step = (pelvis[:, 1:] - pelvis[:, :-1]).reshape(-1, 3)
    motion = torch.arange(M).repeat_interleave(T - 1)
    tr = torch.tensor(~is_val)[motion]
    va = tr.clone() if val_on_train else ~tr

    stats = dict(goal_mean=goal[tr].mean(0), goal_std=goal[tr].std(0) + 1e-6,
                 step_mean=step[tr].mean(0), step_std=step[tr].std(0) + 1e-6)
    x_img, x_pos = vectors[motion], (goal - stats["goal_mean"]) / stats["goal_std"]
    y = (step - stats["step_mean"]) / stats["step_std"]
    if random_inputs:
        gen = torch.Generator().manual_seed(1)
        x_img, x_pos = torch.randn(x_img.shape, generator=gen), torch.randn(x_pos.shape, generator=gen)
    print(f"pairs: train {int(tr.sum())}, val {int(va.sum())}; "
          f"val loss of always predicting the mean training step: {(y[va] ** 2).mean():.4f}")

    check = "val-on-train" if val_on_train else "random-inputs" if random_inputs else ""
    folder = run_folder("motions", f"img-{images}", describe_model(model), describe_training(training), check, tag)
    head, hist = train(x_img, x_pos, y, model, training, train_mask=tr, val_mask=va)
    if val_on_train:
        print("val curve == train curve:", np.allclose(hist["train loss"], hist["val loss"]))

    # per step (true current position given) and rollout (only the start given, predictions fed back in)
    pred_step = predict(head, x_img, x_pos) * stats["step_std"] + stats["step_mean"]
    step_err = ((pred_step - step).norm(dim=-1) * 100).reshape(M, T - 1).mean(1)
    rollouts = ade = fde = None
    if not random_inputs:
        target, path = pelvis[:, -1], [pelvis[:, 0]]
        for _ in range(T - 1):
            state = (target - path[-1] - stats["goal_mean"]) / stats["goal_std"]
            path.append(path[-1] + predict(head, vectors, state) * stats["step_std"] + stats["step_mean"])
        rollouts = torch.stack(path, dim=1)                                       # (M, T, 3)
        err = (rollouts - pelvis).norm(dim=-1) * 100
        ade, fde = err.mean(1), err[:, -1]
        diverged = ~torch.isfinite(ade)
        ade[diverged], fde[diverged] = float("nan"), float("nan")
        print(f"rollouts diverged: {int(diverged.sum())} of {M}")
    nan = torch.full((M,), float("nan"))
    a = torch.linspace(0, 1, T)[None, :, None]                                    # baseline: straight line to the goal
    line_ade = ((pelvis[:, :1] * (1 - a) + pelvis[:, -1:] * a - pelvis).norm(dim=-1) * 100).mean(1)
    table = torch.stack([step_err, nan if ade is None else ade, nan if fde is None else fde, line_ade], 1).numpy()

    cols = ["step", "ADE", "FDE", "line ADE"]
    print(f"\n{'motion (mean over placements)':30s}" + "".join(f"{c:>10s}" for c in cols) + "   (cm)")
    per_motion = {}
    for name in dict.fromkeys(m["name"] for m in placed):
        rows = [i for i, m in enumerate(placed) if m["name"] == name]
        per_motion[name] = dict(zip(cols, np.nanmean(table[rows], axis=0)), val=name in val_motions)
        print(f"{name:30s}" + "".join(f"{v:10.2f}" for v in np.nanmean(table[rows], 0)) + ("   VAL" if name in val_motions else ""))
    means = {split: dict(zip(cols, np.nanmean(table[rows], axis=0))) for split, rows in [("train", ~is_val), ("val", is_val)]}
    for split, v in means.items():
        print(f"{'mean ' + split:30s}" + "".join(f"{x:10.2f}" for x in v.values()))

    title = f"motions, img {images}, {describe_model(model)}, {describe_training(training)} {check}"
    config = dict(experiment="train_motions", images=images, val_motions=list(val_motions), val_on_train=val_on_train,
                  random_inputs=random_inputs, placements=PLACEMENTS, model=asdict(model), training=asdict(training))
    results = dict(loss_at_init=hist["loss at init"], final_train_loss=hist["train loss"][-1],
                   final_val_loss=hist["val loss"][-1], best_val_loss=min(hist["val loss"]),
                   best_val_epoch=int(np.argmin(hist["val loss"])), mean=means, per_motion=per_motion,
                   rollouts_diverged=None if ade is None else int(np.isnan(table[:, 1]).sum()))
    save_run(folder, config, results, head, model, hist)
    plot_loss(hist, folder / "loss.png", title)
    states, floor_z, _ = load_scene()
    plot_motion_rollouts(states, floor_z, placed, None if rollouts is None else rollouts.numpy(), val_motions,
                         folder / "rollouts.png", title)
    return head, hist, folder


def solution_space(only_step: int = 0, momenta=(0.0, 0.9), model: Model = Model(), training: Training = Training(epochs=500),
                   grid: int = 41, margin: float = 0.15, tag: str = ""):
    """How the optimizer moves through weight space while memorizing one step, once per momentum value.

    All runs start from the same weights. Weight space has ~500k dimensions, so we look at a 2D plane through the last
    run's end point, spanned by the 2 directions the paths moved most (SVD). explained = share of the paths' movement
    inside the plane (higher = more faithful picture). Right panel: the predictions per epoch around the target."""
    d = walk_inputs()                                    # same inputs and scaling as overfit() with its defaults
    rows = slice(only_step, only_step + 1)
    x_img, x_pos, y = d["vectors"][rows], d["position"][rows], d["targets"][rows]
    folder = run_folder("solution-space", f"step{only_step}", describe_model(model), describe_training(training), tag)

    weights = {}
    for m in momenta:
        head, hist = train(x_img, x_pos, y, model, replace(training, momentum=m, record_weights=True))
        weights[f"momentum {m:g}"] = torch.stack(hist["weights"])                # (epochs + 1, P)

    origin = list(weights.values())[-1][-1]
    X = torch.cat(list(weights.values())) - origin
    _, _, V = torch.svd_lowrank(X, q=6, niter=6)
    plane = V[:, :2]
    explained = ((X @ plane) ** 2).sum().item() / (X ** 2).sum().item()
    print(f"plane explains {explained:.1%} of the paths' movement")

    head = head.cpu()
    xi, xp, yy = x_img.cpu(), x_pos.cpu(), y.cpu()

    @torch.no_grad()
    def output_at(w):
        nn.utils.vector_to_parameters(w, head.parameters())
        return head(xi, xp)

    paths = {k: ((w - origin) @ plane).numpy() for k, w in weights.items()}
    preds = {k: np.stack([output_at(wi)[0].numpy() for wi in w]) for k, w in weights.items()}
    xy = np.concatenate(list(paths.values()))
    lo, hi = xy.min(0), xy.max(0)
    pad = margin * (hi - lo)
    a = np.linspace(lo[0] - pad[0], hi[0] + pad[0], grid)
    b = np.linspace(lo[1] - pad[1], hi[1] + pad[1], grid)
    loss_grid = np.array([[nn.functional.mse_loss(output_at(origin + ai * plane[:, 0] + bj * plane[:, 1]), yy).item()
                           for ai in a] for bj in b])

    title = f"solution space step {only_step}, {describe_model(model)}, {describe_training(training)}"
    plot_solution_space(paths, preds, a, b, loss_grid, yy[0].numpy(), explained, folder / "solution_space.png", title)
    (folder / "config.json").write_text(json.dumps(dict(experiment="solution_space", only_step=only_step,
                                                         momenta=list(momenta), model=asdict(model),
                                                         training=asdict(training), explained=explained), indent=2))
    return paths, preds, folder


# ---------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    # 1) one step, linear head, SGD: straight line on the log plot down to the float32 floor
    # overfit(only_step=0, model=Model(hidden=0), training=Training(optimizer="sgd", epochs=100))

    # 2) same step with Adam / RMSprop, optimizer state logged (zigzag study; norm="none" = raw VLM vector)
    # overfit(only_step=0, model=Model(hidden=0), training=Training(optimizer="adam", lr=3e-5, epochs=500, log_optimizer=True))
    overfit(only_step=0, model=Model(hidden=0), training=Training(optimizer="adam", lr=3e-5, momentum=0.0, epochs=500, log_optimizer=True))
        
    # overfit(only_step=0, model=Model(hidden=0, norm="none"), training=Training(optimizer="rmsprop", lr=1e-4, log_optimizer=True))

    # 3) whole walk, linear head: stops exactly at the linear floor
    # overfit(model=Model(hidden=0), training=Training(optimizer="sgd", epochs=5000))
    # overfit(model=Model(hidden=0), training=Training(optimizer="lbfgs", epochs=100))

    # 4) whole walk, MLP: Adam, then L-BFGS continuing from the Adam run's head.pt (L-BFGS from scratch tends to get
    #    stuck near the small init)
    # _, _, adam_run = overfit(training=Training(epochs=20000))
    # overfit(training=Training(optimizer="lbfgs", epochs=1000, init_from=str(adam_run / "head.pt")))

    # 5) other position inputs
    # overfit(position="one_hot", training=Training(epochs=10000))
    # overfit(position="siren", training=Training(epochs=10000))

    # 6) images instead of position (each step its own rendered view)
    # overfit(images="render", position="fixed", model=Model(hidden=0), training=Training(optimizer="lbfgs", epochs=500))

    # 7) many motions: the two sanity checks, then the real run
    # train_motions(val_on_train=True)
    # train_motions(random_inputs=True)
    # train_motions(training=Training(epochs=10000))

    # 8) momentum in weight space
    # solution_space()