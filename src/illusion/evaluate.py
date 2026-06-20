"""Every-frame evaluation for hidden-motion video illusions.

Two questions, measured on **every** frame (not a sweep):

1. **Illusion consistency** — does the hidden subject survive? For each frame we
   low-pass + downsample both the generated frame and the temporally-matched source
   frame (this *is* the "from afar" percept) and take a zero-mean Normalized
   Cross-Correlation (NCC). NCC is brightness/contrast-invariant and, unlike
   CLIP/LPIPS, does **not** collapse on heavily blurred images (verified). The
   illusion is "present" on a frame when NCC ≥ `ILLUSION_PASS`.

2. **Semantic gate** — does the clip read as a coherent scene with a recognizable
   subject doing a human-distinguishable action, rather than random frames?
     - temporal flicker MAE + (optional) RAFT optical-flow warp error  → background/temporal stability
     - CLIP softmax over competing prompts                              → subject recognizable vs crayon/abstract drift
     - X-CLIP zero-shot action vs decoys                                → "doing a coherent action" gate

Outputs (per run dir): `per_frame.csv`, `summary.json`, `metrics.png`, and a
full **comparison montage** mp4 `[source | afar-source | generated | afar-generated]`
with the per-frame NCC burned in — so the whole video can be inspected frame by frame.

  .venv/bin/python -m src.illusion.evaluate --generated outputs/out.mp4 \
      --source demo/cxk_basketball.mp4 --subject "a dog" \
      --actions "a dog jumping and playing" --out-dir outputs/eval/out
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from .video_io import read_source

# Thresholds (see module docstring / research). Tunable — calibrate on a known good/bad pair.
ILLUSION_PASS = 0.5          # per-frame figure-masked NCC >= this => hidden structure present
WHOLE_PASS = 0.20            # per-frame whole-frame band-pass NCC >= this => whole frame traces source
RECOG_PASS = 0.75            # per-frame CLIP P(subject) >= this => subject confidently recognizable
GATE_PASS = 0.7              # clip-level X-CLIP action mass >= this => coherent action
EVAL_SIGMA = 6.0             # low-pass sigma on the working grid for the "afar" band
EVAL_DOWN = 128              # downsample side for the afar percept
# --- semantic gate (every-frame identity / background / action persistence) ---
ID_REF_PASS = 0.6            # DINOv2 cosine of subject crop to reference embedding
ID_PREV_PASS = 0.70          # min DINOv2 cosine between consecutive subject crops (no flip)
BG_REF_PASS = 0.6            # HSV background histogram correlation to frame 0
BG_PREV_PASS = 0.80          # min background histogram correlation between consecutive frames
ACTION_STAB_PASS = 0.6       # frac of VideoMAE windows agreeing on the top-1 action
DIR_CONSIST_FRAC = 0.8       # frac of frames whose dominant flow direction is consistent


# --------------------------------------------------------------------------- #
# core illusion metric
# --------------------------------------------------------------------------- #
def low_pass_band(rgb: np.ndarray, sigma: float, down: int = EVAL_DOWN) -> np.ndarray:
    """The 'from afar' percept: blur, downsample, grayscale, [0,1]."""
    b = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma, sigmaY=sigma)
    b = cv2.resize(b, (down, down), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation in [-1, 1]."""
    a = a - a.mean()
    b = b - b.mean()
    da, db = np.linalg.norm(a), np.linalg.norm(b)
    if da < 1e-8 or db < 1e-8:
        return 0.0
    return float((a * b).sum() / (da * db))


def band_pass_band(rgb: np.ndarray, sigma: float, down: int = EVAL_DOWN, hp: float = 10.0) -> np.ndarray:
    """Gradient-removed 'from afar' band: low_pass_band minus its own heavy blur.

    The raw whole-frame low-pass is dominated by the global top/bottom luminance gradient
    (verified: it ranks a non-illusion clip ABOVE an illusion one). Subtracting a heavy blur
    removes that gradient and leaves the mid-frequency *figure* structure, so a WHOLE-FRAME NCC
    on this band measures the holistic 'does the entire blurred frame trace the source figure'
    the user cares about (final_tau0.6 +0.30/52% vs the fractured UNIFIED +0.06/0%)."""
    g = low_pass_band(rgb, sigma, down)
    return g - cv2.GaussianBlur(g, (0, 0), sigmaX=hp, sigmaY=hp)


def afar_view(rgb: np.ndarray, sigma: float = EVAL_SIGMA) -> np.ndarray:
    """A display version of the from-afar percept at the input resolution."""
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


# --------------------------------------------------------------------------- #
# result container
# --------------------------------------------------------------------------- #
@dataclass
class EvalResult:
    n_frames: int
    illusion_ncc: list[float] = field(default_factory=list)
    illusion_ncc_whole: list[float] = field(default_factory=list)
    flicker_mae: list[float] = field(default_factory=list)
    warp_err: list[float] = field(default_factory=list)
    recog_p: list[float] = field(default_factory=list)
    crayon_p: list[float] = field(default_factory=list)
    gate_score: float | None = None
    # semantic gate (every-frame)
    id_to_ref: list[float] = field(default_factory=list)
    id_to_prev: list[float] = field(default_factory=list)
    bg_to_ref: list[float] = field(default_factory=list)
    bg_to_prev: list[float] = field(default_factory=list)
    dir_consistency: list[float] = field(default_factory=list)
    action_stability: float | None = None
    action_conf: float | None = None

    def summary(self) -> dict:
        def stats(x, lo_is_good=False):
            if not x:
                return None
            a = np.asarray(x, dtype=np.float64)
            return {
                "mean": float(a.mean()),
                "min": float(a.min()),
                "max": float(a.max()),
                "p10": float(np.percentile(a, 10)),
                "p90": float(np.percentile(a, 90)),
                "worst": float(a.max() if lo_is_good else a.min()),
            }

        def frac_ge(x, thr):
            a = np.asarray([v for v in x if v == v]) if x else np.array([])  # drop NaN
            return float((a >= thr).mean()) if a.size else None

        def safe_min(x):
            a = np.asarray([v for v in x if v == v]) if x else np.array([])
            return float(a.min()) if a.size else None

        ill = np.asarray(self.illusion_ncc) if self.illusion_ncc else np.array([])
        whole = np.asarray(self.illusion_ncc_whole) if self.illusion_ncc_whole else np.array([])
        recog = np.asarray(self.recog_p) if self.recog_p else np.array([])
        out = {
            "n_frames": self.n_frames,
            "illusion_ncc": stats(self.illusion_ncc),
            "illusion_frac_present": float((ill >= ILLUSION_PASS).mean()) if ill.size else None,
            "illusion_ncc_whole": stats(self.illusion_ncc_whole),
            "illusion_whole_frac_present": float((whole >= WHOLE_PASS).mean()) if whole.size else None,
            "flicker_mae": stats(self.flicker_mae, lo_is_good=True),
            "warp_err": stats(self.warp_err, lo_is_good=True),
            "recog_p": stats(self.recog_p),
            "recog_frac_ok": float((recog >= RECOG_PASS).mean()) if recog.size else None,
            "crayon_p": stats(self.crayon_p),
            "xclip_action": self.gate_score,
            # ---- semantic gate ----
            "identity": {"to_ref": stats(self.id_to_ref), "min_to_prev": safe_min(self.id_to_prev),
                         "frac_ok": frac_ge(self.id_to_ref, ID_REF_PASS)},
            "background": {"to_ref": stats(self.bg_to_ref), "min_to_prev": safe_min(self.bg_to_prev),
                           "frac_ok": frac_ge(self.bg_to_ref, BG_REF_PASS)},
            "action": {"stability": self.action_stability, "conf": self.action_conf,
                       "dir_consistency_frac": frac_ge(self.dir_consistency, 0.0)},
        }
        # Sub-gates: every flagged failure mode must be absent.
        id_ok = bool(out["identity"]["frac_ok"] and out["identity"]["frac_ok"] >= 0.9
                     and (out["identity"]["min_to_prev"] or 0) >= ID_PREV_PASS)
        bg_ok = bool(out["background"]["frac_ok"] and out["background"]["frac_ok"] >= 0.9
                     and (out["background"]["min_to_prev"] or 0) >= BG_PREV_PASS)
        act_ok = bool((self.action_stability or 0) >= ACTION_STAB_PASS
                      and (out["action"]["dir_consistency_frac"] or 0) >= DIR_CONSIST_FRAC
                      and (self.gate_score or 0) >= GATE_PASS)
        out["verdict"] = {
            "illusion_present": bool(out["illusion_frac_present"] and out["illusion_frac_present"] >= 0.8),
            "illusion_whole_frame": bool(out["illusion_whole_frac_present"] and out["illusion_whole_frac_present"] >= 0.5),
            "subject_recognizable": bool(out["recog_frac_ok"] and out["recog_frac_ok"] >= 0.8),
            "identity_persistent": id_ok,
            "background_stable": bg_ok,
            "action_coherent": act_ok,
            "semantic_gate_pass": bool(id_ok and bg_ok and act_ok),
        }
        return out


# --------------------------------------------------------------------------- #
# metric passes
# --------------------------------------------------------------------------- #
def illusion_and_flicker(gen: list[np.ndarray], src: list[np.ndarray], sigma: float,
                         masks: list[np.ndarray] | None = None) -> tuple[list, list, list]:
    """Per-frame illusion NCC (figure-masked AND whole-frame band-pass) + flicker MAE.

    - ``ncc_masked``: from-afar NCC **within the source subject region** (figure-focused;
      validated to match perception — a legible hidden figure scores high, a lost one low).
    - ``ncc_whole``: from-afar NCC over the **whole frame** on the gradient-removed band-pass
      (``band_pass_band``) — the holistic 'the entire blurred frame collaborates to trace the
      source' criterion, without the global-gradient bias that misranks raw whole-frame NCC.
    Polarity matters: a convincing illusion makes the generated frame dark where the source is
    dark (the Dalmatian black/white effect).
    """
    ncc_series, whole_series, mae_series = [], [], []
    gb_prev = None
    for i in range(len(gen)):
        g_band = low_pass_band(gen[i], sigma)
        s_band = low_pass_band(src[i], sigma)
        whole_series.append(ncc(band_pass_band(gen[i], sigma), band_pass_band(src[i], sigma)))
        if masks is not None:
            m = cv2.resize(masks[i].astype(np.float32), g_band.shape[::-1],
                           interpolation=cv2.INTER_AREA) > 0.3
            if m.sum() >= 16:
                ncc_series.append(ncc(g_band[m], s_band[m]))
            else:
                ncc_series.append(ncc(g_band, s_band))
        else:
            ncc_series.append(ncc(g_band, s_band))
        gb = cv2.cvtColor(gen[i], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        if gb_prev is not None:
            mae_series.append(float(np.abs(gb - gb_prev).mean()))
        gb_prev = gb
    return ncc_series, whole_series, mae_series


def clip_recognizability(gen: list[np.ndarray], subject: str, device: str) -> tuple[list, list]:
    """Per-frame CLIP softmax: P(subject) and P(crayon/abstract drift)."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    ckpt = "weights/clip-vit-l"
    model = CLIPModel.from_pretrained(ckpt).to(device).eval()
    proc = CLIPProcessor.from_pretrained(ckpt)
    prompts = [
        f"a photorealistic photo of {subject}",
        f"a child's crayon drawing of {subject}",
        "an abstract colorful pattern",
        "a blurry glitchy mess",
    ]
    text = proc(text=prompts, return_tensors="pt", padding=True).to(device)
    recog, crayon = [], []
    from PIL import Image
    with torch.inference_mode():
        tfeat = model.get_text_features(**text)
        tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)
        B = 32
        for s in range(0, len(gen), B):
            batch = [Image.fromarray(f) for f in gen[s:s + B]]
            im = proc(images=batch, return_tensors="pt").to(device)
            ifeat = model.get_image_features(**im)
            ifeat = ifeat / ifeat.norm(dim=-1, keepdim=True)
            logits = (ifeat @ tfeat.T) * model.logit_scale.exp()
            p = logits.softmax(dim=-1).cpu().numpy()
            recog.extend(p[:, 0].tolist())
            crayon.extend(p[:, 1].tolist())
    del model
    torch.cuda.empty_cache()
    return recog, crayon


def raft_flow_metrics(gen: list[np.ndarray], device: str) -> tuple[list, list]:
    """Per-consecutive-pair optical-flow warp error AND dominant-flow-direction consistency.

    warp_err (lower=stable). dir_consistency = cosine between this pair's dominant flow
    direction and the previous pair's: coherent action keeps a stable direction (~1),
    'random popping' flips it (toward -1).
    """
    import torch
    import torch.nn.functional as F
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(device).eval()

    def to_t(rgb):
        h, w = rgb.shape[:2]
        h8, w8 = (h // 8) * 8, (w // 8) * 8
        rgb = cv2.resize(rgb, (w8, h8), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 127.5 - 1.0
        return t[None]

    errs, dir_consist = [], []
    prev_vec = None
    with torch.inference_mode():
        for i in range(len(gen) - 1):
            f0, f1 = to_t(gen[i]), to_t(gen[i + 1])
            flow = raft(f0, f1)[-1]
            _, _, H, W = f0.shape
            yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
            grid = torch.stack((xx, yy), 0).float().to(device)[None] + flow
            grid[:, 0] = 2 * grid[:, 0] / (W - 1) - 1
            grid[:, 1] = 2 * grid[:, 1] / (H - 1) - 1
            warped = F.grid_sample(f1, grid.permute(0, 2, 3, 1), align_corners=True)
            errs.append(float((warped - f0).abs().mean().item()))
            vec = flow.mean(dim=(2, 3))[0]  # [2] dominant direction
            if prev_vec is not None and vec.norm() > 1e-4 and prev_vec.norm() > 1e-4:
                dir_consist.append(float(torch.cosine_similarity(vec, prev_vec, dim=0)))
            else:
                dir_consist.append(1.0)
            prev_vec = vec
    del raft
    torch.cuda.empty_cache()
    return errs, dir_consist


def subject_identity(gen: list[np.ndarray], masks: list[np.ndarray], device: str,
                     ref_k: int = 8) -> tuple[list, list]:
    """DINOv2 cosine of the masked subject crop to a reference embedding and to the previous
    frame. Catches identity drift (e.g. black -> white -> yellow subject)."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained("weights/dinov2-base")
    net = AutoModel.from_pretrained("weights/dinov2-base").to(device).eval()

    def crop(f, m):
        ys, xs = np.where(m)
        if xs.size < 16:
            return None
        c = f.copy()
        c[~m] = 128  # gray out background so the embedding is subject-only
        return Image.fromarray(c[ys.min():ys.max() + 1, xs.min():xs.max() + 1])

    embs: list = []
    with torch.inference_mode():
        for f, m in zip(gen, masks, strict=False):
            im = crop(f, m)
            if im is None:
                embs.append(None)
                continue
            x = proc(images=im, return_tensors="pt").to(device)
            e = net(**x).pooler_output[0]
            embs.append((e / e.norm()).float().cpu())
    del net
    torch.cuda.empty_cache()

    valid = [e for e in embs if e is not None]
    if not valid:
        return [], []
    ref = torch.stack(valid[:ref_k]).mean(0)
    ref = ref / ref.norm()
    to_ref, to_prev, prev = [], [], None
    for e in embs:
        if e is None:
            to_ref.append(float("nan"))
            to_prev.append(float("nan"))
            continue
        to_ref.append(float(e @ ref))
        to_prev.append(1.0 if prev is None else float(e @ prev))
        prev = e
    return to_ref, to_prev


def background_consistency(gen: list[np.ndarray], masks: list[np.ndarray]) -> tuple[list, list]:
    """HSV background-histogram correlation to frame 0 and to the previous frame.
    Catches background drift (grass -> sand)."""
    def hist(f, m):
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        bg = (~m).astype(np.uint8)
        h = cv2.calcHist([hsv], [0, 1], bg, [50, 60], [0, 180, 0, 256])
        return cv2.normalize(h, h).flatten()

    h0 = hist(gen[0], masks[0])
    prev = h0
    to_ref, to_prev = [], []
    for f, m in zip(gen, masks, strict=False):
        h = hist(f, m)
        to_ref.append(float(cv2.compareHist(h0, h, cv2.HISTCMP_CORREL)))
        to_prev.append(float(cv2.compareHist(prev, h, cv2.HISTCMP_CORREL)))
        prev = h
    return to_ref, to_prev


def action_stability(gen: list[np.ndarray], device: str, win: int = 16, stride: int = 8) -> tuple:
    """VideoMAE-Kinetics: fraction of sliding windows agreeing on the top-1 action, and mean
    top-1 confidence. A coherent action stays one class; random popping jumps classes."""
    from collections import Counter

    import torch
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

    m = "MCG-NJU/videomae-base-finetuned-kinetics"
    try:
        proc = VideoMAEImageProcessor.from_pretrained(m)
        net = VideoMAEForVideoClassification.from_pretrained(m).to(device).eval()
    except Exception as e:
        print(f"  [gate] VideoMAE unavailable ({e}); skipping action stability")
        return None, None
    tops, confs = [], []
    from PIL import Image
    with torch.inference_mode():
        for s in range(0, max(1, len(gen) - win + 1), stride):
            clip16 = list(gen[s:s + win])
            if len(clip16) < win:
                clip16 += [clip16[-1]] * (win - len(clip16))
            x = proc([Image.fromarray(f) for f in clip16], return_tensors="pt").to(device)
            p = net(**x).logits.softmax(-1)[0]
            confs.append(float(p.max()))
            tops.append(int(p.argmax()))
    del net
    torch.cuda.empty_cache()
    if not tops:
        return None, None
    stability = Counter(tops).most_common(1)[0][1] / len(tops)
    return float(stability), float(np.mean(confs))


def xclip_action_gate(path: str, actions: list[str], device: str) -> float | None:
    """Clip-level X-CLIP zero-shot: summed softmax mass on action prompts vs decoys."""
    import torch
    from transformers import AutoModel, AutoProcessor

    decoys = ["random tv static noise", "a static still image", "a glitchy corrupted video"]
    try:
        proc = AutoProcessor.from_pretrained("microsoft/xclip-base-patch16-zero-shot")
        model = AutoModel.from_pretrained("microsoft/xclip-base-patch16-zero-shot").to(device).eval()
    except Exception as e:
        print(f"  [gate] X-CLIP unavailable ({e}); skipping action gate")
        return None
    import imageio.v2 as imageio
    rdr = imageio.get_reader(path)
    frames = [im for im in rdr]
    idx = np.linspace(0, len(frames) - 1, 32).astype(int)
    vid = [np.asarray(frames[i])[..., :3] for i in idx]
    with torch.inference_mode():
        inp = proc(text=actions + decoys, videos=[vid], return_tensors="pt", padding=True).to(device)
        p = model(**inp).logits_per_video.softmax(-1)[0].cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return float(p[: len(actions)].sum())


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def write_montage(path: str, gen: list[np.ndarray], src: list[np.ndarray],
                  ncc_series: list[float], fps: float) -> None:
    """[source | afar-source | generated | afar-generated] per frame, NCC burned in."""
    import imageio.v2 as imageio

    h = gen[0].shape[0]
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=8)
    for i in range(len(gen)):
        row = np.concatenate([src[i], afar_view(src[i]), gen[i], afar_view(gen[i])], axis=1)
        txt = f"f{i:04d}  NCC={ncc_series[i]:+.2f}"
        color = (0, 220, 0) if ncc_series[i] >= ILLUSION_PASS else (255, 80, 80)
        cv2.putText(row, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(row, "source            afar           generated         afar",
                    (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.append_data(row)
    writer.close()


def write_plots(path: str, res: EvalResult) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("illusion NCC (afar match)", res.illusion_ncc, ILLUSION_PASS),
              ("CLIP P(subject)", res.recog_p, RECOG_PASS),
              ("identity persistence (DINOv2 to-ref)", res.id_to_ref, ID_REF_PASS),
              ("identity to-prev (flip detector)", res.id_to_prev, ID_PREV_PASS),
              ("background consistency (hist to-ref)", res.bg_to_ref, BG_REF_PASS),
              ("flow direction consistency", res.dir_consistency, 0.0)]
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 12), sharex=False)
    for ax, (title, series, thr) in zip(axes, panels, strict=False):
        if series:
            ax.plot(series, lw=0.8)
            if thr is not None:
                ax.axhline(thr, color="r", ls="--", lw=0.8, label=f"pass={thr}")
                ax.legend(loc="lower right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def evaluate(generated: str, source: str, out_dir: str, subject: str, actions: list[str],
             working_fps: float = 12.0, working_long_side: int = 512,
             do_raft: bool = True, do_clip: bool = True, do_gate: bool = True,
             do_semantic: bool = True, subject_mask: bool = True, device: str = "cuda") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    print(f"[eval] reading generated + source onto {working_long_side}px @ {working_fps}fps grid")
    gclip = read_source(generated, working_fps=working_fps, working_long_side=working_long_side)
    sclip = read_source(source, working_fps=working_fps, working_long_side=working_long_side)
    n = min(len(gclip.frames), len(sclip.frames))
    gen, src = gclip.frames[:n], sclip.frames[:n]
    # match source spatial size to generated so the montage/NCC align
    gh, gw = gen[0].shape[:2]
    src = [cv2.resize(f, (gw, gh), interpolation=cv2.INTER_AREA) for f in src]
    print(f"[eval] {n} matched working frames at {gw}x{gh}")

    res = EvalResult(n_frames=n)
    masks = None
    if subject_mask:
        print("[eval] SAM2 source-subject masks (figure-focused NCC) ...")
        try:
            from .silhouette import SilhouetteParams, propagate_masks
            masks = propagate_masks(src, SilhouetteParams(), device=device)
        except Exception as e:
            print(f"  [mask] failed, falling back to full-frame NCC: {e}")
    print("[eval] illusion-consistency (figure-masked + whole-frame NCC) + flicker ...")
    res.illusion_ncc, res.illusion_ncc_whole, res.flicker_mae = illusion_and_flicker(
        gen, src, EVAL_SIGMA, masks)

    if do_clip:
        print("[eval] CLIP recognizability + crayon drift ...")
        try:
            res.recog_p, res.crayon_p = clip_recognizability(gen, subject, device)
        except Exception as e:
            print(f"  [clip] skipped: {e}")
    if do_raft:
        print("[eval] RAFT warp error + flow-direction consistency ...")
        try:
            res.warp_err, res.dir_consistency = raft_flow_metrics(gen, device)
        except Exception as e:
            print(f"  [raft] skipped: {e}")
    if do_gate:
        print("[eval] X-CLIP action gate ...")
        res.gate_score = xclip_action_gate(generated, actions, device)

    if do_semantic:
        print("[eval] semantic gate: SAM2 track on GENERATED subject ...")
        try:
            from .silhouette import SilhouetteParams, propagate_masks
            gen_masks = propagate_masks(gen, SilhouetteParams(), device=device)
            print("[eval] semantic gate: identity (DINOv2) + background (hist) + action (VideoMAE) ...")
            res.id_to_ref, res.id_to_prev = subject_identity(gen, gen_masks, device)
            res.bg_to_ref, res.bg_to_prev = background_consistency(gen, gen_masks)
            res.action_stability, res.action_conf = action_stability(gen, device)
        except Exception as e:
            print(f"  [semantic] skipped: {e}")

    print("[eval] writing montage + plots + csv ...")
    write_montage(os.path.join(out_dir, "montage.mp4"), gen, src, res.illusion_ncc, gclip.working_fps)
    write_plots(os.path.join(out_dir, "metrics.png"), res)
    def cell(series, i):
        return f"{series[i]:.4f}" if i < len(series) else ""

    with open(os.path.join(out_dir, "per_frame.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "illusion_ncc", "illusion_ncc_whole", "flicker_mae", "warp_err",
                     "recog_p", "crayon_p", "id_to_ref", "id_to_prev", "bg_to_ref", "bg_to_prev",
                     "dir_consistency"])
        for i in range(n):
            wr.writerow([i, cell(res.illusion_ncc, i), cell(res.illusion_ncc_whole, i),
                         cell(res.flicker_mae, i),
                         cell(res.warp_err, i), cell(res.recog_p, i), cell(res.crayon_p, i),
                         cell(res.id_to_ref, i), cell(res.id_to_prev, i),
                         cell(res.bg_to_ref, i), cell(res.bg_to_prev, i),
                         cell(res.dir_consistency, i)])
    summary = res.summary()
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _fmt(summary: dict) -> str:
    v = summary["verdict"]
    il, rc = summary["illusion_ncc"], summary["recog_p"]
    lines = [
        f"  illusion NCC      mean={il['mean']:+.3f}  p10={il['p10']:+.3f}  present={summary['illusion_frac_present']*100:.0f}%  -> {'OK' if v['illusion_present'] else 'WEAK'}",
    ]
    if summary.get("illusion_ncc_whole"):
        iw = summary["illusion_ncc_whole"]
        lines.append(f"  illusion WHOLE    mean={iw['mean']:+.3f}  p10={iw['p10']:+.3f}  present={(summary['illusion_whole_frac_present'] or 0)*100:.0f}%  -> {'OK' if v.get('illusion_whole_frame') else 'WEAK'}  (holistic, gradient-removed)")
    if summary["warp_err"]:
        lines.append(f"  temporal warp_err mean={summary['warp_err']['mean']:.4f}  worst={summary['warp_err']['worst']:.4f}")
    if summary["flicker_mae"]:
        lines.append(f"  flicker MAE       mean={summary['flicker_mae']['mean']:.4f}")
    if rc:
        lines.append(f"  CLIP P(subject)   mean={rc['mean']:.3f}  ok={summary['recog_frac_ok']*100:.0f}%  -> {'OK' if v['subject_recognizable'] else 'WEAK'}")
    if summary["crayon_p"]:
        lines.append(f"  CLIP P(crayon)    mean={summary['crayon_p']['mean']:.3f}")
    if summary.get("xclip_action") is not None:
        lines.append(f"  X-CLIP action     {summary['xclip_action']:.3f}")
    lines.append("  --- semantic gate (temporal) ---")
    idn, bg, act = summary.get("identity"), summary.get("background"), summary.get("action")
    if idn and idn["to_ref"]:
        lines.append(f"  identity          to_ref={idn['to_ref']['mean']:.3f}  min_to_prev={idn['min_to_prev']:.3f}  ok={(idn['frac_ok'] or 0)*100:.0f}%  -> {'OK' if v['identity_persistent'] else 'DRIFT'}")
    if bg and bg["to_ref"]:
        lines.append(f"  background        to_ref={bg['to_ref']['mean']:.3f}  min_to_prev={bg['min_to_prev']:.3f}  ok={(bg['frac_ok'] or 0)*100:.0f}%  -> {'OK' if v['background_stable'] else 'DRIFT'}")
    if act and act["stability"] is not None:
        lines.append(f"  action            stability={act['stability']:.2f}  conf={act['conf']:.2f}  flow_dir_ok={(act['dir_consistency_frac'] or 0)*100:.0f}%  -> {'OK' if v['action_coherent'] else 'INCOHERENT'}")
    lines.append(f"  ==> SEMANTIC GATE: {'PASS' if v['semantic_gate_pass'] else 'FAIL'}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Every-frame illusion evaluation")
    ap.add_argument("--generated", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--subject", required=True,
                    help="short subject phrase for CLIP/VQA, e.g. 'a dog', 'a person', 'a car'")
    ap.add_argument("--actions", default=None,
                    help="comma-separated action prompts for the X-CLIP gate; "
                         "if omitted, derived generically from --subject")
    ap.add_argument("--working-fps", type=float, default=12.0)
    ap.add_argument("--working-res", type=int, default=512)
    ap.add_argument("--no-raft", action="store_true")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--no-semantic", action="store_true", help="skip identity/background/action gate")
    ap.add_argument("--no-subject-mask", action="store_true", help="full-frame NCC instead of figure-focused")
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if args.actions:
        actions = [a.strip() for a in args.actions.split(",") if a.strip()]
    else:
        # Subject-agnostic fallback so the gate works for any subject, not just the demo.
        actions = [f"{args.subject} moving", f"{args.subject} in motion"]
    summary = evaluate(
        generated=args.generated, source=args.source, out_dir=args.out_dir,
        subject=args.subject, actions=actions,
        working_fps=args.working_fps, working_long_side=args.working_res,
        do_raft=not args.no_raft, do_clip=not args.no_clip, do_gate=not args.no_gate,
        do_semantic=not args.no_semantic, subject_mask=not args.no_subject_mask,
    )
    print(f"\n=== eval summary ({args.generated}) ===")
    print(_fmt(summary))
    print(f"\nwrote: {args.out_dir}/montage.mp4, metrics.png, per_frame.csv, summary.json")


if __name__ == "__main__":
    main()
