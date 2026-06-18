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

# Thresholds (see module docstring / research). Tunable.
ILLUSION_PASS = 0.5          # per-frame NCC >= this => hidden structure present
RECOG_PASS = 0.5             # per-frame CLIP P(subject) >= this => subject recognizable
GATE_PASS = 0.7              # clip-level X-CLIP action mass >= this => coherent action
EVAL_SIGMA = 6.0             # low-pass sigma on the working grid for the "afar" band
EVAL_DOWN = 128              # downsample side for the afar percept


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
    flicker_mae: list[float] = field(default_factory=list)
    warp_err: list[float] = field(default_factory=list)
    recog_p: list[float] = field(default_factory=list)
    crayon_p: list[float] = field(default_factory=list)
    gate_score: float | None = None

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

        ill = np.asarray(self.illusion_ncc) if self.illusion_ncc else np.array([])
        recog = np.asarray(self.recog_p) if self.recog_p else np.array([])
        out = {
            "n_frames": self.n_frames,
            "illusion_ncc": stats(self.illusion_ncc),
            "illusion_frac_present": float((ill >= ILLUSION_PASS).mean()) if ill.size else None,
            "flicker_mae": stats(self.flicker_mae, lo_is_good=True),
            "warp_err": stats(self.warp_err, lo_is_good=True),
            "recog_p": stats(self.recog_p),
            "recog_frac_ok": float((recog >= RECOG_PASS).mean()) if recog.size else None,
            "crayon_p": stats(self.crayon_p),
            "gate_score": self.gate_score,
        }
        out["verdict"] = {
            "illusion_present": bool(out["illusion_frac_present"] and out["illusion_frac_present"] >= 0.8),
            "subject_recognizable": bool(out["recog_frac_ok"] and out["recog_frac_ok"] >= 0.8),
            "action_coherent": bool(self.gate_score is not None and self.gate_score >= GATE_PASS),
        }
        return out


# --------------------------------------------------------------------------- #
# metric passes
# --------------------------------------------------------------------------- #
def illusion_and_flicker(gen: list[np.ndarray], src: list[np.ndarray], sigma: float,
                         masks: list[np.ndarray] | None = None) -> tuple[list, list]:
    """Per-frame illusion NCC + flicker MAE.

    Illusion NCC compares the from-afar bands of generated vs source **within the
    source subject (cxk) region** when ``masks`` is given, so the legitimately-different
    backgrounds (park vs studio) don't confound the figure match. Polarity matters: a
    convincing illusion makes the dog dark where cxk is dark (the Dalmatian effect).
    """
    ncc_series, mae_series = [], []
    gb_prev = None
    for i in range(len(gen)):
        g_band = low_pass_band(gen[i], sigma)
        s_band = low_pass_band(src[i], sigma)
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
    return ncc_series, mae_series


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


def raft_warp_error(gen: list[np.ndarray], device: str) -> list[float]:
    """Per-consecutive-pair optical-flow warp error (lower = more temporally stable)."""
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

    errs = []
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
    del raft
    torch.cuda.empty_cache()
    return errs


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
              ("flicker MAE (lower=stable)", res.flicker_mae, None),
              ("CLIP P(subject)", res.recog_p, RECOG_PASS),
              ("CLIP P(crayon/abstract)", res.crayon_p, None)]
    if res.warp_err:
        panels[1] = ("RAFT warp err (lower=stable)", res.warp_err, None)
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 9), sharex=False)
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
             subject_mask: bool = True, device: str = "cuda") -> dict:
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
    print("[eval] illusion-consistency (NCC) + flicker ...")
    res.illusion_ncc, res.flicker_mae = illusion_and_flicker(gen, src, EVAL_SIGMA, masks)

    if do_clip:
        print("[eval] CLIP recognizability + crayon drift ...")
        try:
            res.recog_p, res.crayon_p = clip_recognizability(gen, subject, device)
        except Exception as e:
            print(f"  [clip] skipped: {e}")
    if do_raft:
        print("[eval] RAFT warp error ...")
        try:
            res.warp_err = raft_warp_error(gen, device)
        except Exception as e:
            print(f"  [raft] skipped: {e}")
    if do_gate:
        print("[eval] X-CLIP action gate ...")
        res.gate_score = xclip_action_gate(generated, actions, device)

    print("[eval] writing montage + plots + csv ...")
    write_montage(os.path.join(out_dir, "montage.mp4"), gen, src, res.illusion_ncc, gclip.working_fps)
    write_plots(os.path.join(out_dir, "metrics.png"), res)
    with open(os.path.join(out_dir, "per_frame.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "illusion_ncc", "flicker_mae", "warp_err", "recog_p", "crayon_p"])
        for i in range(n):
            wr.writerow([
                i,
                f"{res.illusion_ncc[i]:.4f}" if i < len(res.illusion_ncc) else "",
                f"{res.flicker_mae[i]:.4f}" if i < len(res.flicker_mae) else "",
                f"{res.warp_err[i]:.4f}" if i < len(res.warp_err) else "",
                f"{res.recog_p[i]:.4f}" if i < len(res.recog_p) else "",
                f"{res.crayon_p[i]:.4f}" if i < len(res.crayon_p) else "",
            ])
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
    if summary["warp_err"]:
        lines.append(f"  temporal warp_err mean={summary['warp_err']['mean']:.4f}  worst={summary['warp_err']['worst']:.4f}")
    if summary["flicker_mae"]:
        lines.append(f"  flicker MAE       mean={summary['flicker_mae']['mean']:.4f}")
    if rc:
        lines.append(f"  CLIP P(subject)   mean={rc['mean']:.3f}  ok={summary['recog_frac_ok']*100:.0f}%  -> {'OK' if v['subject_recognizable'] else 'WEAK'}")
    if summary["crayon_p"]:
        lines.append(f"  CLIP P(crayon)    mean={summary['crayon_p']['mean']:.3f}")
    if summary["gate_score"] is not None:
        lines.append(f"  X-CLIP action     {summary['gate_score']:.3f}  -> {'OK' if v['action_coherent'] else 'WEAK'}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Every-frame illusion evaluation")
    ap.add_argument("--generated", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--subject", default="a dog", help="short subject phrase for CLIP")
    ap.add_argument("--actions", default="a dog jumping and playing,a dog running",
                    help="comma-separated action prompts for the X-CLIP gate")
    ap.add_argument("--working-fps", type=float, default=12.0)
    ap.add_argument("--working-res", type=int, default=512)
    ap.add_argument("--no-raft", action="store_true")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--no-subject-mask", action="store_true", help="full-frame NCC instead of figure-focused")
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    summary = evaluate(
        generated=args.generated, source=args.source, out_dir=args.out_dir,
        subject=args.subject, actions=[a.strip() for a in args.actions.split(",") if a.strip()],
        working_fps=args.working_fps, working_long_side=args.working_res,
        do_raft=not args.no_raft, do_clip=not args.no_clip, do_gate=not args.no_gate,
        subject_mask=not args.no_subject_mask,
    )
    print(f"\n=== eval summary ({args.generated}) ===")
    print(_fmt(summary))
    print(f"\nwrote: {args.out_dir}/montage.mp4, metrics.png, per_frame.csv, summary.json")


if __name__ == "__main__":
    main()
