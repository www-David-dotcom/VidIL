"""AdaIN baseline — per-frame neural style transfer.

Owned by: Person C.
See WORKLOAD.md §3.3 step 2.

Sanity floor. Uses the public PyTorch AdaIN VGG/decoder weights per frame.
No hidden structure and no temporal model.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from ...contracts import METHOD_BASELINE_ADAIN, OutputSidecar
from ._adain_model import ADAIN_RELEASE_URL, load_adain_models, style_transfer
from ._utils import (
    BaselineRuntimeConfig,
    clamp_alpha,
    read_reference_image,
    read_video_frames,
    resolve_device,
    run_single_baseline_cli,
    run_with_timing,
    write_mp4,
    write_sidecar,
)


def run_adain(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
    runtime: BaselineRuntimeConfig | None = None,
) -> OutputSidecar:
    """Run official PyTorch AdaIN-style transfer independently per frame."""

    runtime = runtime or BaselineRuntimeConfig()
    alpha = clamp_alpha(alpha)
    device = resolve_device(runtime.device)
    if runtime.dtype == "fp16":
        raise RuntimeError("AdaIN decoder weights run in fp32; use --dtype auto or --dtype fp32.")

    frames, fps = read_video_frames(source_video, frame_limit=runtime.frame_limit)
    width, height = frames[0].size
    style_image = read_reference_image(reference_image, size=(width, height))
    vgg, decoder = load_adain_models(runtime.weights_dir, device=device)

    to_tensor = transforms.ToTensor()
    to_pil = transforms.ToPILImage()
    style = to_tensor(style_image).unsqueeze(0).to(device)

    def transform_frames() -> list[Image.Image]:
        output_frames = []
        with torch.no_grad():
            for frame in frames:
                content = to_tensor(frame).unsqueeze(0).to(device)
                output = style_transfer(vgg, decoder, content, style, alpha=alpha).clamp(0.0, 1.0)
                output_frames.append(to_pil(output.squeeze(0).cpu()))
        return output_frames

    output_frames, elapsed = run_with_timing(transform_frames)
    write_mp4(output_path, output_frames, fps=fps)
    return write_sidecar(
        method=METHOD_BASELINE_ADAIN,
        source_video=source_video,
        reference_image=reference_image,
        prompt=prompt,
        alpha=alpha,
        output_path=output_path,
        seed=seed,
        n_frames=len(output_frames),
        fps=fps,
        resolution=max(width, height),
        elapsed_seconds=elapsed,
        runtime=runtime,
        model_info={
            "adain_repo": "naoto0804/pytorch-AdaIN",
            "weights_release": ADAIN_RELEASE_URL,
            "decoder": "weights/adain/decoder.pth",
            "vgg": "weights/adain/vgg_normalised.pth",
            "device_resolved": device,
        },
        notes="per-frame AdaIN; no hidden structure; no temporal model",
    )


def main(argv: list[str] | None = None) -> None:
    run_single_baseline_cli(run_adain, __doc__ or "", argv=argv)


if __name__ == "__main__":
    main()
