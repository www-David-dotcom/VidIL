"""Normalize downloaded raw datasets into the project data-factory layout.

The normalizer is intentionally conservative: it streams raw archives/parquet
files, skips existing valid outputs by default, and never edits eval pairs.

Typical production run:
    uv run python -m scripts.normalize_data --data-root data
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from src.contracts import (
    DATA_ROOT,
    REFERENCES_DIR,
    SOURCE_VIDEOS_DIR,
    TRIPLET_FPS,
    TRIPLET_FRAMES,
    TRIPLET_REFERENCE_SIZE,
    TRIPLET_TARGET_SIZE,
)
from src.io_util import read_image, write_video_frames

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
IMAGE_COLUMNS = ("image", "bytes", "jpg", "jpeg", "png", "webp", "binary")
CATEGORY_COLUMNS = ("category", "label", "class", "text", "caption", "name")
URL_COLUMNS = ("url", "URL", "image_url", "jpg_url", "download_url")
PLACES_CATEGORY_PREFIXES = ("forest", "field", "mountain")
PLACES_CATEGORY_EXACT = {"town", "street"}

# General source families (WORKLOAD.md §2) for the hidden-subject pivot. Each
# entry is (raw_subdir, prefix, split, kind). The ``prefix`` MUST match
# scripts/make_eval_pairs.py SOURCE_FAMILY so the eval builder can detect the
# family. ``kind`` is "videos" (a tree of video files) or "frames" (per-clip
# image-sequence folders, e.g. DAVIS / YouTube-VOS). Each dataset goes to
# exactly one split — distinct datasets per split, so there is no train/eval
# leakage — and every family is represented in both splits via different
# datasets (e.g. human_action: ucf101->eval, kinetics+aist->train).
GENERAL_VIDEO_SOURCES = (
    ("ucf101", "ucf101", "eval", "videos"),
    ("davis", "davis", "eval", "frames"),
    ("pexels", "pexels", "eval", "videos"),
    ("kinetics", "kinetics", "train", "videos"),
    ("aist", "aist", "train", "videos"),
    ("ytvos", "ytvos", "train", "frames"),
    ("pixabay", "pixabay", "train", "videos"),
)


@dataclass
class ActionRecord:
    dataset: str
    raw_id: str
    output: str
    status: str
    reason: str = ""
    frames: int | None = None


@dataclass
class RunState:
    args: dict[str, Any]
    dry_run: bool = False
    validate_only: bool = False
    records: list[ActionRecord] = field(default_factory=list)
    failures: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def record(
        self,
        dataset: str,
        raw_id: str,
        output: Path,
        status: str,
        reason: str = "",
        frames: int | None = None,
    ) -> None:
        self.records.append(
            ActionRecord(
                dataset=dataset,
                raw_id=raw_id,
                output=str(output),
                status=status,
                reason=reason,
                frames=frames,
            )
        )

    def fail(self, dataset: str, raw_id: str, reason: str, fail_fast: bool) -> None:
        self.failures.append({"dataset": dataset, "raw_id": raw_id, "reason": reason})
        if fail_fast:
            raise RuntimeError(f"{dataset}: {raw_id}: {reason}")

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        print(f"WARNING: {message}")


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def _hash8(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def _slug(text: str, max_len: int = 48) -> str:
    chars = []
    for ch in text.lower():
        if ch.isalnum():
            chars.append(ch)
        elif ch in {"-", "_"}:
            chars.append("_")
        else:
            chars.append("_")
    slug = "".join(chars).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return (slug or "item")[:max_len]


def _ensure_parent(path: Path, dry_run: bool) -> None:
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)


def _atomic_replace(tmp_path: Path, final_path: Path) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.replace(final_path)


def _read_limited_video_frames(
    video_path: Path,
    *,
    max_frames: int,
    resolution: int,
) -> torch.Tensor:
    import imageio.v2 as imageio
    import numpy as np

    frames = []
    reader = imageio.get_reader(str(video_path))
    try:
        for frame in reader:
            frames.append(frame)
            if len(frames) >= max_frames:
                break
    finally:
        reader.close()

    if not frames:
        raise ValueError("no decodable frames")

    arr = np.stack(frames)
    if arr.ndim == 3:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.shape[-1] != 3:
        raise ValueError(f"expected RGB-like frames, got shape {arr.shape}")

    tensor = torch.from_numpy(arr).float().div_(255.0).permute(0, 3, 1, 2).contiguous()
    if resolution is not None:
        tensor = torch.nn.functional.interpolate(
            tensor, size=(resolution, resolution), mode="bilinear", align_corners=False
        )
    return tensor.clamp_(0.0, 1.0)


def _probe_video(path: Path, *, min_frames: int, target_size: int | None = None) -> tuple[bool, str, int]:
    import imageio.v2 as imageio

    if not path.exists():
        return False, "missing", 0
    frames = 0
    reader = None
    try:
        reader = imageio.get_reader(str(path))
        for frame in reader:
            if target_size is not None:
                height, width = frame.shape[:2]
                if height != target_size or width != target_size:
                    return False, f"expected {target_size}x{target_size}, got {width}x{height}", frames
            frames += 1
            if frames >= min_frames:
                return True, "ok", frames
    except Exception as exc:
        return False, str(exc), frames
    finally:
        if reader is not None:
            reader.close()
    return False, f"only {frames} decodable frames", frames


def _normalize_video_file(
    source_path: Path,
    output_path: Path,
    *,
    max_frames: int,
    min_frames: int,
    target_size: int,
    fps: int,
    overwrite: bool,
    dry_run: bool,
) -> tuple[str, str, int | None]:
    existing_ok, existing_reason, existing_frames = _probe_video(
        output_path, min_frames=min_frames, target_size=target_size
    )
    if output_path.exists() and existing_ok and not overwrite:
        return "skipped", "existing valid output", existing_frames
    if output_path.exists() and not overwrite:
        return "invalid-existing", existing_reason, existing_frames
    if dry_run:
        return "planned", "dry run", None

    _ensure_parent(output_path, dry_run=False)
    tmp_out = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    try:
        frames = _read_limited_video_frames(source_path, max_frames=max_frames, resolution=target_size)
        if frames.shape[0] < min_frames:
            return "failed", f"only {frames.shape[0]} decodable frames", int(frames.shape[0])
        write_video_frames(frames, tmp_out, fps=fps)
        ok, reason, checked = _probe_video(tmp_out, min_frames=min_frames, target_size=target_size)
        if not ok:
            tmp_out.unlink(missing_ok=True)
            return "failed", f"normalized output invalid: {reason}", checked
        _atomic_replace(tmp_out, output_path)
        return "written", "", int(frames.shape[0])
    finally:
        tmp_out.unlink(missing_ok=True)


def _copy_stream_to_temp(stream: Any, suffix: str, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=directory) as handle:
        shutil.copyfileobj(stream, handle)
        return Path(handle.name)


def _limit_items(items: list[str], limit: int | None) -> list[str]:
    if limit is None:
        return items
    return items[: max(0, limit)]


def _normalize_tar_videos(
    tar_path: Path,
    output_dir: Path,
    *,
    dataset: str,
    prefix: str,
    limit: int | None,
    max_frames: int,
    min_frames: int,
    target_size: int,
    fps: int,
    overwrite: bool,
    dry_run: bool,
    fail_fast: bool,
    state: RunState,
) -> None:
    if not tar_path.exists():
        state.fail(dataset, str(tar_path), "raw archive missing", fail_fast)
        return

    with tarfile.open(tar_path, "r:*") as archive:
        members = sorted(
            m.name for m in archive.getmembers() if m.isfile() and Path(m.name).suffix.lower() in VIDEO_EXTS
        )
        members = _limit_items(members, limit)
        limit_note = "all" if limit is None else str(limit)
        print(f"{dataset}: normalizing {len(members)} video members (limit={limit_note})")
        if dry_run:
            for index, member in enumerate(tqdm(members, desc=dataset, unit="video")):
                out = output_dir / f"{prefix}_{index:06d}_{_hash8(member)}.mp4"
                state.record(dataset, member, out, "planned", "dry run")
            return

        staging_dir = output_dir / ".staging"
        for index, member in enumerate(tqdm(members, desc=dataset, unit="video")):
            out = output_dir / f"{prefix}_{index:06d}_{_hash8(member)}.mp4"
            try:
                fileobj = archive.extractfile(member)
                if fileobj is None:
                    state.fail(dataset, member, "could not extract member", fail_fast)
                    continue
                tmp_in = _copy_stream_to_temp(fileobj, Path(member).suffix or ".mp4", staging_dir)
                try:
                    status, reason, frames = _normalize_video_file(
                        tmp_in,
                        out,
                        max_frames=max_frames,
                        min_frames=min_frames,
                        target_size=target_size,
                        fps=fps,
                        overwrite=overwrite,
                        dry_run=False,
                    )
                finally:
                    tmp_in.unlink(missing_ok=True)
                state.record(dataset, member, out, status, reason, frames)
                if status == "failed":
                    state.fail(dataset, member, reason, fail_fast)
            except Exception as exc:
                state.fail(dataset, member, str(exc), fail_fast)
        try:
            staging_dir.rmdir()
        except OSError:
            pass


def _read_hdtf_metadata(metadata_path: Path) -> set[str]:
    if not metadata_path.exists():
        return set()
    names: set[str] = set()
    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            for value in row.values():
                if not value:
                    continue
                value_path = Path(value)
                if value_path.suffix.lower() in VIDEO_EXTS:
                    names.add(value_path.name)
                    names.add(str(value_path).replace("\\", "/"))
    return names


def _normalize_zip_videos(
    zip_path: Path,
    metadata_path: Path,
    output_dir: Path,
    *,
    dataset: str,
    prefix: str,
    limit: int | None,
    max_frames: int,
    min_frames: int,
    target_size: int,
    fps: int,
    overwrite: bool,
    dry_run: bool,
    fail_fast: bool,
    state: RunState,
) -> None:
    if not zip_path.exists():
        state.fail(dataset, str(zip_path), "raw archive missing", fail_fast)
        return

    metadata_names = _read_hdtf_metadata(metadata_path)
    with zipfile.ZipFile(zip_path) as archive:
        members = [
            info.filename
            for info in archive.infolist()
            if not info.is_dir() and Path(info.filename).suffix.lower() in VIDEO_EXTS
        ]
        members = sorted(members)
        if metadata_names:
            preferred = [m for m in members if m in metadata_names or Path(m).name in metadata_names]
            if preferred:
                members = preferred
        members = _limit_items(members, limit)
        limit_note = "all" if limit is None else str(limit)
        print(f"{dataset}: normalizing {len(members)} video members (limit={limit_note})")
        if dry_run:
            for index, member in enumerate(tqdm(members, desc=dataset, unit="video")):
                out = output_dir / f"{prefix}_{index:06d}_{_hash8(member)}.mp4"
                state.record(dataset, member, out, "planned", "dry run")
            return

        staging_dir = output_dir / ".staging"
        for index, member in enumerate(tqdm(members, desc=dataset, unit="video")):
            out = output_dir / f"{prefix}_{index:06d}_{_hash8(member)}.mp4"
            try:
                with archive.open(member) as fileobj:
                    tmp_in = _copy_stream_to_temp(fileobj, Path(member).suffix or ".mp4", staging_dir)
                try:
                    status, reason, frames = _normalize_video_file(
                        tmp_in,
                        out,
                        max_frames=max_frames,
                        min_frames=min_frames,
                        target_size=target_size,
                        fps=fps,
                        overwrite=overwrite,
                        dry_run=False,
                    )
                finally:
                    tmp_in.unlink(missing_ok=True)
                state.record(dataset, member, out, status, reason, frames)
                if status == "failed":
                    state.fail(dataset, member, reason, fail_fast)
            except Exception as exc:
                state.fail(dataset, member, str(exc), fail_fast)
        try:
            staging_dir.rmdir()
        except OSError:
            pass


def _image_bytes_from_value(value: Any) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value
    if isinstance(value, bytearray | memoryview):
        return bytes(value)
    if isinstance(value, dict):
        for key in ("bytes", "data", "image", "jpg", "jpeg", "png"):
            extracted = _image_bytes_from_value(value.get(key))
            if extracted:
                return extracted
    return None


def _row_image_bytes(row: dict[str, Any]) -> bytes | None:
    for col in IMAGE_COLUMNS:
        if col in row:
            extracted = _image_bytes_from_value(row[col])
            if extracted:
                return extracted
    for value in row.values():
        extracted = _image_bytes_from_value(value)
        if extracted:
            return extracted
    return None


def _row_url(row: dict[str, Any]) -> str | None:
    for col in URL_COLUMNS:
        value = row.get(col)
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            return value
    for value in row.values():
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            return value
    return None


def _row_category(row: dict[str, Any]) -> str:
    for col in CATEGORY_COLUMNS:
        value = row.get(col)
        if value is None:
            continue
        # Hugging Face image datasets often store ClassLabel values as integers;
        # without the class-name mapping, treat these as unknown rather than
        # filtering every row out of Places365.
        if isinstance(value, int | float):
            continue
        text = str(value).strip()
        if text and not text.isdigit():
            return text
    return "unknown"


def _is_preferred_places_category(category: str) -> bool:
    cat = category.lower().replace("/", "_").replace("-", "_")
    if cat in PLACES_CATEGORY_EXACT:
        return True
    return any(cat.startswith(prefix) for prefix in PLACES_CATEGORY_PREFIXES)


def _write_reference_jpeg(image_bytes: bytes, output_path: Path, *, size: int) -> tuple[bool, str]:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
            tmp_out = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(tmp_out, format="JPEG", quality=95)
            ok, reason = _validate_image(tmp_out, size=size)
            if not ok:
                tmp_out.unlink(missing_ok=True)
                return False, reason
            _atomic_replace(tmp_out, output_path)
            return True, ""
    except Exception as exc:
        return False, str(exc)


def _validate_image(path: Path, *, size: int) -> tuple[bool, str]:
    from PIL import Image

    if not path.exists():
        return False, "missing"
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            if width != size or height != size:
                return False, f"expected {size}x{size}, got {width}x{height}"
            image.convert("RGB")
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def _parquet_rows(
    parquet_files: Iterable[Path], *, batch_size: int = 128
) -> Iterator[tuple[Path, int, dict[str, Any]]]:
    import pyarrow.parquet as pq

    for parquet_path in parquet_files:
        pf = pq.ParquetFile(parquet_path)
        row_index = 0
        for batch in pf.iter_batches(batch_size=batch_size):
            for row in batch.to_pylist():
                yield parquet_path, row_index, row
                row_index += 1


def _normalize_parquet_references(
    raw_dir: Path,
    output_dir: Path,
    *,
    dataset: str,
    prefix: str,
    reference_size: int,
    overwrite: bool,
    dry_run: bool,
    fail_fast: bool,
    state: RunState,
    places_filter: bool = False,
    download_urls: bool = False,
    request_timeout: float = 10.0,
    limit: int | None = None,
) -> None:
    if limit == 0:
        print(f"{dataset}: reference limit is 0; skipping")
        return
    parquet_files = sorted(raw_dir.rglob("*.parquet"))
    if not parquet_files:
        state.fail(dataset, str(raw_dir), "no parquet files found", fail_fast)
        return

    written_or_valid = 0
    inspected = 0
    url_only_rows = 0
    category_filtered_rows = 0
    total_rows = 0
    for parquet_path in parquet_files:
        try:
            import pyarrow.parquet as pq

            total_rows += pq.ParquetFile(parquet_path).metadata.num_rows
        except Exception:
            total_rows = 0
            break

    rows = _parquet_rows(parquet_files)
    progress = tqdm(rows, desc=dataset, total=total_rows or None, unit="row")
    for parquet_path, row_index, row in progress:
        if limit is not None and written_or_valid >= limit:
            break
        inspected += 1
        category = _row_category(row)
        if places_filter and category != "unknown" and not _is_preferred_places_category(category):
            category_filtered_rows += 1
            continue
        raw_id = f"{parquet_path.name}:{row_index}"
        out = output_dir / f"{prefix}_{_slug(category)}_{written_or_valid:04d}_{_hash8(raw_id)}.jpg"
        if out.exists() and not overwrite:
            ok, reason = _validate_image(out, size=reference_size)
            if ok:
                state.record(dataset, raw_id, out, "skipped", "existing valid output")
                written_or_valid += 1
                progress.set_postfix(produced=written_or_valid)
                continue
            state.record(dataset, raw_id, out, "invalid-existing", reason)
            continue
        if dry_run:
            state.record(dataset, raw_id, out, "planned", "dry run")
            written_or_valid += 1
            progress.set_postfix(produced=written_or_valid)
            continue

        image_bytes = _row_image_bytes(row)
        if image_bytes is None:
            url = _row_url(row)
            if url and download_urls:
                try:
                    with urllib.request.urlopen(url, timeout=request_timeout) as response:
                        image_bytes = response.read()
                except Exception as exc:
                    state.fail(dataset, raw_id, f"URL download failed: {exc}", fail_fast)
                    continue
            elif url:
                url_only_rows += 1
                continue
            else:
                continue

        ok, reason = _write_reference_jpeg(image_bytes, out, size=reference_size)
        if ok:
            state.record(dataset, raw_id, out, "written")
            written_or_valid += 1
            progress.set_postfix(produced=written_or_valid)
        else:
            state.fail(dataset, raw_id, reason, fail_fast)

    print(f"{dataset}: inspected {inspected} rows, produced/planned {written_or_valid} references")
    if category_filtered_rows:
        state.warn(f"{dataset}: filtered {category_filtered_rows} rows by category")
    if url_only_rows:
        state.warn(
            f"{dataset}: skipped {url_only_rows} URL-only rows; pass --download-laion-urls to fetch them"
        )


def _normalize_demo_videos(args: argparse.Namespace, state: RunState) -> None:
    if args.demo_source_dir is None:
        return
    source = Path(args.demo_source_dir)
    if not source.exists():
        state.fail("demo", str(source), "demo source dir missing", args.fail_fast)
        return
    videos = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    print(f"demo: found {len(videos)} videos")
    for index, video in enumerate(tqdm(videos, desc="demo", unit="video")):
        out = args.source_videos_dir / "demo" / f"demo_{index:04d}_{_slug(video.stem)}_{_hash8(str(video))}.mp4"
        status, reason, frames = _normalize_video_file(
            video,
            out,
            max_frames=args.demo_frames,
            min_frames=args.min_frames,
            target_size=args.target_size,
            fps=args.fps,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
        state.record("demo", str(video), out, status, reason, frames)
        if status == "failed":
            state.fail("demo", str(video), reason, args.fail_fast)


def _normalize_dir_videos(
    raw_dir: Path,
    output_dir: Path,
    *,
    dataset: str,
    prefix: str,
    limit: int | None,
    max_frames: int,
    min_frames: int,
    target_size: int,
    fps: int,
    overwrite: bool,
    dry_run: bool,
    fail_fast: bool,
    state: RunState,
) -> None:
    """Normalize a directory tree of video files into ``output_dir``.

    Generic ingest for the general video source families (UCF101, Kinetics,
    AIST++, Pexels, Pixabay, or any video-form dataset). Optional: if ``raw_dir``
    is absent the source is skipped with a warning, so runs without that dataset
    downloaded are unaffected.
    """
    if not raw_dir.exists():
        state.warn(f"{dataset}: raw dir missing ({raw_dir}); skipping")
        return

    videos = sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    rel_names = _limit_items([v.relative_to(raw_dir).as_posix() for v in videos], limit)
    selected = videos[: len(rel_names)]
    limit_note = "all" if limit is None else str(limit)
    print(f"{dataset}: normalizing {len(selected)} video files (limit={limit_note})")

    for index, video in enumerate(tqdm(selected, desc=dataset, unit="video")):
        rel = video.relative_to(raw_dir).as_posix()
        out = output_dir / f"{prefix}_{index:06d}_{_hash8(rel)}.mp4"
        try:
            status, reason, frames = _normalize_video_file(
                video,
                out,
                max_frames=max_frames,
                min_frames=min_frames,
                target_size=target_size,
                fps=fps,
                overwrite=overwrite,
                dry_run=dry_run,
            )
            state.record(dataset, rel, out, status, reason, frames)
            if status == "failed":
                state.fail(dataset, rel, reason, fail_fast)
        except Exception as exc:
            state.fail(dataset, rel, str(exc), fail_fast)


def _normalize_frame_folders(
    raw_dir: Path,
    output_dir: Path,
    *,
    dataset: str,
    prefix: str,
    limit: int | None,
    max_frames: int,
    min_frames: int,
    target_size: int,
    fps: int,
    overwrite: bool,
    dry_run: bool,
    fail_fast: bool,
    state: RunState,
) -> None:
    """Assemble per-clip image-sequence folders (DAVIS, YouTube-VOS) into videos.

    Each directory that directly contains image frames becomes one clip. Frames
    are read at ``target_size``, written to a temp mp4, then run through the same
    normalize/probe path as every other source. Optional: skipped with a warning
    if ``raw_dir`` is absent.
    """
    if not raw_dir.exists():
        state.warn(f"{dataset}: raw dir missing ({raw_dir}); skipping")
        return

    clip_dirs = sorted(
        {p.parent for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    )
    rel_names = _limit_items([d.relative_to(raw_dir).as_posix() for d in clip_dirs], limit)
    selected = clip_dirs[: len(rel_names)]
    limit_note = "all" if limit is None else str(limit)
    print(f"{dataset}: assembling {len(selected)} frame-folder clips (limit={limit_note})")

    staging_dir = output_dir / ".staging"
    for index, clip_dir in enumerate(tqdm(selected, desc=dataset, unit="clip")):
        rel = clip_dir.relative_to(raw_dir).as_posix()
        out = output_dir / f"{prefix}_{index:06d}_{_hash8(rel)}.mp4"
        images = sorted(
            p for p in clip_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if len(images) < min_frames:
            state.record(dataset, rel, out, "failed", f"only {len(images)} frames", len(images))
            state.fail(dataset, rel, f"only {len(images)} frames", fail_fast)
            continue
        if dry_run:
            state.record(dataset, rel, out, "planned", "dry run")
            continue
        if out.exists() and not overwrite:
            existing_ok, _reason, existing_frames = _probe_video(
                out, min_frames=min_frames, target_size=target_size
            )
            if existing_ok:
                state.record(dataset, rel, out, "skipped", "existing valid output", existing_frames)
                continue
        staging_dir.mkdir(parents=True, exist_ok=True)
        tmp_in = staging_dir / f"{prefix}_{index:06d}.mp4"
        try:
            frames = torch.stack([read_image(p, size=target_size) for p in images[:max_frames]])
            write_video_frames(frames, tmp_in, fps=fps)
            status, reason, n = _normalize_video_file(
                tmp_in,
                out,
                max_frames=max_frames,
                min_frames=min_frames,
                target_size=target_size,
                fps=fps,
                overwrite=overwrite,
                dry_run=False,
            )
            state.record(dataset, rel, out, status, reason, n)
            if status == "failed":
                state.fail(dataset, rel, reason, fail_fast)
        except Exception as exc:
            state.fail(dataset, rel, str(exc), fail_fast)
        finally:
            tmp_in.unlink(missing_ok=True)
    try:
        staging_dir.rmdir()
    except OSError:
        pass


def _normalize_general_sources(args: argparse.Namespace, state: RunState) -> None:
    """Ingest the general source families (WORKLOAD.md §2) per GENERAL_VIDEO_SOURCES."""
    for subdir, prefix, split, kind in GENERAL_VIDEO_SOURCES:
        out_dir = args.source_videos_dir / split
        limit = args.max_eval_videos if split == "eval" else args.max_train_videos
        frames = args.eval_frames if split == "eval" else args.train_frames
        handler = _normalize_frame_folders if kind == "frames" else _normalize_dir_videos
        handler(
            args.raw_root / subdir,
            out_dir,
            dataset=subdir,
            prefix=prefix,
            limit=limit,
            max_frames=frames,
            min_frames=args.min_frames,
            target_size=args.target_size,
            fps=args.fps,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            fail_fast=args.fail_fast,
            state=state,
        )


def _count_valid_videos(path: Path, *, min_frames: int, target_size: int) -> int:
    if not path.exists():
        return 0
    total = 0
    for video in path.rglob("*.mp4"):
        ok, _, _ = _probe_video(video, min_frames=min_frames, target_size=target_size)
        if ok:
            total += 1
    return total


def _count_valid_references(path: Path, *, size: int) -> int:
    if not path.exists():
        return 0
    total = 0
    for image in path.rglob("*"):
        if image.is_file() and image.suffix.lower() in IMAGE_EXTS:
            ok, _ = _validate_image(image, size=size)
            if ok:
                total += 1
    return total


def _eval_pair_missing_paths(data_root: Path) -> list[str]:
    eval_file = data_root / "eval_pairs.json"
    if not eval_file.exists():
        return []
    try:
        payload = json.loads(eval_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"{_rel(eval_file)} is invalid JSON: {exc}"]
    missing = []
    for pair in payload.get("pairs", []):
        pair_id = pair.get("id", "<unknown>")
        for key in ("source_video", "reference"):
            value = pair.get(key)
            if value and not (data_root.parent / value).exists():
                missing.append(f"{pair_id}: {key} missing: {value}")
    return missing


def _validate_layout(args: argparse.Namespace, state: RunState) -> dict[str, int]:
    train = _count_valid_videos(args.source_videos_dir / "train", min_frames=args.min_frames, target_size=args.target_size)
    eval_count = _count_valid_videos(args.source_videos_dir / "eval", min_frames=args.min_frames, target_size=args.target_size)
    demo = _count_valid_videos(args.source_videos_dir / "demo", min_frames=args.min_frames, target_size=args.target_size)
    refs = _count_valid_references(args.references_dir, size=args.reference_size)

    if train == 0:
        state.warn("no valid normalized training videos found")
    if eval_count < 30:
        state.warn(f"only {eval_count} valid eval videos found; expected at least 30")
    if refs < 50:
        state.warn(f"only {refs} valid references found; expected at least 50")
    if demo == 0:
        state.warn("no valid demo videos found; provide --demo-source-dir or copy team demos manually")
    for message in _eval_pair_missing_paths(args.data_root):
        state.warn(message)

    return {"train_videos": train, "eval_videos": eval_count, "demo_videos": demo, "references": refs}


def _write_manifest(args: argparse.Namespace, state: RunState, counts: dict[str, int]) -> None:
    if args.dry_run:
        print("Dry run: not writing normalization manifest")
        return
    manifest = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "args": state.args,
        "raw_inputs": {
            "celebv_hq": str(args.raw_root / "celebv-hq" / "videos.tar"),
            "hdtf_zip": str(args.raw_root / "hdtf" / "videos.zip"),
            "hdtf_metadata": str(args.raw_root / "hdtf" / "metadata.csv"),
            "places365_parquet_count": len(list((args.raw_root / "places365-256").rglob("*.parquet"))),
            "laion_parquet_count": len(list((args.raw_root / "laion-aes-475").rglob("*.parquet"))),
        },
        "outputs": counts,
        "records": [asdict(record) for record in state.records],
        "failures": state.failures,
        "warnings": state.warnings,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {_rel(args.manifest)}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--max-train-videos", type=int, default=None,
                   help="Optional cap on normalized training videos; omitted means no limit.")
    p.add_argument("--max-eval-videos", type=int, default=None,
                   help="Optional cap on normalized eval videos; omitted means no limit.")
    p.add_argument("--max-reference-pictures", type=int, default=None,
                   help="Optional cap on normalized reference pictures; omitted means no limit.")
    args = p.parse_args()

    args.data_root = args.data_root.resolve()
    args.raw_root = (args.data_root / "raw").resolve()
    args.source_videos_dir = (args.data_root / SOURCE_VIDEOS_DIR.name).resolve()
    args.references_dir = (args.data_root / REFERENCES_DIR.name).resolve()
    args.manifest = (args.data_root / "normalization_manifest.json").resolve()
    args.target_size = TRIPLET_TARGET_SIZE
    args.reference_size = TRIPLET_REFERENCE_SIZE
    args.fps = TRIPLET_FPS
    args.min_frames = TRIPLET_FRAMES
    args.train_frames = 120
    args.eval_frames = 120
    args.demo_frames = 120
    args.demo_source_dir = None
    args.download_laion_urls = False
    args.request_timeout = 10.0
    args.skip_videos = False
    args.skip_references = False
    args.skip_extra_sources = False
    args.dry_run = False
    args.validate_only = False
    args.overwrite = False
    args.fail_fast = False
    return args


def _args_for_manifest(args: argparse.Namespace) -> dict[str, Any]:
    out = vars(args).copy()
    for key, value in list(out.items()):
        if isinstance(value, Path):
            out[key] = str(value)
    return out


def main() -> None:
    args = _parse_args()
    state = RunState(
        args=_args_for_manifest(args), dry_run=args.dry_run, validate_only=args.validate_only
    )

    if args.validate_only:
        counts = _validate_layout(args, state)
        print_summary(counts, state)
        return

    if not args.skip_videos:
        _normalize_tar_videos(
            args.raw_root / "celebv-hq" / "videos.tar",
            args.source_videos_dir / "train",
            dataset="celebv-hq",
            prefix="celebv_hq",
            limit=args.max_train_videos,
            max_frames=args.train_frames,
            min_frames=args.min_frames,
            target_size=args.target_size,
            fps=args.fps,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            fail_fast=args.fail_fast,
            state=state,
        )
        _normalize_zip_videos(
            args.raw_root / "hdtf" / "videos.zip",
            args.raw_root / "hdtf" / "metadata.csv",
            args.source_videos_dir / "eval",
            dataset="hdtf",
            prefix="hdtf",
            limit=args.max_eval_videos,
            max_frames=args.eval_frames,
            min_frames=args.min_frames,
            target_size=args.target_size,
            fps=args.fps,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            fail_fast=args.fail_fast,
            state=state,
        )
        _normalize_demo_videos(args, state)
        if not args.skip_extra_sources:
            _normalize_general_sources(args, state)

    if not args.skip_references:
        _normalize_parquet_references(
            args.raw_root / "places365-256",
            args.references_dir,
            dataset="places365",
            prefix="places365",
            reference_size=args.reference_size,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            fail_fast=args.fail_fast,
            state=state,
            places_filter=True,
            limit=args.max_reference_pictures,
        )
        if args.max_reference_pictures is None:
            laion_reference_limit = None
        else:
            normalized_references = sum(
                1
                for record in state.records
                if record.dataset in {"places365", "laion-aes-475"}
                and record.status in {"planned", "skipped", "written"}
            )
            laion_reference_limit = max(0, args.max_reference_pictures - normalized_references)
        _normalize_parquet_references(
            args.raw_root / "laion-aes-475",
            args.references_dir,
            dataset="laion-aes-475",
            prefix="laion_aes",
            reference_size=args.reference_size,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            fail_fast=args.fail_fast,
            state=state,
            places_filter=False,
            download_urls=args.download_laion_urls,
            request_timeout=args.request_timeout,
            limit=laion_reference_limit,
        )

    counts = _validate_layout(args, state) if not args.dry_run else _dry_run_counts(state)
    print_summary(counts, state)
    _write_manifest(args, state, counts)


def _dry_run_counts(state: RunState) -> dict[str, int]:
    return {
        "train_videos": sum(1 for r in state.records if r.dataset == "celebv-hq"),
        "eval_videos": sum(1 for r in state.records if r.dataset == "hdtf"),
        "demo_videos": sum(1 for r in state.records if r.dataset == "demo"),
        "references": sum(1 for r in state.records if r.dataset in {"places365", "laion-aes-475"}),
    }


def print_summary(counts: dict[str, int], state: RunState) -> None:
    print()
    print("Normalization summary")
    print("---------------------")
    print(f"source_videos/train: {counts.get('train_videos', 0)} valid/planned mp4")
    print(f"source_videos/eval:  {counts.get('eval_videos', 0)} valid/planned mp4")
    print(f"source_videos/demo:  {counts.get('demo_videos', 0)} valid/planned mp4")
    print(f"references:          {counts.get('references', 0)} valid/planned images")
    print(f"failures:            {len(state.failures)}")
    print(f"warnings:            {len(state.warnings)}")


if __name__ == "__main__":
    main()
