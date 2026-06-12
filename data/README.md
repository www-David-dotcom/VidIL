# `data/` — input data and intermediate artifacts

Most subdirectories are gitignored. `eval_pairs.json` is committed; `references/` holds generated or hand-curated reference images and is ignored except for `.gitkeep`.

## Layout

```
data/
├── eval_pairs.json              COMMITTED.  General (source_video, reference, prompt, α) pairs; v2 frozen on the cluster.
├── references/                  gitignored. Generated/curated reference images at 1024×1024.
├── source_videos/               gitignored.  Pulled by scripts/download_data.sh.
│   ├── train/                       general families (action/dance, scene) + optional face subset.
│   ├── eval/                        clips referenced by eval_pairs.json (general families).
│   └── demo/                        Self-recorded + canonical (cxk_basketball.mp4).
├── structures/                  gitignored.  S(x_t) tensors, one per clip.
│   └── {clip_id}.pt                 (T, 5, H, W) tensors — schema in src/contracts.py.
└── training_triplets/           gitignored.  Webdataset shards produced by data factory.
    └── shard-{i:06d}.tar
```

## Contracts (all defined in `src/contracts.py`)

### Structure tensor — `structures/{clip_id}.pt`
- Shape `(T, 5, H, W)`, dtype `float32`, range `[0, 1]`.
- Channel order is fixed; see `src.contracts.STRUCTURE_CHANNELS`.
- Channel 4 (`landmark_heatmap`) is an optional, face-conditional cue: **zeros** when no face is detected.

### Training triplet shard — `training_triplets/shard-{i:06d}.tar`
- Webdataset format. Each sample contains:
  - `{key}.structure.pt`   — `(T, 5, H, W)` tensor (Contract above).
  - `{key}.reference.jpg`  — RGB JPEG, 1024×1024.
  - `{key}.alpha.txt`      — one float in `[0, 1]`.
  - `{key}.target.mp4`     — H.264, 24 fps, 16 frames at 512×512 — the teacher's output.
  - `{key}.flow.pt`        — `(T-1, 2, H, W)` RAFT forward optical flow from the source clip, channel 0 = dx and channel 1 = dy in pixels.
- See `src.contracts.TripletSample` for the deserialized type.

### Eval pair — `eval_pairs.json`
A general (v2) eval set built by `scripts/make_eval_pairs.py`, which selects clips
round-robin across the source families (human_action / animal_object_scene /
curated_stock / optional face_subset). Frozen on the cluster after
`normalize_data` populates `source_videos/eval` and `references`. Schema:

```json
{
  "version": 2,
  "frozen": false,
  "families": [],
  "pairs": [
    {
      "id": "cxk_dalmatian",
      "source_video": "demo/cxk_basketball.mp4",
      "reference": "demo/Dalmatian.png",
      "prompt": "a black-and-white dotted dog playing, running, jumping outdoors",
      "alpha": 0.5,
      "tags": ["canonical", "person_to_animal"]
    }
  ]
}
```

After freeze, **never re-roll a broken pair** — replace it with a deterministic substitute and document the substitution.

## Download

```bash
bash scripts/download_data.sh
```

On Windows PowerShell, run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/download_data.ps1
```

Pulls (see `scripts/download_data.sh` for the full set and best-effort handling):
- General source families — DAVIS + a UCF101 subset (others print manual instructions): action/dance, animal/object/scene, curated stock
- Optional face subset — `SwayStar123/CelebV-HQ`, `vinthony/HDTF` (talking-head; landmark channel helps)
- `ljnlonoljpiljm/places365-256px` (scene references)
- `laion/aesthetics_v2_4.75` (high-aesthetic refs)
