# Next iteration — make the illusion natural and coherent

## Status

The full pipeline runs end-to-end (source video + prompt + τ → output video).
That is the starting point, not the finish line. Three problems are visible by eye
in the current demo.

## Problems observed

1. **The dog is ill-shaped.** On some frames it does not read as a dog at all.
2. **No semantic consistency / no story.** Even when individual frames look like a
   dog, the video does not hang together: it plays like a random concatenation of
   dog pictures placed where cxk is. The background also keeps changing and is
   monotone, with no narrative.
3. **The mask is too strong (the core misunderstanding of "illusion").**

   Look at `demo/Dalmatian.png`. Why does it read as a dog in a *natural* pose up
   close, yet still resolve into Cai Xukun from afar? Because the illusion reuses
   the dog's own features: cxk's head becomes one flicked-up black ear, his body
   becomes the dog's facial streak, his feet become a black streak on the dog's
   body. The source is suggested, not copied.

   Our white, hard-bounded binary mask does the opposite. It forces the dog into cxk's literal pose —
   white belly facing the viewer, two white legs standing awkwardly apart, exactly
   how cxk stands. That is not a natural dog.

   **Key principle:** an illusion does **not** fully represent the hidden subject.
   The hidden subject is a *ghost* — transparent, seen-through, far vaguer than a
   silhouette. It should bias the coarse structure, not dictate the pose.

## The two focuses for this iteration

### 1. Diversity of "mask" (the control signal)

The binary mask makes the illusion rigid: the dog is forced onto cxk's exact pose
and motion, producing a stiff, unnatural result. Replace/augment it with control
signals that capture the *essence* of the motion without over-constraining shape:

- **Color** — note the Dalmatian is black-and-white *because cxk wears a
  black-and-white outfit*. Source color/luminance can carry the hidden structure
  far more gently than a hard mask.
- **Keypoints / coarse pose** — sparse, suggestive rather than a filled region.
- Other low-/mid-frequency representations that hint at structure without carving
  a body outline.

Goal: the hidden subject biases coarse structure softly (the "ghost"), leaving the
generator free to render a *natural* dog.

### 2. Semantic consistency

The output must read as a clear story told by the text prompt — subject **and**
background. The background is part of the illusion, not filler:

- A coherent, prompt-consistent scene over the whole clip (no monotone, no
  per-window drift).
- The background can *carry* the hidden structure while keeping the surface
  natural. Example: a prompt of a scene with **pavilions** could let the pavilions
  implicitly form the hidden person's body — the facade stays natural while the
  illusion lives in the layout.

## How to evaluate

- **Do not judge from a single sweep image.** Snapshot frames at regular intervals
  (every few frames, frequently) and inspect whether the video is actually
  improving across the change.
- **Delete all snapshot/test artifacts once they've served their purpose.**

## Method priority

1. **Training-free first.** Add techniques, algorithms, or additional pretrained
   models if needed. Search GitHub, Hugging Face, and arXiv for state-of-the-art in
   **video generation, video editing, and video inpainting**, and adopt what fits.
2. **Fine-tuning only if training-free cannot deliver.** First decide what training
   *objective* would satisfy the demands above. Any training is **bounded by time
   and GPU budget** — keep it short and justified.

## Autopilot rules (unchanged)

- Run `gpustat` before **every** GPU run; launch only on a near-idle GPU.
- Use parallelism if you run training.
- Commit on important changes.
