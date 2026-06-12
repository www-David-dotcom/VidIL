# Temporal Hidden-Subject Illusion

**Video-Conditioned, Reference-Guided Hidden-Image Generation**

**Project proposal for Multimodal Deep Learning**  
**Team size:** 3 sophomore students  
**Duration:** 3 weeks  
**Date:** May 20, 2026

## 1. Motivation
![CXK-DOG](assets/cxk-dog.jpeg)
Optical illusions are interesting because they expose a gap between low-level visual signals and high-level perception. A single image can be interpreted differently depending on distance, blur, rotation, frequency band, or prior expectation. Recent diffusion-based illusion systems such as [Visual Anagrams](https://arxiv.org/abs/2311.17919), [Diffusion Illusions](https://arxiv.org/abs/2312.03817), [Factorized Diffusion](https://arxiv.org/abs/2404.11615), [PTDiffusion](https://arxiv.org/abs/2503.06186), and [LookingGlass](https://arxiv.org/abs/2504.08902) show that pretrained generative models can create images with multiple perceptual interpretations.

However, most existing illusion generation work is image-level. Our project targets a less explored setting: **video-conditioned hidden-image illusion generation**. Given a short source video of essentially any subject — a person in motion, an animal, or a multi-subject scene — and a single reference image such as a town, forest, dotted dog, or landscape, the system should generate a video where every frame looks like the reference domain while implicitly preserving the source subject's pose, silhouette, and motion trajectory. The canonical example hides a clip of Cai Xukun playing basketball inside a Dalmatian whose motion silhouettes his moves; faces are one supported case (via an optional landmark cue), not the definition of the task.

This is a natural multimodal learning problem because the system must combine:

- **Video:** source subject motion, pose, trajectory, temporal continuity.
- **Image:** reference appearance, texture, object vocabulary, color palette.
- **Text:** optional prompt describing the desired visual domain and illusion subtlety.
- **Vision structure:** landmarks, edges, silhouettes, depth, semantic masks.
- **Diffusion generation:** controlled image synthesis plus video consistency.

The project is also visually compelling: a successful result is easy to understand, easy to present, and can be evaluated both quantitatively and by human perception.

## 2. Problem Statement

### 2.1 Input

The system receives:

1. A short source video \(V = \{x_1, x_2, ..., x_T\}\), where each \(x_t\) contains one or more salient subjects (a person, an animal, an object) and, optionally, distinctive background structure. Faces are supported but not required.
2. A reference image \(R\), such as a panoramic town, forest, dotted dog, stone wall, flower field, or other visually rich image.
3. Optional text prompt \(P\), such as "a panoramic town landscape", "a dotted dog illustration", or "a forest scene with natural lighting".
4. A hiddenness control parameter \(\alpha\), where low \(\alpha\) means the hidden subject is subtle and high \(\alpha\) means it is more recognizable.

### 2.2 Output Expectations

The output is a video \(\hat{V} = \{\hat{y}_1, \hat{y}_2, ..., \hat{y}_T\}\) satisfying the following expectations:

- **Reference-domain appearance:** each frame should look like it belongs to the visual domain of \(R\); a standalone observer of any single frame should describe it as the reference subject, not as a contorted shape.
- **Hidden subject structure:** when viewed globally, blurred, downsampled, or from a distance, each frame should reveal the pose/silhouette/trajectory of the corresponding source frame's subject.
- **Temporal consistency:** consecutive frames should not flicker heavily; background elements, colors, and illusion patterns should evolve smoothly.
- **Controllable subtlety:** users should be able to trade off reference realism against hidden-structure recognizability.
- **Short-video feasibility:** the expected demo target is 5-10 seconds at 512-768 px resolution, not arbitrary long HD video.

### 2.3 Formal Objective

Let \(S(x_t)\) be the hidden structure extracted from source frame \(x_t\), such as landmarks, silhouette, Canny edges, or depth. Let \(E_R(R)\) be a reference embedding from CLIP, DINOv2, or IP-Adapter. Let \(F_{t \to t+1}\) be optical flow between neighboring source frames.

We want to generate \(\hat{y}_t\) such that:

\[
\hat{y}_t = G(S(x_t), E_R(R), P, \alpha)
\]

and approximately optimize:

\[
\mathcal{L} =
\lambda_{struct}\mathcal{L}_{struct}(D(\hat{y}_t), S(x_t))
+ \lambda_{ref}\mathcal{L}_{ref}(E(\hat{y}_t), E_R(R))
+ \lambda_{temp}\mathcal{L}_{temp}(\hat{y}_{t+1}, W(\hat{y}_t, F_{t \to t+1}))
+ \lambda_{qual}\mathcal{L}_{quality}
\]

where \(D\) is a detector used to recover hidden structure from the generated image, \(E\) is a visual encoder, and \(W\) is optical-flow warping. In practice, we will not train a large diffusion model from scratch. Instead, we will use pretrained diffusion models and implement this objective through conditioning, keyframe propagation, and optional latent/frame refinement.

## 3. Related Current Work

### 3.1 Optical Illusion and Hidden-Image Generation

| Work | Type | Key idea | Relevance to our project |
|---|---|---|---|
| [Visual Anagrams: Generating Multi-View Optical Illusions with Diffusion Models](https://arxiv.org/abs/2311.17919), [GitHub](https://github.com/dangeng/visual_anagrams) | Paper + repo | Uses off-the-shelf diffusion models to create images that change identity under transformations such as rotation, flip, color inversion, and pixel permutation. | Strong conceptual basis for diffusion-generated illusions. Static images only. |
| [Diffusion Illusions: Hiding Images in Plain Sight](https://arxiv.org/abs/2312.03817), [project page](https://diffusionillusions.com/) | Paper + project | Optimizes "prime" images so that arranged/processed views reveal hidden prompts or images. | Closest to hidden-image illusion generation, but not video-conditioned. |
| [Factorized Diffusion: Perceptual Illusions by Noise Decomposition](https://arxiv.org/abs/2404.11615), [GitHub/readme in visual_anagrams repo](https://github.com/dangeng/visual_anagrams) | Paper + repo | Controls different image components such as frequency bands, grayscale/color, or motion blur components using diffusion sampling. | Useful for "hidden face appears when blurred/downsampled" variants. |
| [PTDiffusion: Free Lunch for Generating Optical Illusion Hidden Pictures with Phase-Transferred Diffusion Model](https://arxiv.org/abs/2503.06186) | Paper | Training-free hidden-art synthesis using phase transfer in diffusion features. Includes hiddenness control. | Very relevant to our "hidden subject in landscape" objective; our novelty is temporal extension. |
| [LookingGlass: Generative Anamorphoses via Laplacian Pyramid Warping](https://arxiv.org/abs/2504.08902), [Disney Research page](https://studios.disneyresearch.com/2025/06/09/lookingglass-generative-anamorphoses-via-laplacian-pyramid-warping/) | Paper + project | Generates anamorphic illusions with frequency-aware warping and latent rectified flow models. | Suggests useful multi-scale/frequency design for hidden structure. Static image focus. |
| [Generative Phomosaic: Structure-Aligned Personalized Diffusion](https://arxiv.org/abs/2604.06989), [project page](https://robot0321.github.io/GenerativePhotomosaic/index.html) | Paper + project | Generates photomosaic-style images aligned with target structure and personalized reference content. | Extremely related for "reference image reorganized to form a face"; as of May 20, 2026, code appears not broadly available. |
| [QR Code Monster ControlNet](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster) | Pretrained model | ControlNet trained to hide QR-like structural patterns inside natural images. | Practical hidden-structure model to test quickly; can be repurposed for face silhouettes or landmark maps. |
| [Arcimboldo portraits](https://www.nga.gov/exhibitions/arcimboldo-1526-1593-nature-and-fantasy) | Art-history precedent | Portraits composed from fruits, flowers, books, or other objects. | Artistic ancestor of "object domain forms a face." |

### 3.2 Controlled Image Diffusion

| Work | Type | Key idea | Relevance |
|---|---|---|---|
| [ControlNet](https://arxiv.org/abs/2302.05543), [GitHub](https://github.com/lllyasviel/ControlNet) | Paper + repo | Adds spatial controls such as Canny edges, depth, segmentation, normals, and pose to pretrained diffusion models. | Main structure-control mechanism for face landmarks, silhouette, depth, or edges. |
| [IP-Adapter](https://arxiv.org/abs/2308.06721), [GitHub](https://github.com/tencent-ailab/IP-Adapter), [Hugging Face](https://huggingface.co/h94/IP-Adapter) | Paper + repo + model | Lightweight image-prompt adapter with decoupled cross-attention for reference-image conditioning. | Main reference-image conditioning mechanism. |
| [T2I-Adapter](https://arxiv.org/abs/2302.08453), [GitHub](https://github.com/TencentARC/T2I-Adapter) | Paper + repo | Adds controllable guidance to text-to-image diffusion using adapters. | Alternative to ControlNet if memory or model compatibility becomes difficult. |
| [GLIGEN](https://arxiv.org/abs/2301.07093), [GitHub](https://github.com/gligen/GLIGEN) | Paper + repo | Grounded generation with region/layout control. | Optional region-level object placement if we map eyes/mouth to windows/roads/trees. |
| [Stable Diffusion XL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | Pretrained model | High-quality text-to-image latent diffusion base model. | Strong image generator if hardware supports SDXL plus ControlNet/IP-Adapter. |
| [Stable Diffusion 1.5](https://huggingface.co/runwayml/stable-diffusion-v1-5) | Pretrained model | Widely supported diffusion base model. | Practical fallback because most ControlNet/IP-Adapter/QR-Monster checkpoints support SD1.5. |
| [ControlNet Canny SD1.5](https://huggingface.co/lllyasviel/control_v11p_sd15_canny) | Pretrained model | Canny-edge-conditioned Stable Diffusion. | Good baseline for hidden subject edge maps. |
| [ControlNet Depth SD1.5](https://huggingface.co/lllyasviel/sd-controlnet-depth) | Pretrained model | Depth-conditioned Stable Diffusion using MiDaS-style depth. | Useful for profile/face geometry preservation. |
| [ControlNet OpenPose SD1.5](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose) | Pretrained model | Pose-conditioned Stable Diffusion. | Useful if using upper-body/profile pose, less direct for detailed face landmarks. |
| [ControlNet OpenPose SDXL](https://huggingface.co/thibaud/controlnet-openpose-sdxl-1.0) | Pretrained model | SDXL-compatible OpenPose ControlNet. | Optional higher-quality path if SDXL runtime is stable. |

### 3.3 Temporally Consistent Video Generation and Editing

| Work | Type | Key idea | Relevance |
|---|---|---|---|
| [Rerender A Video](https://arxiv.org/abs/2306.07954), [GitHub](https://github.com/williamyang1991/Rerender_A_Video) | Paper + repo | Keyframe translation plus temporal-aware patch matching and blending for coherent video-to-video translation. | Best practical template for our temporal module. |
| [TokenFlow](https://arxiv.org/abs/2307.10373), [GitHub](https://github.com/omerbt/TokenFlow) | Paper + repo | Uses consistent diffusion features across frames for video editing. | Strong feature-propagation baseline; more complex but valuable if time allows. |
| [Text2Video-Zero](https://arxiv.org/abs/2303.13439), [GitHub](https://github.com/Picsart-AI-Research/Text2Video-Zero) | Paper + repo | Zero-shot video generation from text-to-image diffusion models using motion dynamics and cross-frame attention. | Useful reference for no-training video diffusion adaptation. |
| [FateZero](https://github.com/ChenyangQiQi/FateZero) | Repo | Zero-shot text-based video editing using attention fusion and spatial-temporal attention. | Related to preserving structure and motion during video editing. |
| [Video-P2P](https://github.com/dvlab-research/Video-P2P) | Repo | Video editing with cross-attention control. | Useful baseline for prompt-to-prompt style control over videos. |
| [Tune-A-Video](https://github.com/showlab/Tune-A-Video) | Repo | One-shot tuning of image diffusion models for text-to-video generation. | More training-heavy; possible reference but likely too slow for 3 weeks. |
| [vid2vid-zero](https://github.com/baaivision/vid2vid-zero) | Repo | Zero-shot video editing using off-the-shelf image diffusion models. | Useful for a simpler training-free video editing baseline. |
| [Dreamix](https://arxiv.org/abs/2302.01329), [project page](https://dreamix-video-editing.github.io/) | Paper + project | General text-guided video editing with a video diffusion model and input-video fidelity. | Important high-level precedent, but likely not directly reusable because full code/pretrained editing stack is not the easiest course-project path. |
| [AnyV2V](https://arxiv.org/abs/2403.14468), [GitHub](https://github.com/TIGER-AI-Lab/AnyV2V) | Paper + repo | Tuning-free video-to-video editing by editing a first frame and using image-to-video generation with temporal feature injection. | Relevant alternative temporal strategy: first create a good hidden-illusion keyframe, then propagate/edit video from it. |
| [StableVideo](https://arxiv.org/abs/2308.09592), [GitHub](https://github.com/rese1f/StableVideo) | Paper + repo | Text-driven consistency-aware diffusion video editing using temporal consistency mechanisms. | Useful comparison for temporal consistency and keyframe/atlas-based thinking. |
| [Synchronized Multi-Frame Diffusion for Video Stylization](https://arxiv.org/abs/2311.14343) | Paper | Denoises multiple frames together to improve stylized video detail and consistency. | Suggests a possible stretch goal: generate small frame windows jointly instead of one frame at a time. |
| [EbSynth](https://github.com/jamriska/ebsynth) | Repo/tool | Propagates stylized keyframes through video using example-based synthesis. | Practical non-diffusion fallback for temporal propagation. |

### 3.4 Classical and Neural Style Transfer Baselines

| Work | Type | Key idea | Relevance |
|---|---|---|---|
| [A Neural Algorithm of Artistic Style](https://arxiv.org/abs/1508.06576) | Paper | Separates content and style representations in CNN feature space. | Minimal baseline: transfers reference style but does not create hidden structural illusion. |
| [Artistic Style Transfer for Videos](https://arxiv.org/abs/1604.08610), [GitHub](https://github.com/manuelruder/artistic-videos) | Paper + repo | Adds temporal constraints to neural style transfer using optical flow. | Useful baseline and source of temporal-loss ideas. |
| [Fast Artistic Videos](https://github.com/manuelruder/fast-artistic-videos) | Repo | Fast video style transfer with temporal consistency. | Good low-compute baseline against diffusion methods. |
| [AdaIN](https://arxiv.org/abs/1703.06868), [GitHub](https://github.com/xunhuang1995/AdaIN-style) | Paper + repo | Arbitrary style transfer by aligning feature statistics. | Easy baseline for "reference image controls appearance" without hidden illusion. |

### 3.5 Structure Extraction, Segmentation, and Evaluation Tools

| Tool/model | Link | Use in our project |
|---|---|---|
| MediaPipe Face Landmarker | [Google AI Edge docs](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | Extract 478 3D face landmarks, blendshapes, and face transformations from video frames. |
| RAFT optical flow | [GitHub](https://github.com/princeton-vl/RAFT) | Estimate frame-to-frame flow for temporal warping and flicker evaluation. |
| MiDaS depth | [GitHub](https://github.com/isl-org/MiDaS) | Extract monocular depth maps for ControlNet depth guidance. |
| Segment Anything (SAM) | [GitHub](https://github.com/facebookresearch/segment-anything) | Extract or refine subject masks and reference-image object regions. |
| SAM 2 | [GitHub](https://github.com/facebookresearch/sam2) | Video-aware segmentation/tracking for source masks or temporal masks. |
| Grounding DINO | [GitHub](https://github.com/IDEA-Research/GroundingDINO) | Open-vocabulary object detection for reference-image regions such as windows, trees, road, sky, dog spots. |
| CLIP | [GitHub](https://github.com/openai/CLIP) | Reference-domain similarity and prompt alignment metric. |
| DINOv2 | [GitHub](https://github.com/facebookresearch/dinov2) | Perceptual/reference similarity metric less tied to text prompts. |
| OpenCV Canny | [OpenCV docs](https://docs.opencv.org/) | Baseline edge extraction for source-frame hidden structure. |

### 3.6 Candidate Datasets

We do not need to train a large model, but datasets are useful for testing, selecting source videos, and building evaluation cases.

| Dataset | Link | Use |
|---|---|---|
| VoxCeleb2 | [Oxford VGG page](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox2.html) | Large-scale face/talking video source; access restrictions mean we may use only allowed samples or alternatives. |
| CelebV-HQ | [project page](https://celebv-hq.github.io/) | High-quality celebrity face videos with attributes; good for controlled face/profile examples if accessible. |
| TalkingHead-1KH | [GitHub](https://github.com/tcwang0509/TalkingHead-1KH) | Talking-head video clips; useful for face motion and profile tests. |
| MEAD | [project page](https://wywu.github.io/projects/MEAD/MEAD.html) | Emotional talking-face videos; useful for mouth/expression motion. |
| DAVIS | [project page](https://data.vision.ee.ethz.ch/cvl/DAVIS/) | Video object segmentation benchmark; useful for general temporal consistency tests. |
| YouTube-VOS | [project page](https://youtube-vos.org/) | Video object segmentation; useful if testing non-face silhouettes. |
| Places365 | [MIT CSAIL page](http://places2.csail.mit.edu/) | Landscape/town/scene reference images. |
| ADE20K | [MIT CSAIL page](https://ade20k.csail.mit.edu/) | Scene images and segmentation labels; useful for town/forest/object-part reference analysis. |
| COCO-Stuff | [GitHub](https://github.com/nightrome/cocostuff) | Stuff/thing segmentation categories for reference-image object vocabulary. |
| Personal captured videos/images | Team-owned data | Recommended for demo reliability and consent. |

## 4. Proposed Model Architecture

![Temporal Hidden-Subject Illusion architecture](assets/temporal_hidden_portrait_architecture.png)

### 4.1 Overview

The proposed system is a **training-free or lightweight-tuning pipeline** built from pretrained multimodal models. We avoid training a full video diffusion model from scratch. Instead, we combine:

1. **Source video structure extraction**
2. **Reference image encoding**
3. **Controlled hidden-illusion diffusion**
4. **Temporal propagation and smoothing**
5. **Evaluation and ablation**

The architecture is modular so that each component can be implemented and tested independently.

### 4.2 Module A: Source Video Structure Extraction

For each input frame \(x_t\), we compute a fixed-schema, content-agnostic structure stack:

- **Subject mask:** a general silhouette from SAM 2 seeded by Grounding DINO open-vocabulary detection (`person . animal . prominent object`), not face-specific.
- **Canny/HED edges:** low-level outline structure, including background.
- **Depth map:** MiDaS depth or ControlNet depth preprocessor.
- **Low-frequency luminance map:** blurred grayscale frame, the channel most responsible for the "squint and see the source" effect.
- **Optional face landmarks:** MediaPipe Face Landmarker, populated only when a face is detected and zeroed otherwise, so the schema is well defined on non-face clips (a running dog, a landscape).

These maps become the hidden information that the generated output should contain. We will test which representation gives the best illusion: landmarks may be too sparse, while blurred silhouettes may better produce "hidden subject from far away" effects.

### 4.3 Module B: Reference Image Encoder

The reference image \(R\) is encoded in three complementary ways:

- **Global reference embedding:** IP-Adapter encodes the reference image into image-prompt features.
- **CLIP/DINO embedding:** used for evaluation and optional reference-similarity scoring.
- **Optional semantic regions:** Grounding DINO + SAM can identify reference objects such as buildings, trees, windows, roads, sky, or dog spots.

The basic version only uses IP-Adapter. The extended version uses object regions to create prompts such as "town landscape with windows forming dark eye regions and road forming mouth curve."

### 4.4 Module C: Hidden-Illusion Diffusion Generator

For frame \(t\), the generator receives:

- text prompt \(P\)
- reference image embedding \(E_R(R)\)
- structure control map \(S(x_t)\)
- hiddenness control \(\alpha\)
- optional previous-frame latent or keyframe reference

The first implementation will use Stable Diffusion 1.5 or SDXL with:

- IP-Adapter for reference-image conditioning
- ControlNet Canny/depth/openpose or QR-Monster ControlNet for hidden structure
- prompt templates for the reference domain

The hiddenness parameter \(\alpha\) can be implemented through:

- ControlNet conditioning scale
- denoising strength
- QR-Monster/control map contrast
- low-frequency structure strength
- optional latent blending with a blurred source structure map

Expected baseline variants:

1. **Naive frame-by-frame generation:** independent ControlNet + IP-Adapter per frame.
2. **Keyframe generation:** generate every \(K\)-th frame with stronger diffusion; propagate intermediate frames.
3. **Temporal hidden-illusion generation:** keyframe generation plus optical-flow warping, latent/feature propagation, and blending.

### 4.5 Module D: Temporal Consistency

We will implement a practical temporal module inspired by Rerender A Video:

1. Select keyframes at fixed interval \(K\), e.g., every 8 or 12 frames.
2. Generate high-quality illusion keyframes using the diffusion generator.
3. Estimate optical flow between source frames using RAFT or a lighter flow model.
4. Warp generated keyframes to intermediate frames.
5. Blend warped frames with lower-strength diffusion refinements.
6. Apply temporal smoothing in color/latent/perceptual space.

If time allows, we will test TokenFlow-like feature propagation, but the minimum viable temporal system should use keyframes + optical flow + blending because it is simpler and reliable.

### 4.6 Module E: Evaluation

We will evaluate both perceptual and technical goals:

- **Hidden-structure similarity:** compare extracted landmarks/edges/silhouette from output with source structure.
- **Reference similarity:** CLIP/DINO similarity between output frames and reference image.
- **Temporal flicker:** measure difference between \(\hat{y}_{t+1}\) and optical-flow-warped \(\hat{y}_t\).
- **Ablation comparison:** frame-by-frame generation vs temporal method; with/without IP-Adapter; with/without QR-Monster/hidden structure; different hiddenness values.
- **Small human study:** ask viewers whether each output looks like the reference domain and whether they can detect the hidden source subject.

## 5. Proposed Technical Contributions

The project should not claim to invent diffusion illusions from scratch. Instead, the contribution is:

1. **Video extension of static hidden-image diffusion illusions.**
2. **Reference-image-conditioned hidden-subject generation.**
3. **Temporal consistency strategy for hidden structures.**
4. **Hiddenness-control ablation.**
5. **Evaluation protocol for illusion quality, reference faithfulness, and flicker.**

This is technical enough for a Multimodal Deep Learning course because it combines video processing, image-conditioned diffusion, structure-guided generation, temporal modeling, and multimodal evaluation.

## 6. Feasibility and Risks

### 6.1 Feasible in Three Weeks

Feasible target:

- 5-10 second clips.
- 512-768 px frames.
- 2-4 reference domains, such as town, forest, dotted dog, stone wall.
- 2-3 source videos with consent.
- Pretrained models only, with optional lightweight tuning.
- Clear baseline and ablation results.

### 6.2 Major Risks

| Risk | Why it matters | Mitigation |
|---|---|---|
| Frame flicker | Independent diffusion per frame will flicker heavily. | Use keyframes, optical-flow warping, fixed seeds, latent reuse, and temporal smoothing. |
| Subject becomes too obvious | Output may look like a normal stylization, not an illusion. | Use low-frequency/blurred structure, lower ControlNet scale, and hiddenness sweep. |
| Reference image ignored | Diffusion may follow the face too strongly and lose the town/dog style. | Increase IP-Adapter weight, use reference-specific prompts, and evaluate CLIP/DINO similarity. |
| Hidden subject not recognizable | Output may look like random landscape. | Increase structure control, test silhouette/depth instead of sparse landmarks. |
| Model integration overhead | Diffusers + ControlNet + IP-Adapter + video code can be fragile. | Start with SD1.5 and simple ControlNet; add SDXL only after baseline works. |
| Dataset/access issues | Some datasets restrict downloads. | Use team-recorded videos and public/royalty-free reference images first. |

## 7. Division of Work: 3 People, 3 Weeks

The demo video editing is not counted as technical work. All three members participate in model/pipeline/evaluation implementation.

### Person A: Structure Extraction and Hidden-Control Design

**Main responsibility:** convert source video frames into usable hidden-structure conditions.

Week 1:

- Implement video frame extraction and reassembly.
- Implement MediaPipe face landmark extraction.
- Implement Canny/HED edge maps and blurred low-frequency luminance maps.
- Produce a structure-map dataset for sample videos.

Week 2:

- Compare landmark, silhouette, edge, depth, and blurred-map controls.
- Implement hiddenness parameter \(\alpha\) for control-map strength/contrast.
- Build scripts to visualize source frame, structure map, and generated output side by side.

Week 3:

- Run structure ablations.
- Measure hidden-structure similarity.
- Prepare technical analysis of which structure representation works best.

### Person B: Reference-Conditioned Diffusion Generation

**Main responsibility:** generate single-frame and keyframe hidden-illusion images from reference image + structure map.

Week 1:

- Set up Diffusers pipeline with Stable Diffusion 1.5, ControlNet Canny/depth, and IP-Adapter.
- Implement the naive frame-by-frame baseline.
- Test QR-Monster ControlNet for hidden silhouette/edge maps.

Week 2:

- Implement keyframe generation with fixed seeds and prompt templates.
- Add reference-domain prompts and IP-Adapter weight sweeps.
- Add optional object-aware prompts using Grounding DINO/SAM if time permits.

Week 3:

- Run generation ablations: no reference image, no structure control, different hiddenness values.
- Compute CLIP/DINO reference similarity.
- Package model configurations and reproducible generation scripts.

### Person C: Temporal Consistency and Evaluation

**Main responsibility:** reduce flicker and quantitatively evaluate the video output.

Week 1:

- Implement optical flow estimation using RAFT or a lighter pretrained flow model.
- Implement basic temporal flicker metric.
- Build baseline comparison scripts for frame-by-frame generated videos.

Week 2:

- Implement keyframe propagation: warp keyframes to intermediate frames.
- Implement frame blending and low-strength refinement.
- Test fixed-seed/latent-reuse strategies for temporal consistency.

Week 3:

- Run temporal ablations: frame-by-frame vs keyframe propagation vs propagation + refinement.
- Measure flicker and perceptual consistency.
- Run small human evaluation and summarize results.

### Shared Weekly Milestones

| Time | Team milestone |
|---|---|
| End of Week 1 | Working frame-by-frame baseline: input video + reference image -> generated illusion frames. |
| Middle of Week 2 | First temporally coherent output on one short video. |
| End of Week 2 | Hiddenness control and at least two reference domains working. |
| Middle of Week 3 | Quantitative metrics and ablation results complete. |
| End of Week 3 | Final report materials: architecture, method, results, limitations, and future work. |

## 8. Expected Experiments

1. **Baseline comparison**
   - Plain neural style transfer or image-to-image diffusion.
   - Frame-by-frame ControlNet + IP-Adapter.
   - Our temporal hidden-illusion method.

2. **Structure-map ablation**
   - Landmarks only.
   - Canny edges.
   - Silhouette/profile mask.
   - Depth map.
   - Blurred low-frequency face map.

3. **Reference conditioning ablation**
   - Text prompt only.
   - Reference image only through IP-Adapter.
   - Reference image + object-aware prompt.

4. **Hiddenness-control ablation**
   - Low, medium, high \(\alpha\).
   - Evaluate tradeoff between hidden-face recognizability and reference-domain realism.

5. **Temporal consistency ablation**
   - Independent frames.
   - Fixed seed only.
   - Keyframe propagation.
   - Keyframe propagation + diffusion refinement.

## 9. Expected Deliverables

- A reproducible code pipeline.
- Generated output videos for at least 2 source videos and 2 reference images.
- Baseline videos and ablation videos.
- Quantitative table with reference similarity, structure similarity, and flicker.
- Small human-study result table.
- Final written report explaining architecture, related work, methods, experiments, limitations, and ethics.

## 10. Ethical and Practical Considerations

Because the system hides a subject inside another image domain, it can be misused to conceal identity, messages, or unwanted content. We will use only consenting team-recorded videos or clearly permitted datasets. We will also document that outputs are synthetic and avoid generating deceptive or harmful hidden content. For evaluation, hidden subjects should be benign and disclosed in the report.

## 11. Final Recommendation

This proposal is feasible and technically meaningful if scoped as a pretrained-model pipeline rather than a from-scratch model-training project. The strongest version is:

**Temporal hidden-subject illusion generation using source-video structure, reference-image conditioning, diffusion-based hidden-structure control, and optical-flow/keyframe temporal consistency.**

The expected novelty is not "we invented optical illusions" or "we invented diffusion video editing." The novelty is the integration: **adapting static hidden-image illusion generation to a video-conditioned, reference-image-guided, temporally coherent setting.**

