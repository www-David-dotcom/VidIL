Now a friend of mine have done a running trial on his B300 on feat/refactor branch. There're some problems he spotted:

- The full training takes about 6 days, and data shard generation alone takes 671 hours. But we have only 2 days (48 hours) left.
- The repo structure is too complex. Actually I just want a few scripts for data processing, training, and evaluation.
- The initial objective seems too ambitious for the remaining time and resources.

So now I'd like a fresh change of objectives and code structure.

You can check the cxk_basketball_screenshot.png taken from cxk_basketball.mp4 from the demo/ subfolder. Compare it with Dalmation.png. You can see that they have similar structures. Indeed, if you see Dalmation.png from afar it DOES really resemble cxk's gesture. This is called image illusion. So I want to extend this. How about I generate the full video (no matter how long it is, but usually below 20s). If I take a full shot of cxk_basketball.mp4 and want to illude it in another video for a playing dalmation, how would I do that? So the input now becomes:

- A source video of a scene (with a subjective or some subjectives such as person, animal, objects).
- A text prompt (only a text prompt. The original "image prompt" ambition seems not to be feasible for now, and text prompt is more user-friendly and easier to implement).
- An illusion temperature (a parameter to control how much the generated video should resemble the source video vs. the text prompt).

The output is just

- a video with the same metaparameters as the source video, whose content is controlled by the text prompt, but the silouhette (coarse motion looked from afar) is controlled by the source video.

My idea is:

- First extract key silouettes from the source video using ? (you need to fill in the blank)
- Then feed in the key silouettes and the text prompt as inputs into ? (you need to fill in the blank) to generate the output video.

Questions for now:
- Need to figure out how to extract key silouettes
- Need to think about how to feed so many silouettes into a model that generates a video with aligned semantics over time.
- Need to think about how to feed in multimodal data (text + silouette masks?).
- Need to think about whether we need to fine-ture/train a model (not from scratch!)

Example demo:
1. Source video: demo/cxk_basketball.mp4
2. Text prompt: "a dog is jumping and playing in a scene."
3. Output video: a video with the same length, fps, and resolution as cxk_basketball.mp4, but the content looks like a dog playing in a scene, and when viewed from afar, the dog's motion resembles cxk's basketball moves.

Two reference paths to explore:
1. directly generate the video
2. Use an image generation model to generate the video frame by frame (just like how we generate Dalmation.png by image illusion), and then use a video diffusion model to enhance the temporal consistency.

T'd like you to:
1. Forget about the whole previous present code structure and just focus on the new objective.
2. Rewrite proposals in proposal/proposal.tex and proposal.md. Do not try to stack models. Research deeply into the math and algorithms of how to achieve the new objective with a clean and simple code structure. 
3. Revise your plan for the plausibility of 2 days (just me, no person A/B/C labor split). 

Then you should:
1. Rethink about what datasets & model_weights you need.
2. Write WORKLOAD.md and CLUSTER_WORKFLOW.md accordingly.
3. Delete all unncessary files in the present code. Do a complete rebuild. Generate only necessary files to make the codebase clean and focused on the new objective (just a few script is enough. No after-evaluation needed yet.)
4. Generate CLAUDE.md and write necessary things into memory.


After all that,
Start an autonomous coding-agent session to make this project runnable end-to-end on the current cluster and to execute the project workflow as far as the available credentials, data access, GPU resources, and wall time allow. Try to success on every run. Do not silently fall back onto some simplified version unless it must be needed. Before each run on GPU use `gpustat` to check for available GPUs and only run your code if there are enough free resources on a GPU.
