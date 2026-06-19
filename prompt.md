Current status:
You're changing to a video generation model, which is a good start. But there're still a lot of problems left, and we're far from done.


# Criticism of the last 2 versions
- `outputs/eval/final_tai0.6`: The video has very great feature extraction. I can clearly see cxk from the low-resolution version (afar look) of the video! It's just missing semantic consistency and interpretability.
- `outputs/eval/UNIFIED_18s`: The video uses Wan-VACE as video generation model. But first, it has not very great feature extraction. It seems to suppress the original cxk motion a lot. I cannot clearly see cxk from the low-resolution (afar-look) version of the video. Second, it is low in quality. Sometimes it generates artifacts, sometimes the dog generated is just a fluffy unknown object that I can't even distinguish what it is. Third, it has fractured between the subject and background. I tried composed illusion before and failed. Why am I trying that? Because I think that you treat the subject and background as two things to generate. For example, the dog is real, but why is the background an animation like, stale grassland vector image? This is not a good way to generate a video. The subject and background should be generated together, as a whole, to ensure the consistency and coherence of the video. The subject and background should not be treated as two separate entities, but rather as two parts of the same entity. They should COLLABORATE to represent the low-resolution features of the original video. Why can't you just generate a natural dog in a natural scene that has the same low-resolution features as the original video? This is what I mean by semantic consistency and interpretability, not what you're doing right now! 

# Your misunderstandings and what you should do
1. I want ILLUSION as the PRINCIPAL FOCUS! Make sure it has low-resolution features JUST LIKE the original video (at least can be perceived by the human naked eye). Set the metric bar high. Your `final_tau0.6` video is doing a good job in this aspect, but the `UNIFIED_18s` video is not. You should aim for a video that has the same low-resolution features as the original video, but with a different high-resolution content that creates the illusion. You did that by denoising from low resolution, which is a good approach. 

2. Your VLM-generated prompt seems to explicitly say "in a still background", as I percieved from `WORKLOG`? I initially mean "no drift" instead of "still background". From Wan's demo, it has the capability of generating high-definition, high-quality and natural and photorealistic videos with non-trivial backgrounds. 

3. By realness, how to prevent generating fluffy artifacts that cannot be perceived as anything? I think that this should not be a "binary classification" problem. You can't let a classifier to determine whether this is a dog or not. Instead you should let it say what it is, then determine whether the output is a dog or not. Set the bar high!

I've trying to make myself clear. It seems that my requirements have changed a lot, but actually no. My expectations are always the same, but I'm not expressing it clearly or you misunderstood it. 



# Key principles for the next iteration

0. Read the repository. Update CLAUDE.md and your memory. Ground on the fundamentals of the repo. Then repeat what I'm unsatisfied at and what are my expectations. See if you can understand them and prove them by your observations.

1. Follow the "functionality-and-performance-first" principle. If you think a certain code structure is more efficient, even if it's more complex, you can go for it. 

2. You need to deep dive on the current approaches now to find some unreasonable points. Think deeply on what I mean above.

3. Remove any demo-specific points! Note I'm tuning according to the demo does not mean you should iterate specifically for the model! 

# What to do next
1. As I said this several times before, but you did not change that at all, there must be two possibilities. The first is that you did not understand my problems and expectations. The second is that what you proposed now does not fit to the changes I want. So: First remove and update the METHOD.md file and write down your current method (including math, model architecture, algorithms, etc.) in detail. Then remove and update the PROBLEM.md file and write down the problems you think are still left and the changes you plan to make to solve those problems. This will help us to have a clear understanding of the current status and the next steps. Next, do research (arxiv, github, hf, etc.), last do a few iterations on METHOD.md and PROBLEM.md until you have a clear and detailed plan for the next iteration.

2. Start an autopilot session on the cluster and implement the above changes. I want to see significant improvements according to my expectations in the next demo video. Let's aim for my expectations! Self-evaluate and self-iterate till success. Before every gpu run check `gpustat` to put work on near-idle GPUs. Keep me updated on the progress and let me know if you encounter any issues or need further guidance. For a run, evaluate and keep a working log of current progress, including the changes you made, the results you got, and any insights you gained, problems you've met and how you plan to solve them in the next evolution. This will help us to track the progress and make informed decisions for the next steps.

