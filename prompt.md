I'm now very unsatisfied with the current state of the project. I feel like we're not making any progress, and you're not putting in enough effort (for example, I told you to take snapshots every few frames but you just took 4 snapshots out of 2 seconds of video). I think we need to have a serious discussion about how to move forward and what your role in the project should be. I want to see more commitment and dedication from you.

# What problems are left
1. The generated demo is highly inconsistent. To me they're of random backgrounds and very ill-shaped dogs, some real and some crayon-like. 

2. I do not know the "semantics" the generated video. For example, if I just put the video to another person who does not know the project, he could not even understand what the video is about. All he could see were random dog pictures concatenated together.

3. Although we have a better mask (grayscale images) now, the mask is too vague. Look at the `Dalmation.png` in the `demo` folder. Although it's not of the same resolution as the original `cxk_basketball_screenshot.jpg`, but at least, if we extract the dog from the illusion image, we get a similar mask as the one aligned with the motion of `cxk`. But now, the illusion is too vague that I cannot even see `cxk` from the demo video you've generated!

# Restrictions to be unleashed
To reach better performance, some of the restrictions before are cancelled:

1. You do not have to be "code-simplicity" first. Follow the "functionality-and-performance-first" principle. If you think a certain code structure is more efficient, even if it's more complex, you can go for it. 

2. You need to deep dive on better feature extractor choice (I told you, color, keypoints, etc.) and a better video generation model. Actively search for github, arxiv, huggingface, etc. As the demo video is about 18 secs (a bit long), search for ways to improve long-video coherence.

3. Add evaluation metrics. For example, illusion consistency, e.g. we should get similar features if we extract the corresponding generated frames and the original video frames (i.e. the illusion cannot disappear). Another necesity is semantic gate. Add some evaluation metrics/models to evaluate whether the whole video is at the same-background, with the subjective in the video doing a human-distinguishable thing instead of randomly popping out. For evaluation, now I ask you to compare EVERY FRAME.

4. You can also try to use some post-processing techniques to improve the quality of the generated video, such as video stabilization, color correction, etc. Also, try fine-tuning based on the evaluation metrics you've added above.


Start an autopilot session on the cluster and implement the above changes. I want to see significant improvements in the next demo video. Let's aim for a more coherent and visually appealing result that clearly conveys the intended illusion. Self-evaluate and self-iterate till success. Before every gpu run check `gpustat` to put work on near-idle GPUs. Keep me updated on the progress and let me know if you encounter any issues or need further guidance.