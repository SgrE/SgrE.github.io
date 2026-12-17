### Mathematical foundations of modern machine learning

Which functions can a neural network learn efficiently from a finite sample? I study this question through **function spaces, approximation theory and statistical learning theory**. I am particularly interested in how generalization changes as we scale the sample size, model width and norm constraints, and when statistical efficiency comes at a high computational cost.

<a href="images/RS_mini.jpg" target="_blank" rel="noopener noreferrer"><img src="images/RS_mini.jpg" width="3207" height="882" loading="lazy" alt="Statistical and computational trade-offs across function spaces, from RKHS to Sobolev spaces" style="display:block;width:100%;max-width:100%;height:auto;margin:1.2rem auto"></a>

Selected work · [Learning beyond RKHSs](https://arxiv.org/abs/2404.18769) · [The shape of generalization](https://arxiv.org/abs/2502.01585) · [Feature learning and function spaces](https://arxiv.org/abs/2605.17718)

### LLM pre-training as a technical science

Suppose we resume training twice from the same checkpoint, with different learning rates or batch sizes. **Can we predict how the two loss curves will diverge before running either experiment?**

I draw on Qian Xuesen’s 1957 essay on technical science (《论技术科学》). For me, the central task is to **understand the problem and build a model**. In the example above, that means deciding what we need to know about the training history, which quantities we can measure, and which details we can safely leave out.

I use mathematical analysis, computation and experiments to test these choices. One test is to fit a model on one training schedule, freeze its parameters and predict the loss under a different schedule. Where the prediction fails can tell us what the model missed. The goal is to understand how scaling laws arise and to guide the choice of training schedules under a fixed compute budget.

<a href="files/3+3+2.gif" target="_blank" rel="noopener noreferrer"><img src="files/3+3+2.gif" width="1100" height="740" loading="lazy" alt="From optimizer steps to intrinsic time: training curves under different learning rate and batch size schedules on OpenWebText (300M model)" style="display:block;width:100%;max-width:660px;height:auto;margin:1.2rem auto"></a>

Selected work · [Scaling laws and joint schedules](https://arxiv.org/abs/2609.40148) · [Muon and the edge of stability](https://arxiv.org/abs/2609.34915) · [CSIAM position talk (in Chinese)](files/CSIAM_Position_talk.pdf)

### Earlier work

- **Kernel methods and approximation.** [Random features for kernel approximation](https://arxiv.org/abs/2004.11154)
- **LLM post-training.** [LoRA-One](https://arxiv.org/abs/2502.01235) · [Comparing parameter-efficient fine-tuning methods](https://arxiv.org/abs/2610.09122)
- **Mathematical reasoning.** [DAG-Math](https://arxiv.org/abs/2510.19842)

### Projects & Funding

- **[StatsMLlib](https://statsmllib.github.io/)** is a Lean 4 library for probability, statistics and machine learning. [Project overview](StatsMLlib.html)
- **[AI4SLT](https://arxiv.org/abs/2602.02285)** develops formal proofs in statistical learning theory, starting with the theory of empirical processes.
- **[LeanMarathon](https://arxiv.org/abs/2606.05400)** studies how to formalize long mathematical proofs in Lean.

My research has received support from the National Natural Science Foundation of China (General Program), the Royal Society and Google.
