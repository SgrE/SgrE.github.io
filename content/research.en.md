### Function Space Theory

Which functions can neural networks learn efficiently from finite samples?

I study how the choice of **function space** affects the number of samples and the computation needed to learn a function. When does statistical efficiency come at a high computational cost?

#### Selected work

- [Learning beyond RKHSs](https://arxiv.org/abs/2404.18769)
- [Feature learning and function spaces](https://arxiv.org/abs/2605.17718)

### Scaling of Generalization

What happens to double descent when we measure capacity by a norm?

#### Selected work

- [The shape of generalization](https://arxiv.org/abs/2502.01585)
- [The φ Curve](https://proceedings.neurips.cc/paper_files/paper/2025/file/a674f9732047202b41bd88b9b42c37c4-Paper-Conference.pdf)

### LLM Pre-training

Can we predict the loss after a change in learning rate or batch size?

We fit a model to the 8–1–1 schedule, freeze its parameters and predict validation loss under WSD. [Original figure](https://yichenblue.github.io/power-laws/#training-clock-animation)

#### Selected work

- [Scaling laws and joint schedules](https://arxiv.org/abs/2609.40148)
- [Muon and the edge of stability](https://arxiv.org/abs/2609.34915)

### A technical science perspective on LLM pre-training

Consider two runs that start from the same checkpoint but use different training schedules. What information about the past do we need to model their future loss curves?

I draw on Qian Xuesen’s 1957 essay on technical science (《论技术科学》). For me, the central task is to **understand the problem and build a model**. In the example above, that means deciding what we need to know about the training history, which quantities we can measure, and which details we can safely leave out.

I use mathematical analysis, computation and experiments to test these choices. One test is to fit a model on one training schedule, freeze its parameters and predict the loss under a different schedule. Where the prediction fails can tell us what the model missed. The goal is to understand how scaling laws arise and to guide the choice of training schedules under a fixed compute budget.

[CSIAM position talk (in Chinese)](files/CSIAM_Position_talk.pdf)

### Earlier work

- **Kernel methods and approximation.** [Random features for kernel approximation](https://arxiv.org/abs/2004.11154)
- **LLM post-training.** [LoRA-One](https://arxiv.org/abs/2502.01235) · [Comparing parameter-efficient fine-tuning methods](https://arxiv.org/abs/2610.09122)
- **Mathematical reasoning.** [DAG-Math](https://arxiv.org/abs/2510.19842)

### Projects & Funding

- **[StatsMLlib](https://statsmllib.github.io/)** is a Lean 4 library for probability, statistics and machine learning. [Project overview](StatsMLlib.html)
- **[AI4SLT](https://arxiv.org/abs/2602.02285)** develops formal proofs in statistical learning theory, starting with the theory of empirical processes.
- **[LeanMarathon](https://arxiv.org/abs/2606.05400)** studies how to formalize long mathematical proofs in Lean.

My research has received support from the National Natural Science Foundation of China (General Program), the Royal Society and Google.
