### Function Space Theory

Which function classes can neural networks learn efficiently, statistically or/and computationally?

I study it from the perspective of function space theory in approximation and generalization, statistical-computational gaps.

#### Selected work

- [Trade-off between sample complexity and dimension dependence](https://arxiv.org/abs/2404.18769)

### Scaling of Generalization

How does generalization curves behave under the scaling of data and model (effective capacity)?

#### Selected work

- [The φ Curve](https://proceedings.neurips.cc/paper_files/paper/2025/file/a674f9732047202b41bd88b9b42c37c4-Paper-Conference.pdf)

### LLM Pre-training

Can we predict LLM Pre-training loss?

We fit a model to the 8–1–1 schedule, freeze its parameters and predict validation loss under WSD. [Original figure](https://yichenblue.github.io/power-laws/#training-clock-animation)

#### Selected work

- [Scaling laws and joint schedules](https://arxiv.org/abs/2609.40148)


### An Engineering Science Perspective on Large Language Model Pre-training

New empirical laws and theories are beginning to emerge from the practice of building and training deep learning systems, particularly large language models (LLMs). Fields such as information theory and cybernetics likewise grew out of efforts to solve practical engineering problems. Drawing on my own academic training and on Qian Xuesen’s 1957 essay *On Engineering Science*, I approach LLM pre-training through three closely related areas of inquiry in engineering science — **modeling**, **prediction**, and **decision-making and control**.

## Modeling

When studying a complex engineering system, how do we frame the problem, identify the dominant factors at play, and build an appropriate simplified model? Which details must we retain, and which can we safely omit? What aspects of an actual LLM’s behavior can a simplified model reproduce, and under what conditions?

## Prediction

Once we have a model, can we make quantitative predictions about how training will unfold? To predict the loss after a change in the training strategy, what do we need to know about the training history? Which quantities can we measure in practice? Can a small set of observable state variables capture the information in the training history that matters for predicting what happens next?

## Decision-Making and Control

If we can predict how an LLM will evolve under different training strategies, how should those predictions guide our decisions? Given constraints on compute, data, and time, how should we choose the model size, the mix of training data, and the learning rate? Can we go further and use feedback control to adjust the training strategy as new observations become available during pre-training?

---

We discover patterns in engineering practice, build models to understand them, test those models through their predictions, and apply what we learn to improve practice. Over successive iterations of this cycle, an engineering science of LLM pretraining can take shape.

For related work, see [Sham Kakade’s invited talk at ICML 2026](https://icml.cc/virtual/2026/invited-talk/67264) and [Functional Scaling Laws](https://arxiv.org/abs/2509.19189).

[CSIAM position talk (in Chinese)](files/CSIAM_Position_talk.pdf)

### Earlier work

- **Kernel methods and approximation.** [Random features for kernel approximation](https://arxiv.org/abs/2004.11154)
- **LLM post-training.** [LoRA-One](https://arxiv.org/abs/2502.01235) · [Comparing parameter-efficient fine-tuning methods](https://arxiv.org/abs/2610.09122)
- **Mathematical reasoning.** [DAG-Math](https://arxiv.org/abs/2510.19842)

### Projects

- **[StatsMLlib](https://statsmllib.github.io/)** is a Lean 4 library for probability, statistics and machine learning. [Project overview](StatsMLlib.html)
- **[AI4SLT](https://arxiv.org/abs/2602.02285)** develops formal proofs in statistical learning theory, starting with the theory of empirical processes.
- **[LeanMarathon](https://arxiv.org/abs/2606.05400)** studies how to formalize long mathematical proofs in Lean.

My research has received support from the National Natural Science Foundation of China (General Program), the Royal Society, UK and DAAD, Germany.
