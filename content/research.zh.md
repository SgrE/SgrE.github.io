### 现代机器学习的数学基础

给定有限的训练样本，神经网络能够高效地学习哪些函数？我从**函数空间、逼近论与统计学习理论**的角度研究这个问题。我尤其关心，随着样本量、网络宽度和范数约束的变化，模型的泛化误差如何变化？在什么条件下，统计上的高效率需要付出高昂的计算代价？

<a href="images/RS_mini.jpg" target="_blank" rel="noopener noreferrer"><img src="images/RS_mini.jpg" width="3207" height="882" loading="lazy" alt="从 RKHS 到 Sobolev 空间，比较不同函数空间中的统计效率与计算效率" style="display:block;width:100%;max-width:100%;height:auto;margin:1.2rem auto"></a>

代表工作 · [超越再生核希尔伯特空间的学习](https://arxiv.org/abs/2404.18769) · [泛化曲线的形状](https://arxiv.org/abs/2502.01585) 

### 从技术科学的视角研究大语言模型预训练

从同一个训练检查点出发，采用两种不同的学习率或批量大小继续训练。**在两次实验开始之前，我们能否预测两条损失曲线会怎样分开？**

钱学森先生的《论技术科学》（1957）启发了我思考这类问题。在我看来，技术科学的核心是**认识问题与建模**。以上面的例子来说，我们需要知道此前训练过程中的哪些信息？哪些量可以实际测量？为了预测改变训练方案后的损失，模型必须保留哪些细节，又可以舍去哪一些？

我们结合随机矩阵理论、计算与实验来检验这些取舍。例如，先用一种训练方案下的数据确定模型参数，再固定参数，预测另一种方案下的损失曲线。预测从何时、在什么条件下开始偏离实验，也能帮助我们发现建模时遗漏的因素。我希望由此理解尺度律的形成机理，并为给定算力预算下的训练方案选择提供依据。

<a href="files/3+3+2.gif" target="_blank" rel="noopener noreferrer"><img src="files/3+3+2.gif" width="1100" height="740" loading="lazy" alt="从优化步数到内禀时间，比较 300M 模型在 OpenWebText 上采用不同学习率与批大小调度时的训练曲线" style="display:block;width:100%;max-width:660px;height:auto;margin:1.2rem auto"></a>

代表工作 · [尺度律与联合调度](https://arxiv.org/abs/2609.40148) · [Muon 与稳定性边界](https://arxiv.org/abs/2609.34915) 

### 此前的研究

- **核方法与逼近** · [核逼近中的随机特征](https://arxiv.org/abs/2004.11154)
- **大语言模型后训练** · [LoRA-One](https://arxiv.org/abs/2502.01235) · [参数高效微调方法的比较](https://arxiv.org/abs/2610.09122)
- **AI4MATH** · [DAG-Math](https://arxiv.org/abs/2510.19842)· [LeanMarathon-研究如何在 Lean 中形式化长篇数学证明](https://arxiv.org/abs/2610.09122)

### 科研项目

主持

- 2027-2030 国家自然科学基金面上项目（12671631）：范数容量驱动的泛化分析：函数空间刻画与大模型微调
- 2027-2028 国家自然科学基金 欧洲青年科研人员来华交流项目（W2644002）：机器学习中尺度泛化理论，与[Bruno Loureiro](https://brloureiro.github.io/)共同主持

- **[StatsMLlib](https://statsmllib.github.io/)** 是基于 Lean 4 的概率论、统计学与机器学习形式化数学库。[项目介绍](StatsMLlib.html)
- **[AI4SLT](https://arxiv.org/abs/2602.02285)** 从经验过程理论出发，研究如何在 Lean 4 中形式化统计学习理论的证明。
- **[LeanMarathon](https://arxiv.org/abs/2606.05400)** 研究如何在 Lean 中形式化长篇数学证明。

我的研究曾获国家自然科学基金面上项目、英国皇家学会和谷歌的资助。
