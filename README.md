# 如何扩展你的模型

**基于 JAX/TPU 的大模型扩展系统指南**

本项目是 [jax-ml/scaling-book](https://github.com/jax-ml/scaling-book) 的中文翻译版本。

## 关于本书

本书旨在揭开在 TPU 上扩展 LLM 的神秘面纱。我们试图解释 TPU 的工作原理、LLM 如何在实际规模上运行，以及如何在训练和推理期间选择并行化方案以避免通信瓶颈。

在线阅读：https://xbsheng.github.io/scaling-book-zh

## 目录

| 章节 | 内容 |
|------|------|
| [引言](index.md) | 为什么需要了解模型扩展 |
| [Roofline 分析](roofline.md) | 硬件性能上限分析 |
| [Transformer 架构](transformers.md) | Transformer 的计算与通信特性 |
| [训练](training.md) | 大模型训练的并行策略 |
| [推理](inference.md) | 大模型推理优化 |
| [TPU 架构](tpus.md) | TPU 硬件详解 |
| [GPU 架构](gpus.md) | NVIDIA GPU 硬件详解 |
| [分片策略](sharding.md) | 张量分片与数据并行 |
| [性能分析](profiling.md) | 模型性能分析工具 |
| [JAX 实践](jax-stuff.md) | JAX 框架使用技巧 |
| [训练应用](applied-training.md) | 实际训练案例 |
| [推理应用](applied-inference.md) | 实际推理案例 |
| [总结](conclusion.md) | 总结与延伸阅读 |

## 上游修订与阅读版本

本译本保留各章原有结构。下面的修订入口以 2026-12-14 [英文版快照](https://github.com/jax-ml/scaling-book/tree/d2226ce30967ea8374661c899b552fd8832bf459) 为准。中文版已更新部分计算与术语，尚有新版推导及示例需对照原书。

| 章节 | 修订内容与阅读提示 |
| --- | --- |
| [TPU 架构](tpus.md) | 原书新增以 Ironwood（TPU7x）为例的 MXU、HBM、ICI 拓扑说明。阅读以 v5p 举例的段落时，按所用芯片和拓扑重新选取带宽，具体参数见 [Ironwood 修订](https://github.com/jax-ml/scaling-book/commit/173fb0851d7e654872f0327aff2e17607cf24106) 和 [Google Cloud TPU7x 规格](https://docs.cloud.google.com/tpu/docs/tpu7x)。 |
| [Roofline](roofline.md) / [分片](sharding.md) / [Transformer](transformers.md) | 检查 FLOPs/s 和字节/s 的口径。全收集推导用双向 ICI 带宽，每跳同时沿环的两个方向传输。训练模型的参数与推理量化的权重字节数需分别计算。[第 1–4 节修订](https://github.com/jax-ml/scaling-book/commit/93c9a722f4a11d8abfd8145fb7fd6075c33f6ea9) |
| [训练](training.md) / [推理](inference.md) / [训练应用](applied-training.md) / [推理应用](applied-inference.md) | v5p 例子把 DCN 阈值修订至每 Pod 约 73,000 个 token。区分 prefill 与逐步解码，比较方案时分别记录首 token 延迟和吞吐。新版还有流水线示例与分片练习的调整。[第 5–8 节修订](https://github.com/jax-ml/scaling-book/commit/47a184be0e88fab4425d1494d373017ad872d24e) |
| [JAX](jax-stuff.md) / [性能分析](profiling.md) / [GPU](gpus.md) | JIT 的分片形参为 `in_shardings` 和 `out_shardings`。CPU 模拟设备可验证张量布局，测时应用真实加速器。跨节点带宽要明确双向口径与每节点出口。[第 9、10、12 节修订](https://github.com/jax-ml/scaling-book/commit/d2226ce30967ea8374661c899b552fd8832bf459) |

## 本地运行

```bash
# 安装依赖
brew install imagemagick ruby  # macOS
pip install jupyter

# 克隆并运行
git clone https://github.com/xbsheng/scaling-book-zh.git
cd scaling-book-zh
bash bin/fetch-assets
bundle install
bundle exec jekyll serve
```

配套图表和样式由脚本从上述英文版快照下载。访问 http://127.0.0.1:4000/scaling-book-zh 查看本地预览。

## 致谢

本书由 Google DeepMind 的 Jacob Austin、Sholto Douglas、Roy Frostig、Anselm Levskaya 等人撰写。

中文翻译由 AI 辅助完成，如有问题欢迎提交 Issue 或 PR。

## 引用

```bibtex
@article{scaling-book,
  title = {How to Scale Your Model},
  author = {Austin, Jacob and Douglas, Sholto and Frostig, Roy and Levskaya, Anselm and others},
  publisher = {Google DeepMind},
  howpublished = {Online},
  note = {Retrieved from https://jax-ml.github.io/scaling-book/},
  year = {2025}
}
```

## License

原项目的代码和文档按 [MIT License](LICENSE) 分发。第三方素材的出处见原书图注和链接。
