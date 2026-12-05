# 微型 Transformer 实验

字符级 GPT 与共享 Block 的循环 GPT 实验。训练环境为 Ubuntu 26.04、NVIDIA GeForce RTX 5060 Laptop GPU。

## 目录

```text
data/input.txt                    训练语料
prepare_tinystories.py           下载 TinyStories 子集
corpus.py                        磁盘映射编码与采样
config.py, model.py               配置与模型
train.py, generate.py             训练与文本生成入口
loop_metrics.py, gate_metrics.py  评估指标
plot.py, plot_gate.py             绘图入口
smoke_test.py                     快速功能检查
outputs/metrics/                 本次训练的 CSV 指标
outputs/figures/current/         本次 RoPE/门控实验图
outputs/figures/legacy/          旧循环深度实验图，仅供历史参考
outputs/samples/                 已生成的文本
outputs/checkpoints/             训练生成的模型权重（不纳入 Git）
```

先运行 `python prepare_tinystories.py`，从 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) 下载约 2000 万字符并替换 `data/input.txt`。需要保留旧语料时请先备份。然后运行 `python train.py` 训练并写出指标及最佳验证 loss 的 checkpoint。训练时自动在 `data/cache/` 建立 uint8/uint16 编码文件，用磁盘映射采样；原有 90/10 切分、随机窗口采样和训练算法不变。首次编码需遍历语料两次，之后复用缓存。运行 `python generate.py` 读取 checkpoint，生成文本到 `outputs/samples/`。运行 `python plot.py` 根据当前门控指标生成三张图到 `outputs/figures/current/`；也可运行 `python plot_gate.py`。绘图脚本可从任意工作目录调用。`python smoke_test.py` 快速检查模型的训练与推理接口。

训练使用 warmup + cosine 学习率、weight decay、梯度裁剪和早停。`outputs/checkpoints/gpt_checkpoint.pth` 与 `outputs/checkpoints/looped_gpt_checkpoint.pth` 保存验证 loss 最好的权重。当前仓库没有提交 checkpoint；首次生成文本前需完成训练或将相应权重放到该目录。

训练和生成会向 [RUN_HISTORY.md](RUN_HISTORY.md) 追加运行记录，包括运行编号、配置、语料指纹、进度、最佳验证 loss、结束状态及用时。现有 TinyStories 结果已补录。训练步数与生成字符数通常每 5 秒刷新终端，每 30 秒写入 Markdown；评估和生成期间也有定时心跳，显示距上次进度更新的时间。预计剩余时间按当前阶段速度估算。

训练完成后，CSV 和配置源码保存在 `outputs/runs/<运行编号>/`；生成完成后，文本样本和生成脚本也归档到对应编号目录。最新 CSV 和样本仍写入原来的目录，新一轮运行不会覆盖这些归档。模型权重仍只保存最新结果，不额外归档。新 checkpoint 带有训练运行编号，生成日志会记录它。异常、Ctrl+C 和 SIGTERM 会写入失败或中断状态；断电、SIGKILL 无法记录结束状态。心跳不保证计算一定有进展，判断时同时看进度计数和最后更新时间。

## 指标说明

- `train_history.csv`：每次评估的训练、验证 loss 和学习率。
- `loop_train_metrics.csv`：每次训练日志时，在固定 8 批验证样本上记录各循环深度的指标。
- `loop_token_metrics.csv`：训练结束后，在完整验证批次上记录各循环深度的指标。
- `loop_val_losses.csv`：各循环深度与普通 GPT 的验证 loss 摘要。
- `rope_gate_metrics.csv`：在验证集前 8 批窗口中，对 32、64、128、256 token 长度的最后一个位置比较固定深度和置信度门控。门控阈值为 0.5、0.7、0.9、0.95、0.99、1.0，最少运行 2 轮。

`accuracy` 是下一字符 top-1 正确率；`loss_p10/p50/p90` 是逐 token 交叉熵分位数。`initial_loss_q1` 到 `q4` 按第 1 轮的 token loss 从低到高固定分组。相邻两轮中，单 token loss 降低超过 0.01 计为 `fraction_improved`，变化绝对值不超过 0.01 计为 `fraction_flat`，升高超过 0.01 计为 `fraction_worsened`。`became_correct` 和 `became_wrong` 分别是错变对、对变错的 token 占全部 token 的比例。

`rope_gate_metrics.csv` 还包含 NLL、平均循环数、10 桶 ECE、平均置信度、置信度至少 0.9 时的错误占比和各深度退出比例。阈值 1.0 相当于完整循环。门控通过最后一个位置的最大 softmax 概率判断退出；该概率未经校准。验证指标使用真实标签，并不衡量采样文本质量或实际推理延迟。

`outputs/figures/legacy/` 中的三张图来自旧实验，图上的数值与 `outputs/metrics/` 中的当前 CSV 不对应；`plot.py` 在检测到门控指标时只绘制当前实验图，不覆盖旧图。
