本人的transformer学习小仓库，做做微型小实验来学习
运行环境：搭载 NVIDIA GeForce RTX 5060 Laptop GPU 的笔记本，Ubuntu 26.04。

`python train.py` 只训练、保存模型检查点和验证指标；需要生成文本时单独运行 `python generate.py`。安装 `numpy` 和 `matplotlib` 后，运行 `python plot.py` 一次读取全部四份 CSV，生成 `looped_val_loss_vs_loops.png`、`loop_depth_analysis.png` 和 `loop_training_analysis.png`。绘图脚本可以从任意工作目录运行，输出保存在项目目录。

训练现在带 warmup + cosine 学习率、weight decay、梯度裁剪和早停；`gpt_checkpoint.pth` / `looped_gpt_checkpoint.pth` 保存的是验证 loss 最好的 checkpoint，而不是最后一步。

运行 `train.py` 后，除了 `train_history.csv`（每次评估的 train/val loss 和学习率，用来检查何时开始过拟合），循环模型还会额外生成两个监测文件：

- `loop_train_metrics.csv`：每次训练日志时，在固定的 8 批验证样本上记录 1 到 `n_loop` 轮的指标（`step` 是训练步数）。
- `loop_token_metrics.csv`：训练结束后，在完整验证批次上记录同样的指标。

`accuracy` 是下一字符 top-1 正确率；`loss_p10/p50/p90` 是逐 token 交叉熵分位数。`initial_loss_q1` 到 `q4` 按第 1 轮的 token loss 从低到高固定分组，观察不同难度的 token 随循环加深如何变化。相邻两轮中，单 token loss 降低超过 0.01 计为 `fraction_improved`，变化绝对值不超过 0.01 计为 `fraction_flat`，升高超过 0.01 计为 `fraction_worsened`。`became_correct` 和 `became_wrong` 分别是错变对、对变错的 token 占全部 token 的比例；`gain_prev_correct/wrong` 是上一轮预测对/错的 token 在本轮的平均 loss 降幅。

推理时可调用 `looped_model.generate_with_exit_gate(context, max_new_tokens=500, confidence_threshold=0.9, min_loops=2)`，返回生成的 token 与每个 token 的实际循环次数。门控每轮读取最后一个位置的下一字符分布，以最大 softmax 概率作为置信度；达到阈值即停止，最少运行 `min_loops` 轮，最多运行模型的 `n_loop` 轮。批量生成时每个样本独立退出，已退出的样本不会继续计算。`generate.py` 会生成 `looped_gated_more.txt` 并打印平均循环次数。阈值 0.9 是示例值，softmax 概率未经校准；应在验证集上比较质量与平均循环数后调节。

## RoPE 与退出门控实验

重新训练后，`train.py` 额外写出 `rope_gate_metrics.csv`。实验固定使用验证集前 8 批窗口，对长度 32、64、128、256 的窗口分别只评估最后一个位置的下一字符预测。这和生成时的门控判定位置一致，也可以观察 RoPE 在不同上下文长度下的表现。每个窗口比较固定循环深度 1 到 `n_loop`，以及阈值 0.5、0.7、0.9、0.95、0.99、1.0 的门控策略（最少 2 轮）。记录 NLL、top-1 正确率、平均循环数、10 桶 ECE、平均置信度、置信度至少 0.9 时的错误占比和各深度退出比例。阈值 1.0 相当于完整循环，可作为门控基线。评估使用真实标签，不对采样文本质量作推断。

运行 `python plot.py` 会在检测到新 CSV 时生成 `rope_context_depth.png`、`rope_gate_tradeoff.png`、`rope_gate_exit_distribution.png`；原有三张图片不会被覆盖。也可以直接运行 `python plot_gate.py`。旧 CSV 与旧图仍保留，用于查阅之前实验；它们不代表新模型的结果。
