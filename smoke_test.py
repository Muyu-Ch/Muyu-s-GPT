"""快速检查普通 GPT 和循环 GPT 的训练与推理：python smoke_test.py。"""

import torch

from model import GPTLanguageModel, LoopedGPTLanguageModel


def check_tokens(tokens, batch_size, length, vocab_size):
    assert tokens.shape == (batch_size, length), f"生成形状错误: {tokens.shape}"
    assert tokens.dtype == torch.long
    assert torch.all((tokens >= 0) & (tokens < vocab_size)).item()


def smoke_test():
    torch.manual_seed(1337)
    torch.set_num_threads(1)
    vocab_size, block_size = 16, 8
    batch_size, sequence_length = 2, 6
    x = torch.randint(vocab_size, (batch_size, sequence_length))
    y = torch.randint(vocab_size, (batch_size, sequence_length))

    models = (
        ("GPT", GPTLanguageModel(vocab_size, n_embd=16, n_head=2,
                                 n_layer=2, block_size=block_size, dropout=0.0)),
        ("LoopedGPT", LoopedGPTLanguageModel(vocab_size, n_embd=16, n_head=2,
                                             n_loop=2, block_size=block_size,
                                             dropout=0.0)),
    )

    for name, model in models:
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        before = model.token_embedding_table.weight.detach().clone()
        logits, loss = model(x, y)
        assert logits.shape == (batch_size * sequence_length, vocab_size)
        assert loss is not None and torch.isfinite(loss).item()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        assert not torch.equal(before, model.token_embedding_table.weight), (
            f"{name} 参数没有更新"
        )

        model.eval()
        with torch.no_grad():
            inference_logits, inference_loss = model(x)
            assert inference_logits.shape == (batch_size, sequence_length, vocab_size)
            assert inference_loss is None
            generated = model.generate(x[:, :1], max_new_tokens=3)
            check_tokens(generated, batch_size, 4, vocab_size)

            if isinstance(model, LoopedGPTLanguageModel):
                shallow = model.generate_n_loops(x[:, :1], 3, n_loops=1)
                check_tokens(shallow, batch_size, 4, vocab_size)
                gated, depths = model.generate_with_exit_gate(
                    x[:, :1], 3, confidence_threshold=0.9, min_loops=1
                )
                check_tokens(gated, batch_size, 4, vocab_size)
                assert depths.shape == (batch_size, 3)
                assert torch.all((depths >= 1) & (depths <= model.n_loop)).item()

        print(f"{name}: 训练一步和推理通过 (loss={loss.item():.4f})")


if __name__ == "__main__":
    smoke_test()
