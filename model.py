import torch

import torch.nn as nn

from torch.nn import functional as F

from config import block_size, device, dropout, n_embd, n_head, n_layer, n_loop


class Head(nn.Module):
    """one head of self-attention 自注意力机制中的单个注意力头"""

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("trill", torch.tril(torch.ones(block_size, block_size)))

        # RoPE: 计算每组二维向量的旋转频率
        theta = 10000 ** (-torch.arange(0, head_size, 2).float() / head_size)

        # Token 的位置编号
        pos = torch.arange(block_size).float()

        # 每个位置、每个分组的旋转角度
        angles = torch.outer(pos, theta)

        # 预计算并保存 cos 和 sin
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())

        self.dropout = nn.Dropout(dropout)

    def apply_rope(self, x):
        B, T, C = x.shape

        cos = self.cos[:T]
        sin = self.sin[:T]

        # 将相邻维度两两分组
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]

        # 二维旋转
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos

        # 恢复原来的维度排列
        return torch.stack([y1, y2], dim=-1).flatten(-2).to(x.dtype)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        # 新增 RoPE
        q = self.apply_rope(q)
        k = self.apply_rope(k)

        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.trill[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    """multiple heads of self-attention in parallel 并行运行的多个自注意力头"""

    def __init__(self, n_embd, num_heads, head_size, block_size, dropout):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedFoward(nn.Module):
    """a simple linear layer followed by a non-linearity 一个简单的线性层，后接非线性激活函数"""

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: communication followed by computation Transformer 块：先通信（注意力），再计算（前馈网络）"""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_embd, n_head, head_size, block_size, dropout)
        self.ffwd = FeedFoward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        block_size=block_size,
        dropout=dropout,
    ):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.Sequential(
            *[
                Block(n_embd, n_head=n_head, block_size=block_size, dropout=dropout)
                for _ in range(n_layer)
            ]
        )
        # self.blocks=Block(n_embd, n_head=n_head)
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        x = self.token_embedding_table(idx)
        x = self.blocks(x)
        # for i in range(n_layer):
        #     x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, progress_callback=None):
        for token_index in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if progress_callback is not None:
                progress_callback(token_index + 1, max_new_tokens)
        return idx


class LoopedGPTLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_loop=n_loop,
        block_size=block_size,
        dropout=dropout,
    ):
        super().__init__()
        self.n_loop = n_loop
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # self.blocks = nn.Sequential(
        #     *[Block(n_embd, n_head=n_head) for _ in range(n_layer)]
        # )
        self.blocks = Block(
            n_embd, n_head=n_head, block_size=block_size, dropout=dropout
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        # 默认走训练时监督的完整 n_loop 次循环
        return self.forward_n_loops(idx, targets, n_loops=self.n_loop)

    def forward_n_loops(self, idx, targets=None, n_loops=None):
        """把同一个 Block 重复作用 n_loops 次后再接 lm_head。

        n_loops 可以小于训练时的 n_loop，用来检验浅层循环是否也具备预测能力。
        """
        if n_loops is None:
            n_loops = self.n_loop
        B, T = idx.shape

        x = self.token_embedding_table(idx)
        # x=self.blocks(x)
        for i in range(n_loops):
            x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    # ===== Codex 添加：供逐 token 监测复用中间循环结果 =====
    def logits_at_each_loop(self, idx):
        """评估时复用前面循环的计算，逐轮给出 [B, T, vocab] logits。"""
        _, T = idx.shape
        x = self.token_embedding_table(idx) 
        for _ in range(self.n_loop):
            x = self.blocks(x)
            yield self.lm_head(self.ln_f(x))

    # ===== Codex 添加结束 =====

    @torch.no_grad()
    def forward_with_exit_gate(self, idx, confidence_threshold=0.9, min_loops=1):
        """按下一 token 的最大概率逐样本提前退出，返回 [B, 1, V] logits 和循环次数。"""
        if not 0 < confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be in (0, 1]")
        if not 1 <= min_loops <= self.n_loop:
            raise ValueError("min_loops must be between 1 and n_loop")
        if idx.ndim != 2 or not 1 <= idx.shape[1] <= self.block_size:
            raise ValueError("idx must have shape [B, T] with 1 <= T <= block_size")

        batch_size, length = idx.shape
        x = self.token_embedding_table(idx)
        active = torch.arange(batch_size, device=idx.device)
        selected_logits = x.new_empty((batch_size, 1, self.lm_head.out_features))
        exit_depths = torch.empty(batch_size, dtype=torch.long, device=idx.device)

        for depth in range(1, self.n_loop + 1):
            x = self.blocks(x)
            logits = self.lm_head(self.ln_f(x[:, -1:, :]))
            confidence = F.softmax(logits[:, -1, :], dim=-1).amax(dim=-1)
            exiting = (
                (confidence >= confidence_threshold)
                if depth >= min_loops
                else torch.zeros_like(confidence, dtype=torch.bool)
            )
            if depth == self.n_loop:
                exiting = torch.ones_like(exiting)
            selected_logits[active[exiting]] = logits[exiting]
            exit_depths[active[exiting]] = depth
            if exiting.all():
                break
            x = x[~exiting]
            active = active[~exiting]

        return selected_logits, exit_depths

    @torch.no_grad()
    def generate_with_exit_gate(
        self, idx, max_new_tokens, confidence_threshold=0.9, min_loops=1, progress_callback=None
    ):
        """置信度门控生成；返回 token 和每个生成位置的实际循环次数 [B, N]。"""
        was_training = self.training
        self.eval()
        depths = []
        try:
            for token_index in range(max_new_tokens):
                logits, token_depths = self.forward_with_exit_gate(
                    idx[:, -self.block_size :], confidence_threshold, min_loops
                )
                probs = F.softmax(logits[:, -1, :], dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)
                depths.append(token_depths)
                if progress_callback is not None:
                    progress_callback(token_index + 1, max_new_tokens)
        finally:
            self.train(was_training)
        return idx, torch.stack(depths, dim=1) if depths else idx.new_empty(
            (idx.shape[0], 0)
        )

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, progress_callback=None):
        for token_index in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if progress_callback is not None:
                progress_callback(token_index + 1, max_new_tokens)
        return idx

    @torch.no_grad()
    def generate_n_loops(self, idx, max_new_tokens, n_loops=None, progress_callback=None):
        for token_index in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, loss = self.forward_n_loops(idx_cond, n_loops=n_loops)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if progress_callback is not None:
                progress_callback(token_index + 1, max_new_tokens)
        return idx
