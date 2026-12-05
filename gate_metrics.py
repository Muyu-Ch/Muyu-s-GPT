"""RoPE + confidence exit gate: evaluate the final prediction of each context window."""
import csv

import torch
from torch.nn import functional as F


CONTEXT_LENGTHS = (32, 64, 128, 256)
THRESHOLDS = (0.5, 0.7, 0.9, 0.95, 0.99, 1.0)
MIN_LOOPS = 2


def write_csv(path, records):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(logits, targets, depths, context_length, policy, threshold):
    probs = F.softmax(logits, dim=-1)
    confidence, predictions = probs.max(-1)
    correct = predictions.eq(targets)
    nll = F.cross_entropy(logits, targets, reduction="none")
    bins = torch.clamp((confidence * 10).long(), max=9)
    ece = sum(
        (bins.eq(i).float().mean() *
         (correct[bins == i].float().mean() - confidence[bins == i].mean()).abs()).item()
        for i in range(10) if bins.eq(i).any()
    )
    row = dict(context_length=context_length, policy=policy, threshold=threshold,
               min_loops=MIN_LOOPS if policy == "gate" else "",
               samples=targets.numel(), nll=nll.mean().item(),
               accuracy=correct.float().mean().item(), mean_loops=depths.float().mean().item(),
               ece10=ece, mean_confidence=confidence.mean().item(),
               high_confidence_error=((confidence >= 0.9) & ~correct).float().mean().item())
    for depth in range(1, int(depths.max()) + 1):
        row[f"exit_at_{depth}"] = depths.eq(depth).float().mean().item()
    return row


@torch.no_grad()
def evaluate_gate(model, batches, context_lengths=CONTEXT_LENGTHS, thresholds=THRESHOLDS, progress_callback=None):
    """Same held-out windows for every depth and threshold; no generation sampling."""
    was_training = model.training
    model.eval()
    results = []
    try:
        completed = 0
        total = sum(length <= model.block_size for length in context_lengths) * len(batches)
        for length in context_lengths:
            if length > model.block_size:
                continue
            logits_by_depth = [[] for _ in range(model.n_loop)]
            targets_all = []
            for inputs, targets in batches:
                # Position length-1 has exactly `length` context tokens.
                targets_all.append(targets[:, length - 1].cpu())
                for i, logits in enumerate(model.logits_at_each_loop(inputs[:, :length])):
                    logits_by_depth[i].append(logits[:, -1, :].cpu())
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, total)
            target = torch.cat(targets_all)
            stack = torch.stack([torch.cat(parts) for parts in logits_by_depth])
            n = target.numel()
            for depth in range(1, model.n_loop + 1):
                row = summarize(stack[depth - 1], target, torch.full((n,), depth),
                                length, "fixed", "")
                results.append(row)
            confidence = stack.softmax(-1).amax(-1)
            for threshold in thresholds:
                eligible = confidence.clone()
                eligible[:MIN_LOOPS - 1] = -1
                hits = eligible >= threshold
                hits[-1] = True
                chosen = hits.int().argmax(dim=0)
                selected = stack[chosen, torch.arange(n)]
                results.append(summarize(selected, target, chosen + 1,
                                         length, "gate", threshold))
    finally:
        model.train(was_training)
    # Keep a stable rectangular CSV schema even when no sample exits at some depths.
    for row in results:
        for depth in range(1, model.n_loop + 1):
            row.setdefault(f"exit_at_{depth}", 0.0)
    return results
