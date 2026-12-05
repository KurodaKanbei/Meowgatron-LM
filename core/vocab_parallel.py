"""Output vocabulary shards and cross entropy over a pipeline group."""

import torch
import torch.distributed as dist
from torch.nn import functional as F


class _ReduceInputGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, group):
        ctx.group = group
        return hidden

    @staticmethod
    def backward(ctx, gradient):
        gradient = gradient.contiguous()
        dist.all_reduce(gradient, group=ctx.group)
        return gradient, None


class _VocabParallelCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, start, group):
        maximum = logits.amax(dim=-1)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)

        local_target = targets - start
        owns_target = (local_target >= 0) & (local_target < logits.size(-1))
        local_target = local_target.clamp(0, logits.size(-1) - 1)
        target_logit = logits.gather(-1, local_target.unsqueeze(-1)).squeeze(-1)
        target_logit.sub_(maximum).masked_fill_(~owns_target, 0)

        probabilities = logits - maximum.unsqueeze(-1)
        probabilities.exp_()
        statistics = torch.stack((probabilities.sum(dim=-1), target_logit))
        dist.all_reduce(statistics, group=group)
        probabilities.div_(statistics[0].unsqueeze(-1))

        ctx.save_for_backward(probabilities, local_target, owns_target)
        return (statistics[0].log() - statistics[1]).mean()

    @staticmethod
    def backward(ctx, gradient):
        probabilities, local_target, owns_target = ctx.saved_tensors
        probabilities.scatter_add_(
            -1,
            local_target.unsqueeze(-1),
            -owns_target.unsqueeze(-1).to(probabilities.dtype),
        )
        probabilities.mul_(gradient / local_target.numel())
        return probabilities, None, None, None


def vocab_parallel_loss(hidden, weight, targets, start, group):
    """Return mean cross entropy; backward sums the vocabulary shards' dX."""
    hidden = _ReduceInputGradient.apply(hidden, group)
    return _VocabParallelCrossEntropy.apply(
        F.linear(hidden, weight).float(), targets, start, group
    )
