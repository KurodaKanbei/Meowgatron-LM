"""VPP compute order and matched point-to-point transfers."""

from collections import deque
from functools import lru_cache
from typing import NamedTuple

import torch
import torch.distributed as dist


class Action(NamedTuple):
    forward: bool
    stage: int  # Logical stage, in model order.
    batch: int

    def downstream(self, stages):
        stage = self.stage + (1 if self.forward else -1)
        if 0 <= stage < stages:
            return Action(self.forward, stage, self.batch)
        return None


def _rank_order(rank, pp, chunks, batches):
    # Work through one group of microbatches on a chunk before switching.
    rounds = max(1, batches // pp)
    if batches % rounds:
        raise ValueError(
            f"VPP requires {batches} microbatches to be divisible by {rounds} rounds "
            "(max(1, microbatches // pipeline_size))"
        )
    group_size = batches // rounds
    group_order = [
        (chunk, batch)
        for start in range(0, batches, group_size)
        for chunk in range(chunks)
        for batch in range(start, start + group_size)
    ]
    forward = [Action(True, c * pp + rank, m) for c, m in group_order]
    backward = [Action(False, (chunks - 1 - c) * pp + rank, m) for c, m in group_order]
    warmup = min(len(forward), group_size * (chunks - 1) + 2 * (pp - rank - 1))
    steady = len(forward) - warmup
    return deque(
        forward[:warmup]
        + [op for pair in zip(forward[warmup:], backward[:steady]) for op in pair]
        + backward[steady:]
    )


def _ready(action, done, stages):
    forward, stage, batch = action
    if forward:
        return stage == 0 or Action(True, stage - 1, batch) in done
    return Action(True, stage, batch) in done and (
        stage == stages - 1 or Action(False, stage + 1, batch) in done
    )


@lru_cache(maxsize=16)
def schedule(pp, chunks, batches):
    """Group independent compute actions into columns, one action per rank."""
    orders = [_rank_order(rank, pp, chunks, batches) for rank in range(pp)]
    done = set()
    columns = []
    while any(orders):
        column = []
        for order in orders:
            action = order[0] if order else None
            if action is not None and _ready(action, done, pp * chunks):
                column.append(order.popleft())
                continue
            column.append(None)
        if not any(column):
            raise RuntimeError("unsatisfied VPP schedule dependencies")
        done.update(action for action in column if action is not None)
        columns.append(tuple(column))
    return tuple(columns)


def _vocab_schedule(pp, chunks, batches):
    """Schedule all-rank heads with decoder work, using F:B = 1:2."""
    orders = [_rank_order(rank, pp, chunks, batches) for rank in range(pp)]
    active = [None] * pp
    finish = [0] * pp
    done = set()
    columns = []
    time = 0
    pending_loss = None
    stages = pp * chunks
    while any(orders) or any(active):
        for rank, action in enumerate(active):
            if action is not None and finish[rank] == time:
                done.add(action)
                active[rank] = None
                if action.forward and action.stage == stages - 1:
                    pending_loss = action.batch

        if pending_loss is not None and not any(active):
            columns.append((None, pending_loss))
            pending_loss = None
            continue

        column = [None] * pp
        if pending_loss is None:
            # Pick the last rank first, reserving its next head ahead of an
            # independent backward that would occupy another head participant.
            for rank in reversed(range(pp)):
                if active[rank] is not None or not orders[rank]:
                    continue
                action = orders[rank][0]
                if not _ready(action, done, stages):
                    continue
                last = active[-1]
                if last is not None and last.forward != action.forward:
                    continue
                column[rank] = active[rank] = orders[rank].popleft()
                finish[rank] = time + (1 if action.forward else 2)
        if any(column):
            columns.append((tuple(column), None))
        if not any(active):
            if any(orders):
                raise RuntimeError(
                    "unsatisfied vocabulary-parallel schedule dependencies"
                )
            break
        time = min(
            finish[rank] for rank, action in enumerate(active) if action is not None
        )
    return tuple(columns)


@lru_cache(maxsize=16)
def communication_schedule(pp, chunks, batches, overlap, vocab_parallel=False):
    """Interleave compute and exchanges; split activations and gradients for overlap."""
    operations = [[] for _ in range(pp)]
    directions = ((True,), (False,)) if overlap else ((True, False),)
    columns = (
        _vocab_schedule(pp, chunks, batches)
        if vocab_parallel
        else ((column, None) for column in schedule(pp, chunks, batches))
    )
    for column, loss_batch in columns:
        if loss_batch is not None:
            for rank in range(pp):
                operations[rank].append(("loss", loss_batch))
            continue
        # With overlap, post activation receives before independent backward work.
        for phase in directions:
            transfers = [[] for _ in range(pp)]
            for rank, action in enumerate(column):
                if action is None or action.forward not in phase:
                    continue
                operations[rank].append(("compute", action))
                consumer = action.downstream(pp * chunks)
                if consumer is not None:
                    transfers[rank].append(("send", action))
                    transfers[consumer.stage % pp].append(("recv", consumer))
            for rank, batch in enumerate(transfers):
                if batch:
                    operations[rank].append(("exchange", tuple(batch)))
    return tuple(tuple(ops) for ops in operations)


def run_vpp(
    forward,
    backward,
    pp_ranks,
    group,
    rank,
    chunks,
    batches,
    shape,
    device,
    overlap,
    loss=None,
    dtype=torch.float32,
):
    pp = len(pp_ranks)
    received = {}
    sends = deque()
    output = None
    for operation, payload in communication_schedule(
        pp, chunks, batches, overlap, loss is not None
    )[rank]:
        # Keep send storage alive until the backend has finished reading it.
        while sends and all(work.is_completed() for work in sends[0][1]):
            sends.popleft()
        if operation == "loss":
            loss(payload)
            continue
        if operation == "compute":
            action = payload
            incoming = None
            if action in received:
                incoming, works = received.pop(action)
                for work in works:
                    work.wait()
                # The send queue shares this batch; each Work is waited once.
                works.clear()
            chunk = action.stage // pp
            if action.forward:
                output = forward(action.batch, incoming, chunk)
            else:
                output = backward(action.batch, incoming, chunk)
            continue

        p2p_ops = []
        incoming = []
        send_tensor = None
        for transfer, action in payload:
            direction = 1 if action.forward else -1
            if transfer == "send":
                tensor = send_tensor = output.detach()
                peer = (action.stage + direction) % pp
                op = dist.isend
            else:
                tensor = torch.empty(shape, dtype=dtype, device=device)
                incoming.append((action, tensor))
                peer = (action.stage - direction) % pp
                op = dist.irecv
            p2p_ops.append(dist.P2POp(op, tensor, pp_ranks[peer], group))
        works = dist.batch_isend_irecv(p2p_ops)
        if not overlap:
            for work in works:
                work.wait()
            works.clear()
        for action, tensor in incoming:
            received[action] = (tensor, works)
        if send_tensor is not None and works:
            sends.append((send_tensor, works))
    for tensor, works in sends:
        for work in works:
            work.wait()
