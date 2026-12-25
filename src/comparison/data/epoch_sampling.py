import hashlib
import math
from collections import OrderedDict
from threading import Lock

import numpy as np


class EpochWindowSampler:
    def __init__(self, total, global_batch, seed, *, tail="masked_no_io", expected_hashes=None):
        if any(type(x) is not int for x in (total, global_batch, seed)):
            raise ValueError("epoch sampler sizes and seed must be integers")
        if min(total, global_batch) <= 0 or seed < 0:
            raise ValueError("invalid epoch sampler sizes or seed")
        self.total, self.global_batch, self.seed = (total, global_batch, seed)
        if tail not in ("masked_no_io", "repeat_initial"):
            raise ValueError("unknown epoch tail policy")
        self.tail = tail
        self.expected_hashes = expected_hashes
        self.steps_per_epoch = math.ceil(total / global_batch)
        self._epochs, self._lock = (OrderedDict(), Lock())

    def permutation(self, epoch):
        import torch

        with self._lock:
            if epoch not in self._epochs:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(self.seed + epoch)
                order = torch.randperm(self.total, generator=generator, device="cpu").numpy()
                if self.expected_hashes is not None:
                    actual = hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest()
                    if self.expected_hashes.get(str(epoch)) != actual:
                        raise ValueError("epoch permutation differs from persisted training recipe")
                order.flags.writeable = False
                self._epochs[epoch] = order
                while len(self._epochs) > 2:
                    self._epochs.popitem(last=False)
            self._epochs.move_to_end(epoch)
            return self._epochs[epoch]

    def positions(self, step, slots):
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        slots = np.asarray(slots)
        if slots.ndim != 1 or slots.dtype.kind not in "iu":
            raise ValueError("batch slots must be a vector of integers")
        if (
            np.any(slots < 0)
            or np.any(slots >= self.global_batch)
            or len(np.unique(slots)) != len(slots)
        ):
            raise ValueError("invalid or duplicate batch slots")
        epoch, batch = divmod(step, self.steps_per_epoch)
        offsets = batch * self.global_batch + slots
        if self.tail == "repeat_initial":
            return self.permutation(epoch)[offsets % self.total]
        valid = offsets < self.total
        result = np.full(len(slots), -1, np.int64)
        result[valid] = self.permutation(epoch)[offsets[valid]]
        return result
