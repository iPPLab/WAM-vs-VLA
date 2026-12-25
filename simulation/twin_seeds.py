"""Ordered RoboTwin candidate seeds. Only completed policy trials count toward the quota."""

import json
from dataclasses import dataclass


@dataclass
class Cursor:
    seed: int
    trial: int = 0
    instruction: str | None = None


class SeedSearch:
    def __init__(self, cfg):
        self.start = cfg["start_seed"]
        self.quota = cfg["episodes_per_task"]
        self.tasks = cfg["tasks"]
        maximum = cfg["max_candidates_per_task"]
        self.stop = 2**32 if maximum is None else self.start + maximum
        if not 0 <= self.start < self.stop <= 2**32 or not 0 < self.quota <= self.stop - self.start:
            raise ValueError("Invalid RoboTwin seed range or episode quota")
        if len(set(self.tasks)) != len(self.tasks) or not self.tasks:
            raise ValueError("Expected distinct RoboTwin tasks")
        if type(cfg["retries"]) is not int or cfg["retries"] < 0:
            raise ValueError("RoboTwin retries must be a nonnegative integer")
        self.index = 0
        self.cursor = Cursor(self.start)
        self.journal = None

    @property
    def task(self):
        return self.tasks[self.index] if self.index < len(self.tasks) else None

    def record(self, *, instruction=None, rejected=None):
        cur = self.cursor
        if self.task is None or cur.seed >= self.stop or cur.instruction is not None:
            raise ValueError("Cannot replace an accepted seed or exceed the candidate range")
        if bool(instruction) == bool(rejected):
            raise ValueError("A candidate needs either an instruction or a rejection reason")
        if self.journal:
            item = dict(task=self.task, seed=cur.seed, instruction=instruction, rejected=rejected)
            self.journal.write(json.dumps(item) + "\n")
            self.journal.flush()
        if instruction:
            cur.instruction = instruction
        else:
            cur.seed += 1

    def finish(self, row):
        cur = self.cursor
        expected = (self.task, cur.seed, cur.trial, cur.instruction)
        actual = (row["task"], row["seed"], row["trial"], row["instruction"])
        if not cur.instruction or actual != expected or type(row["success"]) is not bool:
            raise ValueError("RoboTwin result does not match the accepted scene")
        if cur.trial + 1 == self.quota:
            self.index += 1
            self.cursor = Cursor(self.start)
        else:
            self.cursor = Cursor(cur.seed + 1, cur.trial + 1)

    def attach(self, journal, metadata, completed, resume):
        """Replay decisions before appending. A last acceptance may have no result yet."""
        if resume:
            journal.seek(0)
            if json.loads(journal.readline()) != metadata:
                raise ValueError("RoboTwin model or protocol changed")
            done = 0
            for line in journal:
                item = json.loads(line)
                if (item["task"], item["seed"]) != (self.task, self.cursor.seed):
                    raise ValueError("RoboTwin seed journal is out of order")
                self.record(instruction=item["instruction"], rejected=item["rejected"])
                if self.cursor.instruction and done < len(completed):
                    row = completed[done]
                    if any(row.get(k) != v for k, v in metadata.items()):
                        raise ValueError("RoboTwin results contain another model or protocol")
                    self.finish(row)
                    done += 1
            if done != len(completed):
                raise ValueError("Missing seed decisions for completed trials")
        else:
            journal.write(json.dumps(metadata) + "\n")
            journal.flush()
        self.journal = journal
