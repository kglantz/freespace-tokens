"""Checks the log of a finished scripts/train_2d.py run (the data actually seen, not the code that should see it).

  * steps numbered 1..S without gaps; epochs in order
  * every epoch visits every training question exactly once (the same n_train questions each epoch), in a new order
  * val loss at step 0, at every --val-every step and at the end of every epoch; val score at step 0 and at the end
  * the final adapter saved (and one per epoch with --epoch-adapters)

Usage: python tests/check_log_2d.py runs_2d/b1_overfit
"""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = [json.loads(line) for line in open(run / "log.jsonl")]
summary = json.loads((run / "summary.json").read_text())
args = summary["args"]
train = [r for r in rows if "train_loss" in r]
S, n = summary["steps"], summary["n_train"]
assert [r["step"] for r in train] == list(range(1, S + 1))
epochs = sorted({r["epoch"] for r in train})
assert epochs == list(range(int(args["epochs"]))) and [r["epoch"] for r in train] == sorted(r["epoch"] for r in train)
orders = [[i for r in train if r["epoch"] == e for i in r["ids"]] for e in epochs]
assert all(len(o) == n and len(set(o)) == n for o in orders) and all(set(o) == set(orders[0]) for o in orders)
assert n == 1 or all(a != b for a, b in zip(orders, orders[1:]))
accum = int(args["grad_accum"])
ends = [a["step"] for a, b in zip(train, train[1:] + [None]) if b is None or b["epoch"] != a["epoch"]]
assert all(len(r["ids"]) == accum for r in train if r["step"] not in ends)   # only an epoch's last step may be smaller
assert "val_loss" in rows[0] and "val_score" in rows[0] and rows[0]["step"] == 0
every = int(args["val_every"])
assert all(("val_loss" in r) == (r["step"] % every == 0 or r["step"] in ends) for r in train)
assert "val_score" in rows[-1] and rows[-1]["step"] == S
assert args["epoch_adapters"] != "True" or all((run / f"adapter_epoch{e + 1}" / "adapter_config.json").exists()
                                               for e in epochs)
assert (run / "adapter" / "adapter_config.json").exists()
print(f"log OK: {len(epochs)} epochs x {n} questions, each epoch every question exactly once in a new order; "
      f"{S} steps of {accum}; val loss at step 0, every {every} steps and each epoch end; "
      f"train loss {train[0]['train_loss']:.3f} -> {train[-1]['train_loss']:.3f}, "
      f"val score {rows[0]['val_score']['overall']:.3f} -> {rows[-1]['val_score']['overall']:.3f}")
