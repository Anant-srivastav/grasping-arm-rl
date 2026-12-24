"""Gather every saved test result under runs/ into docs/results/tests.json (runs/ is not in git).

    uv run python -m scripts.collect_results

Keys are the file paths under runs/. For DAgger and BC students it also stores the validation success
of every iteration, from log.jsonl.
"""
import glob
import json
import os

out = {}
for f in sorted(glob.glob("runs/**/*.json", recursive=True)):
    if os.path.basename(f) == "args.json":
        continue
    d = json.load(open(f))
    log = os.path.join(os.path.dirname(f), "log.jsonl")
    if os.path.basename(f) == "test.json" and os.path.exists(log):
        rows = [json.loads(x) for x in open(log)]
        if "rollout_success" in rows[0]:                 # a student run (PPO logs are far longer)
            d["validation_per_iteration"] = [r["eval_success"] for r in rows]
    if isinstance(d.get("policy"), str) and os.path.isabs(d["policy"]):
        d["policy"] = d["policy"][d["policy"].index("runs/"):]          # no local folder names
    out[f] = d
os.makedirs("docs/results", exist_ok=True)
with open("docs/results/tests.json", "w") as fh:
    json.dump(out, fh, indent=1)
print(len(out), "results")
