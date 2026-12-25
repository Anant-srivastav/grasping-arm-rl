# Saved test results

The numbers in the README and the report come from these files. Every test uses the same 500 episodes (seed 12345) unless the file says otherwise. The training runs themselves (`runs/`, 118 MB of weights and logs) are not in git.

| File | What it holds | Rebuild with |
|---|---|---|
| `tests.json` | Every saved test, keyed by its path under `runs/`, with the test conditions where the script saved them. Students also have their validation success per iteration | `python -m scripts.collect_results` |
| `teachers.json` | Scripted and PPO teachers on held-out scenes and rotated cubes, with success by cube angle | `python -m scripts.eval_teachers` |
| `wrist_diagnosis.json` | How the PPO-taught wrist student fails, clean camera: outcome and final state per episode, and its turns against the teacher's | `python -m scripts.diagnose_wrist` |
| `wrist_diagnosis_smooth_best.json`, `wrist_diagnosis_smooth_latest.json` | The same for the scripted-taught wrist student, 200 episodes each | `python -m scripts.diagnose_wrist ... scripted --per-env 4` |

In `runs/heldout/` and the PPO runs, the file name gives the test: `cyl` cylinders, `small` 2.5-3 cm, `large` 5-6 cm, `table` / `held` shoves, `latest` the final checkpoint. For the shove-trained student, `par_best_*` and `par_latest_*` are identical because its last iteration was also its best.

Not in these files: training-curve and diagnostic numbers (dips during training, held-out losses, episode traces, squeeze forces, simulation speed). They were read from the run logs or printed by one-off checks, and a few early runs (such as the 8.4% clone in lesson 8) were overwritten.
