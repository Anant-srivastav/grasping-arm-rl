# Status, 24 December 2026

**The project is finished except one retraining.** Everything is merged into local `main`. Nothing has been pushed or published.

## Finished

- M0-M5: environment, PPO, randomized scenes, demos vs RL, camera students, write-up.
- Best camera student (`runs/dagger_m2_ppo_mix_s0/best.pt`): 100% on 500 randomized test episodes, 99.6% with a noisy camera, 91.4% on rotated cubes it never trained on.
- Teacher with a turning wrist: 99.6% on rotated cubes.
- All 42 tests pass. Saved test results are in [docs/results/](docs/results/README.md).

## The wrist camera student failed because of a bug

It scored 38.0% (clean camera). The training loss skipped the new wrist output, so the student never learned to turn its hand. The saved weights prove it: that output never changed from its random start. The loss is fixed and has a test. The student has **not** been retrained, so its score says nothing yet about whether the idea works.

## Left (heavy, wait until the fork study ends, about 27-28 December)

| Job | Time | Needed? |
|---|---|---|
| Retrain the wrist student, then test it (command below) | 4-5 hours | Yes, to answer the wrist question |
| Test the smooth-teacher mix student on the clean camera alone | about 10-15 minutes | Small gap, noted in the README |
| Second seeds for BC vs DAgger on randomized scenes, and for the shove student | about 3-5 hours each | Optional; both results rest on one seed |

Camera jobs need about 3.2 GB each: run at most 2 at a time.

```bash
nice -n 10 .venv/bin/python -m scripts.train_dagger --run runs/dagger_m2_wrist_mix2_s0 --iters 10 --eps-first 200 --eps-per-iter 60 --threads 2 --depth-noise 0.01 --dropout 0.05 --rgb-noise 8 --noise-mix 0.5 --teacher runs/ppo_m2_wrist2_s0/latest.pt --cfg '{"rand": true, "yaw": true, "wrist": true}'
```

## Anant's steps

1. Say when to start the retraining.
2. Choose a license. The model card says `mit` as a placeholder, and the repository has no LICENSE file.
3. Read the README, then approve any push to GitHub or upload of the model.
4. Before talking about the project, go through "What you should own" in [PLAN.md](PLAN.md).
5. Turn off the 3-times-a-day reminder ("check on the grasping-arm project", under Scheduled in the app). It can go now: the queue it watches has finished.
