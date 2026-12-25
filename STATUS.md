# Status, 25 December 2026

**The project is finished.** Everything is on local `main`. Nothing has been pushed or published.

## Results

- M0-M5: environment, PPO, randomized scenes, demos vs RL, camera students, write-up.
- Best camera student (`runs/dagger_m2_ppo_mix_s0/best.pt`): 100% on 500 randomized test episodes, 99.6% with a noisy camera, 91.4% on rotated cubes it never trained on.
- Teacher with a turning wrist: 99.6% on rotated cubes.
- All 42 tests pass. Saved test results are in [docs/results/](docs/results/README.md).

## What did not work

A camera student with a turning wrist. On rotated cubes, clean camera, 500 episodes: 38.0% with a bug in the training loss, 66.2% after the fix, 45.0% with a smoother teacher. The failure check shows it does not read the cube's angle from the image. The student without a wrist scores 91.4%, so use that one. Details are in the README, "Rotated cubes and a turning wrist".

## Optional, not needed

Second seeds for BC vs DAgger on randomized scenes and for the shove student. Both results rest on one seed, and the report says so.

## Anant's steps

1. Choose a license. The model card says `mit` as a placeholder, and the repository has no LICENSE file.
2. Read the README, then approve any push to GitHub or upload of the model.
3. Before talking about the project, go through "What you should own" in [PLAN.md](PLAN.md).
4. Turn off the 3-times-a-day reminder ("check on the grasping-arm project", under Scheduled in the app).
