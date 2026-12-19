# CLEAR-Action

When a camera sees several possible targets, should a simulated Franka Panda reach, ask for clarification, or wait for a better view? This research prototype separates target selection from grasp execution so each decision can be evaluated independently.

## Quick check

Use Python 3.11 or newer in a fresh checkout. The policy tests use only the standard library. On Windows, use a short checkout path to accommodate nested experiment folders.

```powershell
python verify_archive.py
python -m zipfile -e simulation.zip sim
cd sim
python -m unittest discover -s tests
python -m unittest discover -s Stage2_Franka/Stage3_Grasp/tests
```

The recovery check verified 66 files and parsed 31 Python sources. All six Stage 1 policy tests and seven Stage 3 scoring tests passed. These checks cover archive integrity, syntax, baseline decisions and grasp scoring. Camera rendering, model training and grasp execution remain unverified.

## Experiment map

The archive preserves the relative paths the scripts use to find earlier stages. Start at the extracted root.

| Stage | Where to look | What it does |
| --- | --- | --- |
| 1 | `clear_action/core.py`, `scene/tabletop.xml` | Compare decision policies and define the tabletop scene. |
| 2 | `Stage2_Franka/scripts` | Download the Panda model and run reach experiments. |
| 3 | `Stage2_Franka/Stage3_Grasp/scripts` | Replay an alternate goal using an earlier controller. |
| 4A-C | `Stage2_Franka/Stage4_Perception` | Compare color rules, a pixel classifier and a U-Net on RGB observations. |
| 4D-E | Under `Stage4C_CNN/Stage4D_Decisions` | Evaluate selective decisions and estimate object-level risk. |
| 5A-B | Under `Stage4E_ObjectRisk/Stage5A_Bridge` | Build a read-only handoff, then test a vision-guided grasp in simulation. |
| 5D | `Stage5D_v2` | Schedule observations around occlusion. |

## What remains to reproduce the full pipeline

- The root requirements file pins MuJoCo for Stage 1. Later modules also use Pillow, NumPy and PyTorch. Review the Windows launchers for interpreter and environment assumptions before use.
- Retrieve the Franka assets using the Stage 2 downloader. The archive now includes the [v7 controller](grasp_task_v7.py) and [scoring module](metrics.py) together under `Stage2_Franka/Stage3_Grasp/scripts`. The controller call matches the scoring function signature. The tests use synthetic observations and do not run the robot simulation.
- Train or restore the Stage 4C CNN and Stage 4E risk model. Frozen weights and experiment outputs are absent.
- Stage 5D expects `CLEAR_ACTION_STAGE5B_DIR` to point to a compatible Stage 5B folder with local patches. Check its preflight before attempting a replay.

This snapshot contains simulation code only. It excludes interview material, presentation assets, machine-specific notes and bytecode caches.

