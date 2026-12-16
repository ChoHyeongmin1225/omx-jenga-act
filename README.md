# omx-jenga-act

**Stacking a standing Jenga block on another one with a 4-DOF ROBOTIS OpenManipulator-X: a geometric teach-and-replay baseline and an ACT (Action Chunking with Transformers) imitation-learning policy.**

Final project for an *Intelligent Robot Control* course, December 2026.

<p align="center"><img src="docs/act_demo_top.gif" width="480" alt="ACT policy picking block A and stacking it on block B (2x speed)"></p>
<p align="center"><i>ACT policy running on the robot (2× speed). Full-speed videos from three angles:
<a href="docs/videos/act_demo_top.mp4">top</a> · <a href="docs/videos/act_demo_front.mp4">front</a> · <a href="docs/videos/act_demo_side.mp4">side</a></i></p>

| Experiment | Block positions | Where the position comes from | Success |
|---|---|---|---|
| 1. Teach-and-replay | fixed (taped marks) | none (replays taught poses) | **21 / 21** (95% CI 83.9–100%) |
| 2. Tolerance test | block B shifted 5 / 10 mm | none (open loop) | 5 mm: 3/5 and 4/5 · 10 mm: 0/3 and 0/3 |
| 3a. Computed-path demos | random 0–20 mm per axis | measured offsets typed in by a human | **50 / 57** (87.7%, CI 76.3–94.9%) |
| 3b. **ACT policy** | random 0–20 mm per axis | **the policy reads the overhead camera** | **20 / 20** (CI 83.2–100%) |

The open-loop replay fails once block B moves 10 mm. ACT succeeds on layouts shifted by up to 20 mm, so it uses the image to localize the blocks. The gap between 3a and 3b is **not** statistically significant (Fisher exact p = 0.18). The supported claim is "on par with the demonstrator", not "better than it". Confidence intervals are Clopper-Pearson 95%.

![success rates](results/exp3_act/figures/fig_success_compare.png)

## Task and hardware
- **Task:** two Jenga blocks (2.3 × 1.3 × 7.5 cm) stand upright. Pick block A and stand it on top of block B.
- **Arm:** ROBOTIS OpenManipulator-X.
  - 4 DOF and a gripper. There is no wrist roll, so blocks must face the base.
  - 5 × Dynamixel XM430-W350, Protocol 2.0 at 1 Mbps over a U2D2.
  - Controlled directly with `dynamixel_sdk`. No ROS is used.
- **Compute:** NVIDIA Jetson AGX Orin (64 GB). It handles training and inference.
- **Camera:** Logitech C270, 640×480 at 30 fps, with exposure and white balance locked.
  - Experiments 1–2: mounted on the wrist.
  - Experiment 3: fixed above the plate (see *Why the camera moved*).

## Method

### Experiments 1 and 2: two-pose teaching and a computed path
1. **Teach two poses.** With torque off, a person moves the arm by hand to two poses and saves them.
   - Pose 1: the open gripper surrounds block A.
   - Pose 2: the open gripper surrounds block B in the same way.
2. **Plan in task space** (yaw, r, z, pitch). **All heights are computed at the fingertip.**
   - Keyframes: approach → grasp → lift → over B → lower → release → retreat → home.
   - Carry height = A's grasp height + 7.5 cm + 2.5 cm clearance.
   - Place height = A's grasp height + 7.5 cm + 3 mm.
   - Gripper pitch is held at its grasp value while carrying, so the block stays vertical.
3. **Generate the trajectory.** Interpolate between keyframes with min-jerk profiles at 30 Hz. Each frame uses analytic IK from the official URDF dimensions.
4. **Execute.** Stream joint goals with `GroupSyncWrite`.
   - Safety: joint limits, a 0.15 rad per-frame jump check, and an arm-current abort (≈1.2 A).
   - Gripper: current-limited close (≈1.2 A).

Place repeatability in experiment 1 (forward kinematics of measured joints): σ = 0.2–0.3 mm, worst case 0.8 mm.

### Experiment 3a: demonstrations on random layouts
- For each episode the tool draws a layout: block A and block B each get an `edge` and an `in` offset, 0–20 mm in 5 mm steps (see figure below).
- A person places both blocks with a ruler.
- The robot shifts the taught poses by those offsets and executes the same computed path while recording camera, joints and commanded actions at 30 Hz.
- The 50 successful episodes become the ACT training set.

![layout axes](results/exp3_act/figures/fig_layout_axes.png)

### Experiment 3b: ACT policy
- **Implementation:** written from scratch in PyTorch ([`scripts/act.py`](scripts/act.py), about 220 lines). It follows the LeRobot `ACTConfig` defaults. LeRobot itself was not installed, to avoid replacing the Jetson-specific PyTorch build.

**Architecture**
- Vision backbone: ResNet-18 with ImageNet weights and frozen BatchNorm, plus 2D sine positional embeddings.
- Transformer: 4 encoder layers, 1 decoder layer, d = 512.
- CVAE: latent dimension 32. The latent is set to z = 0 at inference.
- Total: 51.7 M parameters.

**Inputs and outputs**
- Input: one overhead image resized to 320×240, plus 5 joint positions.
- Output: a chunk of 100 future actions (4 joint goals and the gripper goal).

**Training**
- Data: 45 training and 5 validation episodes.
- Loss: L1 + 10·KL.
- Optimizer: AdamW, lr 1e-5, batch 8, 30k steps.
- Augmentation: brightness and contrast ±15%, shift ±1 px.
- Time: 77 min on the Orin (6.5 it/s).
- Final validation L1: 0.053.

**Inference** ([`scripts/run_act.py`](scripts/run_act.py))
- Runs at 30 Hz, about 15.6 ms per step, with temporal ensembling (k = 0.01).
- Safety: per-step joint change limited to 0.08 rad, plus the same joint-limit and current-abort checks.
- Stop rule: the run ends once the block has been released and the arm has stayed at home for 0.5 s (see below).

![training curve](results/exp3_act/figures/fig_training_curve.png)
![camera sequence](results/exp3_act/figures/fig_camera_sequence.png)

## Things that went wrong, and what was learned
- **Why the camera moved.** From the wrist camera, the two blocks (27 cm apart) could not be seen together at a useful size. Each block was about 20 px wide at the policy's input resolution. Moving the C270 to a fixed overhead mount solved this.
- **Gripper minimum opening.** The OMX gripper does not fully close, leaving a gap of roughly 2 cm (from the spec as remembered; not re-checked). Gripping the block across its 1.3 cm side therefore failed. Standing the block with its 2.3 cm face toward the base fixed this.
- **Wrist vs. fingertip heights.** The first planner set heights at the wrist joint. When A and B were taught at different pitches, the place pose ended up about 3.5 cm too low. This was caught by an offline check of the planned path, before any run on the robot.
- **ACT restarts after finishing.** Every demonstration ends at home, and home is also the start pose. The memoryless policy therefore started a second pick after returning home. The fix was an executor-side stop rule; the policy itself was not changed.
- **joint4 horn assembled about 90° off.** A software homing offset caused XM430 single-turn re-wrapping and a dangerous long-way rotation. It was recovered in extended-position mode, and the horn was then physically re-seated.

## Limitations
- Evaluation stayed inside the training distribution: 0–20 mm offsets, with block orientation held fixed.
- 20 consecutive successes give a lower CI bound of 83%. Claiming ≥95% would need about 59.
- The camera and lighting were fixed. The camera mount sagged by about 3 px over the session, with no visible effect on results.

## Repository layout
```
scripts/              robot code
  dxl_util.py           Dynamixel helpers, joint limits, current abort, gripper
  kin.py                analytic FK/IK for OpenManipulator-X (wrist point)
  cam.py                C270 capture with locked exposure
  teach_replay.py       teach two poses, computed-path replay, trial logging, random-layout demo collection (--random)
  act.py                ACT model, dataset and training
  run_act.py            run the trained policy on the robot and log trials
  record_demo.py, center_blocks.py, scan.py, move_home.py   early or legacy tools
results/
  exp1_fixed_replay/    report (method, parameters, troubleshooting), trial CSVs, code snapshot
  exp2_tolerance/       tolerance data, analysis script, plot
  exp3_act/             data-collection and evaluation summaries, trial CSVs, training log, figures, figure scripts
```
Most documents under `results/` are written in Korean, and the numbers match this README.

## Model weights
The trained policy is attached to the **[v1.0 release](../../releases)** as `act_v1.zip` (`model.pt`, `config.json`, `stats.npz`, `log.csv`). `stats.npz` holds the normalization statistics and is required for inference.

```bash
# unzip into models/act_v1/, then on the robot:
python3 scripts/run_act.py --model models/act_v1
```
The policy only works with the same camera pose, lighting, plate and block placement scheme it was trained on. Raw episodes (about 3 GB) are not included.

## References
- T. Z. Zhao, V. Kumar, S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), RSS 2023.
- Hugging Face LeRobot `ACTConfig` (used for default hyperparameters).
- ROBOTIS OpenManipulator-X e-Manual and URDF.
