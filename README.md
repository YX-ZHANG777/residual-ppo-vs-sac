# Residual RL on Top of Behaviour Cloning: On-Policy vs Off-Policy

## 1. Overview

In this work, two RL algorithms are compared in a simple experiment: PPO (on-policy) and SAC (off-policy). First, a robot arm learns to pick up a cube and move it to a target. It learns this from expert demonstrations, using behaviour cloning (BC). The success rate is 54 %. Then it learns a small correction (residual) with RL. This increases the success rate to 86 % (PPO) and 95 % (SAC).

The idea comes from two papers:

- ResiP: Ankile et al., *From Imitation to Refinement: Residual RL for Precise Assembly*, ICRA 2025. It uses PPO.
- ResFiT: Ankile et al., *Residual Off-Policy RL for Finetuning Behavior Cloning Policies*, ICRA 2026. It uses an off-policy algorithm, but not SAC. In this work, SAC is used as a simple example of an off-policy algorithm.

This work does not reproduce the papers. It has three parts:

1. Main experiment: comparison of PPO and SAC.
2. Ablation study: SAC without demonstrations.
3. Extra experiment: BC with action chunking.

## 2. Experiment setup

### 2.1 Task

The task is `FetchPickAndPlace-v4` from Gymnasium-Robotics. The simulator is MuJoCo. The Fetch robot has an arm with 7 joints and a gripper with two fingers. The robot needs to grasp the cube first and then move it to the target position.

- Observation (input): 28 numbers, such as the position of the gripper, the position and rotation of the cube, the velocities and the target position. No images are used.
- Action (output): 4 numbers. Three are the displacement of the gripper in x, y and z, and one opens or closes the gripper.
- Episode: 50 steps.
- Reward: in each step, 0 if the cube is within 5 cm of the target, and -1 otherwise.
- Success: the cube is within 5 cm of the target at the end of the episode.

The environment generates a random start state for each episode:

- The gripper always starts at the same position.
- The cube is on the table. Its x and y positions are each up to 15 cm away from the gripper. The horizontal distance to the gripper is at least 10 cm.
- The x and y positions of the target are also up to 15 cm away from the gripper. In 50 % of the cases it is at table height. In the other cases it is in the air, up to 45 cm higher.

### 2.2 Expert demonstrations

The expert follows rules written by hand: move above the cube, go down, grasp the cube, and move it to the target. Its success rate is 100 %. 25 demonstrations are collected, with 1250 steps in total. Small random noise is added to the actions that the robot executes, so that the demonstrations cover more different states. BC learns from the actions without noise. The replay buffer of SAC uses the actions that were really executed.

### 2.3 BC policy

The BC network is an MLP with two hidden layers. Each layer has 256 neurons. It learns to output the expert action for each observation. In the main experiment, BC predicts only one action at a time. After training, the BC policy is frozen. PPO and SAC use the same BC policy.

### 2.4 Residual policy

Another small network is trained with RL. It adds a correction to the action of BC:

    a_final = clip( a_BC + 0.2 * a_RL, -1, 1 )

The factor 0.2 keeps the correction small, so that the robot still mostly follows the BC policy. Both papers use a similar factor: 0.1 in ResiP, and 0.1 or 0.2 in the public code of ResFiT.

The inputs of the residual network are the observation and the BC action.

The main difference between PPO and SAC is how they use the data:

- PPO collects data, learns from it and then discards it. After that, it collects new data.
- SAC puts all data into a replay buffer and uses it many times. The 25 demonstrations are also put into the buffer before the training starts.

| | PPO | SAC |
|---|---|---|
| Hidden layers | 2 x 256 (Tanh) | 2 x 256 (ReLU) |
| Critic | one value network (V) | two Q-networks with target networks |
| Uses demonstrations during RL | no | yes (no in the ablation study) |
| Parallel environments | 16 | 4 |
| Gradient steps per environment step | about 0.05 | about 1 |
| Environment steps per run | 1M | 300k |
| Discount factor | 0.98 | 0.98 |
| Learning rate | 3e-4 | 3e-4 |

The PPO and SAC code is adapted from [CleanRL](https://github.com/vwxyzjn/cleanrl) (MIT licence).

### 2.5 Evaluation

All policies are evaluated on the same 50 start states. These states are not used for the demonstrations. The BC policies with different chunk lengths in Section 3.3 (a) are evaluated on 100 episodes. During training, PPO is evaluated every 16k environment steps and SAC every 10k environment steps. Each RL experiment is repeated with 5 random seeds. The results are shown as mean ± standard deviation. The number of environment steps to reach 80 % is the step at which the mean of 3 evaluations in a row is above 80 % for the first time. The mean is used because a single evaluation can be high by chance.

## 3. Results

| Method | Success at 100k steps | Final success (mean of last 3 evaluations) | Environment steps to reach 80 % |
|---|---|---|---|
| BC only | 54 % | 54 % | - |
| PPO | 79 ± 3 % | 86 ± 3 % | 166k ± 42k |
| SAC | 93 ± 3 % | 95 ± 3 % | 36k ± 5k |
| SAC without demonstrations | 86 ± 14 % | 95 ± 3 % | 64k ± 63k |
| BC only, 8-step chunks | 30 % | 30 % | - |
| PPO, BC with 8-step chunks | 51 ± 9 % | 80 ± 5 % | 723k ± 181k |

### 3.1 PPO vs SAC

![success curves](results/success_curves.png)

*Success rate during training, mean ± standard deviation over 5 seeds. The dashed line is BC only.*

- Both PPO and SAC are clearly better than BC only.
- To reach 80 %, PPO needs more than 4 times as many environment steps as SAC. This agrees with the claim of ResFiT that off-policy RL is more sample efficient.
- At the end of training, SAC has a higher mean success rate than PPO (95 % vs 86 %). However, PPO and SAC also differ in other points, such as the use of demonstrations and the number of gradient steps per environment step. So the better result of SAC cannot be explained only by off-policy vs on-policy.
- SAC needs fewer environment steps, but it takes more computing time per step. So both methods need a similar time to reach 80 %, about 2 to 3 minutes:

| Method | Environment steps | Total time | Time to reach 80 % (estimated) |
|---|---|---|---|
| PPO | 1M | 14 min | 2.3 min |
| SAC | 300k | 24 min | 2.9 min |

*The time was measured with one seed per method.*

### 3.2 SAC without demonstrations

In the main experiment SAC uses the demonstrations during RL, but PPO does not. To check if this is why SAC needs fewer steps, SAC is trained again without demonstrations.

- 4 of 5 seeds reach 80 % after 30k to 40k steps. This is similar to SAC with demonstrations. So even without demonstrations, SAC needs fewer steps than PPO in most runs.
- The other seed dropped to 4 % at 20k steps and needed 190k steps to reach 80 %. This happened in only one seed, so it may just be chance.

### 3.3 Action chunking

With action chunking, BC predicts several actions at once and executes all of them without looking at new observations. In ResiP, the residual policy still corrects the action at every step. Here this idea is tested with a BC policy that predicts 8 actions.

![action chunking](results/chunking.png)

*(a) BC only with different chunk lengths K (number of actions predicted at once), 5 BC seeds. (b) PPO on top of BC with K = 1 and K = 8, 5 RL seeds.*

- BC becomes worse with chunks of 4 or more actions. K = 2 is about the same as K = 1.
- The residual policy can correct many of these errors. This agrees with the idea of ResiP.
- However, PPO needs many more environment steps with K = 8 than with K = 1.

BC becomes worse because it is harder to predict many actions at once, and because the robot cannot react during a chunk. The residual policy looks at a new observation in every step, so it can correct these errors. This is similar to both papers, where the residual policy also corrects a BC policy with action chunking. The difference is that action chunking helps BC in ResiP, but not here. A possible reason is that ResiP uses human demonstrations and longer tasks, while the expert here follows simple rules.

## 4. Differences from the papers

| | Papers | This work |
|---|---|---|
| Task | precise assembly (ResiP), simulation and real robot (ResFiT) | pick and place in simulation |
| Demonstrations | from humans, in ResFiT partly generated with DexMimicGen | from a rule-based expert |
| BC policy | diffusion policy (ResiP), ACT (ResFiT), both with action chunking | small MLP, mainly without action chunking |
| Off-policy RL | DDPG-style, more than one update per step, 3-step returns, critic ensemble, 50 % demonstrations in each batch | standard SAC, one update per step, 1-step returns, two critics, demonstrations added to the buffer only once |

## 5. How to rerun

Requirements: Linux, [pixi](https://pixi.sh) (or Python 3.12 + pip). No GPU needed, everything runs on CPU.

```bash
pixi install                 # creates the environment from pixi.toml / pixi.lock

# Redo everything from scratch
pixi run test-expert         # scripted expert: prints ~100 % success
pixi run collect-demos-25    # 25 demos -> data/demos_25.npz
pixi run train-bc            # BC -> runs/bc/bc_25.pt, prints its success rate (54 % in our run, 48 % when retrained on another PC)
for s in 0 1 2 3 4; do pixi run train-ppo --seed $s; done   # residual PPO, 1M steps each
for s in 0 1 2 3 4; do pixi run train-sac --seed $s; done   # residual SAC, 300k steps each
for s in 0 1 2 3 4; do                                      # ablation: SAC without demos
  pixi run train-sac --demos '' --seed $s --run-dir runs/residual_sac_nodemo/seed$s
done
pixi run train-bc-chunk8     # action chunking: BC -> runs/bc/bc_25_chunk8.pt (~30 %)
for s in 0 1 2 3 4; do
  pixi run train-ppo --bc runs/bc/bc_25_chunk8.pt --seed $s --run-dir runs/residual_ppo_chunk8/seed$s
done
echo "chunk,bc_seed,success_open_loop,success_replan_every_step" > results/bc_chunking.csv
for K in 1 2 4 8 16; do for s in 0 1 2 3 4; do   # BC alone for several chunk lengths
  pixi run python scripts/train_bc.py --demos data/demos_25.npz --chunk $K --seed $s --episodes 100 \
    --out runs/bc_sweep/k${K}_s$s.pt --csv results/bc_chunking.csv
done; done
pixi run plot
```

Without pixi: `pip install -r requirements.txt && export PYTHONPATH=src`, then run the commands behind each task
in `pixi.toml` with `python`.

To start from exactly our BC policies, skip the two `train-bc` steps; the trained networks are in the repository.

## 6. Use of AI tools

Claude Code (Anthropic) was used for the code part of this project:

- **Setup:** Set up the Pixi environment.
- **Implementation:** Wrote initial drafts of the scripted expert, behavior cloning (BC) training, and evaluation code based on my specifications.
- **RL code:** Helped adapt the PPO and SAC implementations from CleanRL to residual actions.
- **Testing:** Wrote test scripts based on predefined checks.
- **Experiments:** Wrote scripts to run experiments across all seeds according to the predefined experimental design.
- **Plots:** Wrote the plotting script.
- **Documentation:** Corrected the English wording and formatting of this README.

## 7. Files

| Folder | File | Content |
| --- | --- | --- |
| `scripts/` | `test_expert.py` | checks the success rate of the scripted expert |
| | `collect_demos.py` | records the demonstrations of the expert |
| | `train_bc.py` | trains the BC policy |
| | `train_residual_ppo.py` | trains the residual with PPO |
| | `train_residual_sac.py` | trains the residual with SAC |
| | `plot_results.py` | makes the figures and the result tables |
| `src/residual_rl/` | `envs.py` | creates the simulation environment |
| | `expert.py` | rules of the scripted expert |
| | `bc.py` | BC network and action chunking |
| | `evaluate.py` | measures the success rate of a policy |
| | `__init__.py` | empty file, makes the folder a Python package |
| `data/` | `demos_25.npz` | the 25 demonstrations |
| `runs/bc/` | `bc_25.pt` | trained BC policy, predicts 1 action at a time |
| | `bc_25_chunk8.pt` | trained BC policy, predicts 8 actions at a time |
| `results/` | `success_curves.png` | figure in Section 3.1 |
| | `chunking.png` | figure in Section 3.3 |
| main folder | `pixi.toml`, `pixi.lock` | environment and commands for pixi |
| | `requirements.txt` | Python packages for pip |
