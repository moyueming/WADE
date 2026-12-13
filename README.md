<div align="center">

<a href="https://wade-eda.pages.dev/"><img src="assets/readme-wordmark.svg" alt="WADE" width="960"></a>
<p><strong>Learning User Intent for Interactive Data Exploration</strong></p>

**[Visit the Project Website ↗](https://wade-eda.pages.dev/)**

[Method](#method) · [Installation](#setup) · [Data Preparation](#data) · [Run Experiments](#experiments) · [Weights](#weights)

</div>

## 📌 Overview

WADE learns a **terminal reward and stepwise feedback** from expert comparisons of exploration trajectories. We apply it to PPO and Qwen3.5-9B on the SDSS Galaxy table and refresh feedback once halfway through training.

<a name="method"></a>
## 🧩 Method Overview

<p align="center">
  <img src="assets/method-loop.svg" width="688" alt="An expert LLM judge compares Galaxy exploration trajectories. WADE fits a trajectory reward and uses terminal and stepwise feedback to refine PPO and Qwen.">
</p>

<a name="setup"></a>
## ⚙️ Installation

From the repository root, use Python 3.11 or 3.12 and Bash (Git Bash on Windows):

```bash
python -m pip install -e '.[dev]'
python -m pytest -q rl-agents/tests llm-agents/grpo/test_grpo.py
```

<a name="data"></a>
## 📦 Data Preparation

Restore the Galaxy table (2,616,449 rows), verify its checksum and make it available to both agents:

```bash
set -e
mkdir -p evaluation/galaxy
cat evaluation/galaxy_parts/galaxies.tar.gz.a{a,b,c,d,e,f} | tar -xz -C evaluation/galaxy
echo '4a8af7c032745039e43fd7dd3abf2720da84a021e3f81c6e67f2e0d970f2e072  evaluation/galaxy/galaxies.csv' | sha256sum -c -
for agent in rl-agents llm-agents; do
  mkdir -p "$agent/data/galaxy"
  cp -n evaluation/galaxy/galaxies.csv "$agent/data/galaxy/galaxies.csv"
done
```

<a name="experiments"></a>
## 🚀 Run Experiments

### RL agent · PPO

Train each policy for **204,800 interactions per seed** (seeds 0–4). PPO + WADE fits feedback before training and refreshes it at step 102,400. Each round collects 500 trajectory pairs across the five seeds: 250 share the first 5 decisions and 250 share the first 10. This lets the judge compare how agents proceed both early in a session and halfway through it, with the same number of decisions left for both branches of each pair. Evaluation uses 20 sessions per seed and 20 decisions per session. Across the five seeds, the final evaluation covers 100 trajectories per policy.

Run PPO + WADE with the five-seed runner. Set `KREDA_JUDGE_API_KEY`, `JUDGE_BASE_URL` and `MAX_CALLS` (the expert call budget per round) before labeling.

```bash
run() { python rl-agents/run_five_seeds.py cpu "$@" --method ppo; }
label() { run label --round "$1" --base-url "$JUDGE_BASE_URL" --max-calls "$MAX_CALLS"; }
run prepare
label initial
run fit --round initial
run midpoint
run refresh
label refresh
run fit --round refresh
run refine
```

For plain PPO, use `run controls`. The runner also supports A2C, DQN and REINFORCE (`cpu`), and DORA and ATENA (`native`). The WADE transfer experiments use A2C, DORA and ATENA.

### LLM agent · Qwen3.5-9B

Install `python -m pip install -e '.[llm]'` and download the pinned [Qwen3.5-9B base model](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a). The training launchers use Ascend, CANN and `torch_npu`; mount the base model at `/model` and the restored Galaxy directory at `/galaxy`.

For GRPO + LoRA + WADE, use `llm-agents/supervision/` to prepare initial feedback, then `llm-agents/grpo/phase-one/` for groups 1–16. After collecting and labeling midpoint pairs, run `llm-agents/grpo/phase-two/launch.sh fit` and `train` on the server with the group 16 checkpoint and training state. Training uses rank-4 LoRA and 32 groups of four 20-decision trajectories (2,560 decisions). For 50 matched evaluation sessions of up to 20 decision rounds, set `WADE_BASE_MODEL` and `WADE_IMAGE` and run `bash llm-agents/evaluation/final50/launch.sh`.

Comparisons include frozen Qwen3.5 (0.8B, 4B and 9B), Gemma 3 4B IT, DeepAnalyze-8B and Qwen3.5-9B trained with execution feedback. Reward ablations compare fixed WADE feedback with curiosity and ATENA-style rewards.

<a name="weights"></a>
## 📁 Data and Weights

- **RL weights.** Load the `policy.pth` for the desired training seed (0–4). [Download PPO policies](weights/WADE-RL-EDA-PPO-weights-only.zip)
- **LLM weights.** Load the adapter on the pinned Qwen3.5-9B base model listed above. The archive contains only the adapter. [Download LoRA adapter](weights/WADE-LLM-EDA-GRPO-LoRA-weights-only.tar.gz)

- **Expert review inputs:** [RL trajectories](rl-agents/main-method-expert-trajectories/) and [LLM trajectories](llm-agents/main-method-expert-trajectories/) contain 500 and 1,000 pairs per round, respectively, for both initial and midpoint supervision. Both LLM rounds include the training archives and labels.
- **Evaluation records:** [Blind judgment and Galaxy distribution-shift scores](trajectory-data/) are archived summaries whose correspondence to the original policy logs remains unverified.
- **Shifted Galaxy table:** [Data, sampling script and manifest](evaluation/galaxy_shift/) for a 523,290-row subset. The share of bright galaxies rises from about 50% to 75% to test frozen agents under a change in brightness distribution.
- **Execution ablation:** [Implementations, trajectories and runtimes](evaluation/aewo-execution-ablation.zip) for independent execution, exact-result caching and AEWO at concurrency 4, 8 and 12.
