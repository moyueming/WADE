# WADE: Learning User Intent for Interactive Data Exploration

WADE learns a terminal reward and a stepwise feedback signal from expert comparisons of exploration trajectories. We apply it to PPO and Qwen3.5-9B on the SDSS Galaxy table, refreshing feedback once halfway through training.

## Setup

From the repository root, use Python 3.11 or 3.12 and Bash (Git Bash on Windows):

```bash
python -m pip install -e '.[dev]'
python -m pytest -q rl-agents/tests llm-agents/grpo/test_grpo.py
```

Restore the Galaxy table (2,616,449 rows) and make it available to both agents:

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

## RL experiments

Train each policy for **204,800 interactions per seed** (seeds 0–4). PPO + WADE fits feedback before training and refreshes it at step 102,400. Each round collects 500 trajectory pairs across the five seeds. Evaluation uses 20 sessions per seed and 20 decisions per session.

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

## LLM experiments

Install `python -m pip install -e '.[llm]'` and download the pinned [Qwen3.5-9B base model](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a). The training launchers use Ascend, CANN and `torch_npu`; mount the base model at `/model` and the restored Galaxy directory at `/galaxy`.

For GRPO + LoRA + WADE, use `llm-agents/supervision/` to prepare initial feedback, then `llm-agents/grpo/phase-one/` for groups 1–16. Collect and label midpoint pairs, then use `llm-agents/grpo/phase-two/launch.sh fit` and `train` on the staged server. Training uses rank-4 LoRA and 32 groups of four 20-decision trajectories (2,560 decisions). Final evaluation uses 50 matched sessions (`llm-agents/evaluation/final50/`).

Comparisons include frozen Qwen3.5 (0.8B, 4B and 9B), Gemma 3 4B IT, DeepAnalyze-8B and Qwen3.5-9B trained with execution feedback. Reward ablations compare fixed WADE feedback with curiosity and ATENA-style rewards.

## Data and weights

- `weights/`: the RL archive contains one PPO + WADE policy checkpoint (`policy.pth`) for each training seed (0 to 4). To evaluate a seed, load its checkpoint into the PPO policy. The LLM archive contains the final LoRA adapter from GRPO + LoRA + WADE training. Load it on top of the Qwen3.5-9B base model linked above; the base weights are not included.
- `rl-agents/main-method-expert-trajectories/` and `llm-agents/main-method-expert-trajectories/`: initial and midpoint review inputs, without labels (500 RL pairs and 1,000 LLM pairs per round).
- `trajectory-data/`: insight recall and Galaxy distribution-shift results.
- `evaluation/galaxy_shift/`: we sampled 523,290 rows from the original Galaxy table, increasing the share of bright galaxies from about 50% to 75%. This subset tests how frozen agents perform when the brightness distribution changes. The directory includes the table, sampling script and sampling manifest.
- `evaluation/aewo-execution-ablation.zip`: compares the time to execute the same exploration trajectories using independent query execution, exact-result caching and AEWO. The archive includes the implementations, trajectories and runtimes for three runs at each concurrency level (4, 8 and 12).
