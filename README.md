# HDORL: Hierarchical Dual-Observation Reinforcement Learning

Implementation accompanying the MSc Interactive Intelligent Systems thesis
*Hierarchical Dual-Observation Reinforcement Learning for Zero-Shot
Generalisation in 2D Grid-Based Games* (Andrew Moran, 2026).

The repository contains the architecture code, training and evaluation
scripts, and analysis pipeline used for the two experimental phases
reported in the thesis: a GVGAI replication (Phase 1) and a MiniGrid
investigation including the subgoal-zeroed ablation and representational
analysis (Phase 2).

## Repository structure

```
code/
├── hdorl/
│   ├── envs/                       # Dual-observation + reward wrappers
│   │   ├── dual_obs_wrapper.py            # GVGAI tile-vector wrapper
│   │   ├── minigrid_dual_obs_wrapper.py   # MiniGrid one-hot wrapper
│   │   └── reward_wrappers.py             # DoorKey reward shaping
│   ├── models/
│   │   ├── feature_extractor.py           # Phase 1 (GVGAI) HDORL/DORL
│   │   └── minigrid_feature_extractor.py  # Phase 2 (MiniGrid) HDORL/DORL
│   └── utils/callbacks.py
├── scripts/
│   ├── train_gvgai.py              # Phase 1 training entry point
│   ├── train_minigrid.py           # Phase 2 training entry point
│   ├── phase1/                     # Phase 1 orchestration + evaluation
│   │   ├── run.py                  # Batch runner (3 games × 2 models × 5 seeds)
│   │   ├── evaluate.py             # Zero-shot generalisation eval
│   │   └── analyze_results.py      # Stats + plots
│   ├── phase2/                     # Phase 2 orchestration + ablations
│   │   ├── run.py                  # Batch runner (3 games × 2 models × 10 seeds)
│   │   ├── run_entropy_ablation.py        # Stage 2a
│   │   ├── run_deeper_network.py          # Stage 2b
│   │   ├── run_enhanced_reward.py         # Stage 2c (rewdoor + deep)
│   │   ├── eval_zero_subgoal.py           # C3 subgoal-zeroed ablation
│   │   ├── visualize_subgoals.py          # C4 PCA / t-SNE / k-means
│   │   ├── cluster_phase_composition.py   # C4 cluster ↔ phase analysis
│   │   └── evaluate.py
│   ├── analyze_all_stats.py        # Cross-phase aggregate stats
│   ├── extract_tb_curves.py        # TensorBoard → CSV
│   ├── generate_results_figures.py # Thesis figures (Chapter 4)
│   └── visualize.py                # Gameplay GIF/MP4 recorder (GVGAI)
├── configs/default.yaml            # Hyperparameters
├── experiments/analysis/           # Aggregated JSON/MD used by figure scripts
├── requirements.txt
├── LICENSE
└── README.md
```

Trained model checkpoints, TensorBoard logs, and rendered visualisations
are excluded from the repository (≈24 GB). The aggregated JSON files in
`experiments/analysis/` are kept because the figure-generation scripts
read from them.

## Setup

Phase 1 (GVGAI) and Phase 2 (MiniGrid) share an environment.

```bash
git clone <this-repo-url> hdorl
cd hdorl

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Phase 1 also requires Java (for the GVGAI Java engine) and a separate
install of `GVGAI_GYM`:

```bash
# Arch:    sudo pacman -S jdk-openjdk
# Debian:  sudo apt install default-jdk
git clone https://github.com/rubenrtorrado/GVGAI_GYM.git
pip install -e ./GVGAI_GYM
```

Phase 2 needs no external dependencies beyond `requirements.txt`
(MiniGrid is pure-Python via Gymnasium).

A CUDA-capable GPU is recommended for training but not required for
evaluation or for reproducing the analysis from saved checkpoints.

## Reproducing the experiments

### Phase 1 — GVGAI (3 games × 2 models × 5 seeds = 30 runs)

```bash
python scripts/phase1/run.py            # Sequential, resumable
python scripts/phase1/run.py --status   # Progress overview
python scripts/phase1/run.py --dry-run  # Preview commands
```

Single-run example:

```bash
python scripts/train_gvgai.py --game aliens --model hdorl --seed 42 \
    --timesteps 1000000 --exp-name aliens_hdorl_s42
```

Generalisation evaluation on held-out levels:

```bash
python scripts/phase1/evaluate.py
python scripts/phase1/analyze_results.py
```

### Phase 2 — MiniGrid (3 games × 2 models × 10 seeds = 60 runs)

```bash
python scripts/phase2/run.py                 # Sequential
python scripts/phase2/run.py --parallel      # Run 3 games concurrently
python scripts/phase2/run.py --dry-run       # Preview runs
```

Single-run example:

```bash
python scripts/train_minigrid.py --game doorkey --model hdorl --seed 42 \
    --timesteps 10000000 --exp-name doorkey_hdorl_s42
```

#### Stage-2 reward / capacity ablations on DoorKey

```bash
python scripts/phase2/run_entropy_ablation.py    # Stage 2a (entropy)
python scripts/phase2/run_deeper_network.py      # Stage 2b (deeper Worker)
python scripts/phase2/run_enhanced_reward.py     # Stage 2c (rewdoor + deep)
```

#### C3 — Subgoal-zeroed ablation

The within-subject DoorKey ablation that produces the sign-reversing
asymmetry reported in the thesis (`d_z = +2.62` at 16×16,
`d_z = -1.05` at 32×32):

```bash
python scripts/phase2/eval_zero_subgoal.py
```

This loads each of the 10 trained `rewdoor+deep` HDORL agents and
evaluates them twice: with the Manager's subgoal in place, and with it
replaced by a zero vector at the concatenation point.

#### C4 — Representational analysis of the Manager's subgoals

```bash
python scripts/phase2/visualize_subgoals.py        # PCA, t-SNE, k-means
python scripts/phase2/cluster_phase_composition.py # Cluster ↔ phase
```

### Aggregated statistics and figures

```bash
python scripts/analyze_all_stats.py
python scripts/generate_results_figures.py
```

## Architectures

Both architectures share matched CNN backbones and total parameter counts
within ≈1 % (Chapter 4, Table 4.1).

**DORL** (parallel concatenation, after Hu et al. 2023):

```
Global ─► Global CNN ─► AdaptivePool ─► Flatten ─┐
                                                  ├─► Concat ─► FC ─► Features
Local  ─► Local CNN  ─► Flatten ──────────────────┘
```

**HDORL** (hierarchical, this work):

```
Global ─► Manager CNN ─► AdaptivePool ─► FC ─► Subgoal (64-d)
                                                       │
Local  ─► Worker CNN  ─► Flatten ──────────────────────┴─► Concat ─► FC ─► Features
```

The architectural change is structural (information routing), not a
capacity change. See [hdorl/models/feature_extractor.py](hdorl/models/feature_extractor.py)
and [hdorl/models/minigrid_feature_extractor.py](hdorl/models/minigrid_feature_extractor.py).

## Hyperparameters

Defined in [configs/default.yaml](configs/default.yaml). Matches the
hyperparameter table in the thesis methodology chapter:

| Parameter        | Value     | Source        |
|------------------|-----------|---------------|
| Learning rate    | 3e-4      | DORL Table IV |
| Steps per update | 2048      | DORL Table IV |
| Batch size       | 64        | SB3 default   |
| PPO epochs       | 10        | SB3 default   |
| Gamma            | 0.99      | DORL Table IV |
| GAE lambda       | 0.95      | SB3 default   |
| Clip range       | 0.2       | SB3 default   |
| Entropy coef     | 0.0       | SB3 default   |
| Subgoal dim      | 64        | This work     |
| Features dim     | 64        | DORL Table IV |
| N envs           | 8         | DORL Table IV |

## License

MIT — see [LICENSE](LICENSE).

## References

- **DORL** — Hu, Liu, Pei, Cai, Yan, He (2023). *Reinforcement Learning
  with Dual-Observation for General Video Game Playing.*
- **GVGAI** — Perez-Liebana et al. (2019). *General Video Game AI: A
  Multitrack Framework.*
- **MiniGrid** — Chevalier-Boisvert et al. (2023). *MiniGrid &
  Miniworld.*
- **Stable-Baselines3** — Raffin et al. (2021).
- **FuN** — Vezhnevets et al. (2017). *FeUdal Networks for Hierarchical
  Reinforcement Learning.*
- **HIRO** — Nachum et al. (2018). *Data-Efficient Hierarchical
  Reinforcement Learning.*
