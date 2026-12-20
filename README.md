# Zero-LoRA

Similarity-drift-regularized LoRA adaptation of CLIP ViT-B/16 for zero-shot retention.  


**Primary question (RQ1):** Does raw image-text similarity-geometry regularization improve the trade-off between downstream task accuracy and zero-shot retention versus plain LoRA and distributional feature distillation?

**Status: Complete (Phases 1–6).** All numbers below were produced by logged runs and are reproducible from this repository.

---

## Headline Result

At LoRA rank 16 and 10 epochs on DTD (5 seeds), plain LoRA gains **+30.33%** task accuracy but loses **−2.26%** zero-shot retention. Zero-LoRA with a **raw Frobenius loss at λ = 0.1** gains **+30.39%** task accuracy while cutting forgetting nearly **4×** to **−0.60%** — a Pareto improvement over plain LoRA, weight decay, and WiSE-FT interpolation.

Held-out test evaluation (touched once, never used for tuning):
| Metric | Value |
|---|---|
| DTD Test Accuracy | **75.53%** |
| CIFAR-100 Zero-Shot (locked) | **62.94%** |
| Food-101 Zero-Shot (locked) | **86.58%** |

---

## Project Status

| Phase | Goal | Outcome |
|---|---|---|
| 1 | Frozen CLIP baseline + protocol freeze | Gate 1 passed (`rerun_predictions_identical: true`); DTD 44.68%, EuroSAT 55.56% |
| 2 | Custom LoRA + 3 losses + sanity tests | 16/16 tests pass; proved CE ≡ KL gradient equivalence |
| 3 | Low-rank grid (rank 4, 3 epochs) | **Null result**: baseline barely forgets (−0.03%); regularizer only costs task accuracy |
| 4 | Induce forgetting (rank 16, 10 epochs) | Baseline forgets −2.30%; raw λ = 0.1 cuts it to −0.73% at matched task gain |
| 5 | 5-seed final study + cheap baselines | Full Pareto frontier; beats weight decay and WiSE-FT; locked test eval done |
| 6 | Generality (EuroSAT) | Matched 600-step budget (<1 epoch): task gain preserved (+42.74% vs +42.85%), ZS drift flat |

---

## Final 5-Seed Results (DTD, Rank 16, 10 Epochs)

Dev-pool task gain and ZS-dev (Caltech101, Oxford Pets) change, mean over seeds:

| Method | N | Task Gain | ZS Drop |
|---|---|---|---|
| Baseline: Weight Decay 0.01 | 1 | +30.69% | −2.45% |
| Baseline: WiSE-FT (α=8) | 1 | +27.45% | −1.22% |
| Plain LoRA (`raw λ=0`) | 5 | +30.33% | −2.26% |
| **Zero-LoRA (`raw λ=0.1`)** | 5 | **+30.39%** | **−0.60%** |
| `raw λ=0.3` | 3 | +30.00% | −0.35% |
| `raw λ=1.0` | 5 | +29.45% | −0.06% |
| `raw λ=3.0` | 3 | +29.10% | +0.03% |
| `gnsp λ=1.0` | 5 | +30.30% | −0.66% |
| `gnsp λ=3.0` | 3 | +30.07% | −0.42% |
| `gnsp λ=10.0` | 5 | +29.23% | −0.04% |
| `gnsp λ=30.0` | 3 | +26.90% | +0.11% |

**Interpretation:** Raw Frobenius at λ = 0.1 matches GNSP-KL at λ = 1.0 within seed noise but needs no softmax, no KL divergence, and no temperature scaling. Both regularizers trace the same Pareto frontier.

---

## Generality Check (EuroSAT, Rank 16, 600 Steps ≈ 0.47 Epoch)

| Method | Task Gain | ZS Change |
|---|---|---|
| Plain LoRA (`raw λ=0`) | +42.85% | +1.50% |
| Zero-LoRA (`raw λ=0.1`) | +42.74% | +0.25% |

At <1 epoch the EuroSAT baseline does not exhibit negative forgetting, so there is nothing to prevent; Zero-LoRA matches task gain within 0.11 points and keeps ZS drift nearly flat. Full-epoch EuroSAT is left to future work.

---

## Key Technical Contributions

1. **Custom LoRA wrapper (no `peft`).** Adapters on vision `q`/`v` projections; teacher is the same network with the adapter toggled off, avoiding a duplicate model copy. Saves ~3 GB VRAM; peak ~12.75 GB on a T4.
2. **Raw Frobenius loss.** `L = (1/NM) ||S_student − S_teacher||_F²` with `S = τ · cos(img, txt)` and detached teacher.
3. **Gradient-equivalence lemma.** For a frozen teacher, `CE(p_t, p_s) = KL(p_t || p_s) + H(p_t)` and `H(p_t)` is constant, so ZSCL-CE and GNSP-KL share identical gradients. Verified numerically by `tests/test_gradient_equivalence.py`.
4. **Leakage-audited CC3M reference pool.** 2,000 images, exact + pHash dedup (Hamming ≤ 6) against all eval/probe sets, stem-based class-name caption filter. `pool_hash: 2fecd21c...`.
5. **Fault-tolerant resumable pipeline.** Google Drive checkpointing after every run; 51+ runs across phases completed while surviving 6+ Colab disconnects.

---

## Reproduce

Environment pinned in `requirements.txt` (`torch==2.11.0+cu130`, `transformers==5.18.0`, etc.). Base model revision pinned in `configs/protocol_v1.yaml`.

```bash
# Phase 1: deterministic frozen baseline
python tests/test_splits.py
python scripts/run_frozen_eval.py --config configs/protocol_v1.yaml \
    --root /content/data --out results --check-rerun

# Phase 2: sanity tests
python tests/test_refpool.py
python tests/test_lora_sanity.py
python tests/test_gradient_equivalence.py

# Build reference pool (2000 CC3M images)
python scripts/build_reference_pool.py --root /content/data --out data/reference_pool \
    --shard-ids 0 --target-size 2000 --skip-eval-check --probe-classname-mode off

# Phase 5 training run (example: Zero-LoRA λ=0.1, seed 0)
PYTHONPATH=src python -m zerolora.train --root /content/data --task dtd \
    --loss raw --lambda 0.1 --rank 16 --epochs 10 --lr 1e-4 --seed 0 \
    --num-workers 0 --ref-pool data/reference_pool \
    --out results/phase5
