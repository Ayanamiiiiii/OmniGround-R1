# OmniGround-R1

**Grounded Visual Reasoning & Anti-Hallucination Post-Training for Multimodal LLMs**

OmniGround-R1 is an end-to-end multimodal post-training project designed to solve **unfaithful visual reasoning (hallucination & untraceable evidence)** in dense real-world image-text scenarios (documents, charts, product pages, tables, and real-world OCR scenes).

## Key Highlights
- **Provenance-Tracked Multimodal Data Flywheel**: 4-stage automated curation (`hygiene & dedup` -> `vLLM Pass@8 difficulty mining` -> `evidence-grounded CoT & adversarial negative synthesis` -> `programmatic verification & replay mixing`).
- **Transparent Cold-Start SFT**: Custom DeepSpeed ZeRO-2 multimodal trainer with response-only loss masking, dynamic resolution control, and ViT layer-wise learning rate decay.
- **Perception-Aware & Multi-Reward Online RL**: Built on `EasyR1` / `verl` (FSDP + vLLM HybridEngine), integrating:
  - **GDPO** ([arXiv:2601.05242](https://arxiv.org/abs/2601.05242)): Group reward-decoupled normalization across Accuracy, Visual Evidence Faithfulness (BBox GIoU + OCR ANLS), and Format rewards.
  - **PAPO** ([arXiv:2507.06448](https://arxiv.org/abs/2507.06448)): Implicit visual perception KL regularization under image perturbation + Double Entropy regularization to suppress visual forgetting.
  - **DAPO** ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) & **GSPO** ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)): Dynamic sampling, Clip-Higher, and sequence-level importance ratio ablations.

## Architecture
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete system architecture, unified data schema, mathematical reward/loss formulations, and stage acceptance gates.

## Quickstart

```bash
# 1. Environment check (works on local CPU or cloud A100 80GB)
python scripts/check_env.py

# 2. Run local CPU unit tests
pytest tests/ -v
```

## Ablation Results (In Progress)

| Experiment | Method | HallusionBench | OCRBench | MME-RealWorld-CN | ChartQA | MMStar | NRFR (↓) | Evidence IoU@0.5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 0 | `Qwen3-VL-4B` Zero-Shot | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Exp 1a | Raw-Data SFT (15k) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Exp 1b | Curated Cold-Start SFT (3k + Replay) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Exp 2 | SFT + Vanilla GRPO | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Exp 3 | SFT + DAPO / GSPO | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Exp 4 | SFT + DAPO + GDPO ($R_{\text{evid}}$) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **Exp 5** | **OmniGround-R1 (+ PAPO)** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |
