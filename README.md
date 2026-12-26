# Small and fine-tuned or large and prompted? Cross-domain aspect-based sentiment analysis

Project for the course Text Mining (732A81), Linköping University, autumn 2026.

The task is to extract every **(aspect term, sentiment)** pair from a review sentence, for example

> *"The sushi was fresh, but the service was slow."* → (sushi, POS), (service, NEG)

Four models are compared. Every model is trained, or given examples, from **restaurant reviews only**, and evaluated on restaurant, laptop, book and hotel reviews to measure robustness to domain shift.

| Model | Adaptation |
|---|---|
| Qwen2.5-1.5B-Instruct | 5-shot prompting |
| Qwen2.5-7B-Instruct | 5-shot prompting |
| BERT (bert-base-uncased) | fine-tuned token classifier (unified BIO tags) |
| Qwen2.5-1.5B-Instruct + LoRA | LoRA fine-tuning (r = 16, 1.2% of parameters trained) |

## Results

F1 (%) of exact (aspect, sentiment) pairs on the test sets. Only Restaurant is in-domain.

| Model | Restaurant | Laptop | Books | Hotel | Sentences/s |
|---|---|---|---|---|---|
| Qwen2.5-1.5B, 5-shot | 42.3 | 46.8 | 21.5 | 43.5 | 32 |
| Qwen2.5-7B, 5-shot (fp16) | 52.9 | 55.4 | 33.3 | 61.0 | 7 |
| BERT fine-tuned (mean of 3 seeds) | 68.0 | 59.2 | 28.6 | 67.5 | 1916 |
| **Qwen2.5-1.5B + LoRA (mean of 3 seeds)** | **71.3** | **67.2** | **43.7** | **71.9** | 44 |

Main findings:

- LoRA improves the 1.5B model by 20–29 F1 points and outperforms the 7B prompted model on every domain while running about six times faster.
- LoRA's improvement over each of the other three models is significant on every domain under a paired bootstrap (2,000 resamples, 95% intervals).
- Fine-tuned models lose more performance on unseen domains than prompted ones; the error analysis shows this comes mainly from missed aspects, not from wrong sentiment.

Full tables (per-class F1, seed variation, bootstrap intervals, error categories) are in [`results/`](results/). The 7B model was also run once with 4-bit NF4 quantisation; those results are in [`results/table_qwen7b_4bit.csv`](results/table_qwen7b_4bit.csv).

![F1 by domain (single runs, seed 42)](results/figure_f1_by_domain.png)

## Data

[MEMD-ABSA](https://github.com/NUSTM/MEMD-ABSA) (Cai et al., 2023). The notebook downloads it automatically. Implicit aspects (not written in the sentence) are excluded.

## How to run

Requirements: a CUDA GPU (about 20 GB of memory for the 7B model in fp16; it falls back to 4-bit on smaller GPUs) and Python 3.10+.

```bash
pip install -r requirements.txt
jupyter lab absa_experiments.ipynb
```

Run all cells. Predictions for each model are cached in `results/`, so completed models are skipped if the notebook is restarted. The final section builds all tables and the figure from the cached predictions.

## Repository structure

```
absa_experiments.ipynb   data loading, all four models, evaluation and analysis
results/                 result tables (CSV) and figure
requirements.txt         Python dependencies
```

## References

- Cai et al. 2023. *MEMD-ABSA: A Multi-Element Multi-Domain Dataset for Aspect-Based Sentiment Analysis.* arXiv:2306.16956
- Hu et al. 2022. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR
- Li et al. 2019. *Exploiting BERT for End-to-End Aspect-based Sentiment Analysis.* W-NUT
- Qwen Team. 2024. *Qwen2.5 Technical Report.* arXiv:2412.15115
