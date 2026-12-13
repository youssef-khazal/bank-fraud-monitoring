# Data used in this repository, and its licence

The code of this repository is under the MIT licence (`LICENSE`). The results are computed from a dataset
released under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0** licence
(https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Source

- **Bank Account Fraud (BAF) dataset suite**: Sérgio Jesus, José Pombal, Duarte Alves, André Cruz, Pedro
  Saleiro, Rita P. Ribeiro, João Gama, Pedro Bizarro, "Turning the Tables: Biased, Imbalanced, Dynamic
  Tabular Datasets for ML Evaluation", NeurIPS 2022 Datasets and Benchmarks (arXiv 2211.13358). Feedzai,
  https://github.com/feedzai/bank-account-fraud; files `Base.csv` and `Variant I.csv` ... `Variant V.csv`
  from https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022. CC BY-NC-SA 4.0.

The dataset itself is not included: download it from Kaggle and run `scripts/prepare.py` (see README).

## Files of this repository derived from it

| Files | What they contain | Changes made |
|---|---|---|
| `results/validation.jsonl`, `results/test/*.json`, `results/test/blocks_*.csv`, `results/post_test.json`, `results/post_test/*.json` | Aggregate scores (rates, counts, drift indices) of the project's models on the dataset; no row of the data | Computed by this project's code |
| `docs/images/*.png`, `docs/*.md` | Figures and tables of these scores, and summary statistics of the data | Computed and drawn by this project |

These files are shared under **CC BY-NC-SA 4.0**, for non-commercial use, with credit to the authors above.
