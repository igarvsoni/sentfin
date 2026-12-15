# SEntFiN: Entity-Aware Financial News Sentiment

This notebook fine-tunes FinBERT to classify sentiment toward a specific entity in a financial news headline. The input pairs the headline with the target entity, so the same headline can receive different labels for different entities.

## Dataset and model

- **Dataset:** [SEntFiN 1.0](https://github.com/pyRis/SEntFiN). The saved run expanded the source data into 14,405 labeled headline–entity pairs.
- **Labels:** Negative, neutral, and positive.
- **Model:** `ProsusAI/finbert`, fine-tuned in PyTorch with a class-weighted loss. The checkpoint is selected using validation macro F1.

## Evaluation

The [notebook](sentfin_classifier.ipynb) reports 90.22% accuracy and 0.9026 macro F1 on 1,441 test pairs. It includes per-class precision, recall, F1, and a confusion matrix.

The recorded run uses an 80/10/10 split stratified by label at the pair level. Pairs from the same headline can appear in different splits, so these figures describe that experiment. A headline-grouped split is needed to measure generalization to entirely unseen headlines.

## Reproduce the notebook

1. Install Jupyter and the notebook dependencies: `python -m pip install jupyter numpy pandas torch transformers scikit-learn matplotlib seaborn`.
2. Open [`sentfin_classifier.ipynb`](sentfin_classifier.ipynb) from the repository root and run the cells in order. The notebook uses a local `SEntFiN.csv` when present and otherwise downloads it from the upstream repository.
3. Review the classification report and confusion matrix in the test evaluation section.
