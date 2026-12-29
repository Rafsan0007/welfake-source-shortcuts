# welfake-source-shortcuts

Code and result tables for the paper *Near-Perfect Accuracy, Near-Chance Transfer: Evidence of Publisher Shortcuts When Benchmarking Recurrent and Transformer Fake News Detectors on WELFake* (Rafsan Mojib Rafi, Afsana Akter Tusa, Sadman Sadik Khan, Daffodil International University).

We train TF-IDF + logistic regression, LSTM, Bi-LSTM, mBERT, DistilBERT, BanglaBERT and RoBERTa on a fixed 14,000 / 2,000 / 4,000 split of WELFake, test them zero-shot on FakeNewsNet, LIAR and COVID-19 Constraint, and check how much of their accuracy comes from publisher artefacts such as Reuters datelines.

## Contents

```
notebooks/          Kaggle notebooks, in run order
src/artefacts.py    publisher-artefact patterns used for masking
src/plot_figures.py redraws the result figures from results/figdata
results/tables/     result tables (CSV)
results/figdata/    the numbers behind each figure
```

## Running

The notebooks were run on Kaggle (GPU T4 x2 for 01, 02, 05 and 06, CPU for the rest). Attach the inputs listed at the top of each notebook and run it with Save & Run All. Each notebook saves its outputs and skips steps that are already done, and later notebooks only read those saved outputs.

| Notebook | Produces |
|---|---|
| 01_train_neural_models | split indices, LSTM / Bi-LSTM / mBERT / DistilBERT / BanglaBERT, test predictions |
| 02_external_evaluation | balanced external test sets, zero-shot predictions, latency |
| 03_statistics_calibration | confidence intervals, McNemar and DeLong tests, ECE, temperature scaling |
| 04_tfidf_baseline | TF-IDF + LR baseline, top n-grams, Reuters masking |
| 05_lime | LIME examples and aggregated weights |
| 06_masking_roberta_controls | RoBERTa, retraining with all artefacts masked, full-data and empty-field controls, counterfactual probes, LIME on errors |
| 07_analysis_tables_figures | data audit, artefact prevalence, text statistics, ECE binning, paired tests, figures |
| 08_external_metrics | external accuracy, F1 and share predicted fake for the models from 06 |

To redraw the figures: `python src/plot_figures.py results/figdata results/figures`.

## Data

The datasets are not included. Download them from:

- WELFake: Kaggle `saurabhshahane/fake-news-classification` (label 1 = fake, 0 = real)
- FakeNewsNet: Kaggle `algord/fake-news`
- LIAR: Kaggle `doanquanvietnamca/liar-dataset`
- COVID-19 Constraint: `Constraint_Train/Val/Test.csv` from the shared task

Notebook 02 builds the balanced 5,000-item external sets with a fixed seed, so they can be regenerated exactly.

## Environment

The latest runs used Python 3.13, PyTorch 2.11 (CUDA 13.0), Transformers 5.20, scikit-learn 1.6 and LIME 0.2.0.1; each notebook prints the versions it ran with. See `requirements.txt`.

Fine-tuned weights are not stored here because of their size; they are available from the authors on request.

## License

MIT for the code. The datasets keep their own licences.
