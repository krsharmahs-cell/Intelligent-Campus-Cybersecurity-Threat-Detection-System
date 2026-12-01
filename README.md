# Machine-Learning-Based Network Intrusion Detection with Explainable Alerts

A supervised machine-learning system that reads statistics about network flows and decides whether each flow is normal or one of 14 attack types. Built on the public **CIC-IDS2017** dataset, it studies class imbalance, feature selection, robustness and explainability, and ships with a **Streamlit dashboard** that ranks alerts by threat score and explains each one.

## Highlights

- **Final model:** Random Forest (100 trees) on 37 correlation-filtered features, compared against a Logistic Regression baseline.
- **Stable performance:** macro-F1 of **0.891 ± 0.006** over five random splits, with 0.15% of benign flows flagged and 99.95% of attack flows detected.
- **Imbalance:** about 190,000 : 1 between the largest and smallest class. Class weights, undersampling, SMOTE and a hybrid were tested, and none beat the plain forest.
- **Redundancy:** 32 of 69 features were near-copies; the remaining 37 performed as well as all 69.
- **Explainability:** SHAP agrees with the forest's own importance (Spearman 0.96). Brute Force, XSS and SQL Injection are nearly indistinguishable in flow statistics, but are detected together as one family with F1 0.984.
- **Honest limits:** attack types never seen in training are mostly missed, and feature noise makes the model miss attacks quietly rather than raise false alarms.

## Results at a glance

| Model | Macro-F1 | Macro PR-AUC |
|---|---|---|
| Logistic Regression | 0.598 | 0.614 |
| Random Forest (all 69 features) | 0.864 | 0.880 |
| **Random Forest (37 features, 5-split mean)** | **0.891 ± 0.006** | n/a |

| Imbalance strategy (Random Forest) | Macro-F1 |
|---|---|
| None (capped training set) | 0.864 |
| Class weights | 0.808 |
| Undersampling | 0.754 |
| SMOTE | 0.832 |
| Hybrid | 0.695 |

| Feature noise | Macro-F1 | Attack detection | False alarms |
|---|---|---|---|
| 0% | 0.886 | 99.96% | 0.14% |
| 10% | 0.791 | 95.8% | 0.14% |
| 50% | 0.378 | 49.8% | 0.12% |

![Class distribution](outputs/class_distribution.png)
![Confusion matrix](outputs/confusion_matrix_multiclass.png)
![Feature selection curve](outputs/feature_selection_curve.png)
![Noise robustness](outputs/robustness_noise.png)
![SHAP global importance](outputs/shap_global_importance.png)

## Dataset

[CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) was created by the Canadian Institute for Cybersecurity (University of New Brunswick): five days of lab traffic with real attacks launched at known times. Each row is one network flow described by about 78 statistics (duration, packet counts and sizes, timing gaps, TCP flags). Packet contents are not stored.

After cleaning there are 2,520,798 flows and 69 features, 83.1% of them benign. The dataset is **not included** in this repository. Download `MachineLearningCSV.zip` from the link above and extract the eight CSV files into `data/MachineLearningCVE/`.

## Repository structure

```
.
├── data/                      raw CSV files (not committed)
├── scripts/
│   ├── 01_load_clean_eda.py       load, clean, plot class distribution, save parquet
│   ├── 02_baseline_models.py      Logistic Regression and Random Forest baselines
│   ├── 03_imbalance_strategies.py class weights, undersampling, SMOTE, hybrid
│   ├── 04_feature_selection.py    correlation filter, mutual information, RF importance
│   ├── 05_robustness.py           seed stability, feature noise, leave-one-day-out
│   ├── 06_explainability.py       SHAP, XSS vs Brute Force analysis, alert cards
│   └── 07_train_final_model.py    train and save the final model and a demo file
├── outputs/                   tables and figures produced by the scripts
├── dashboard/
│   ├── app.py                     Streamlit triage dashboard
│   ├── requirements.txt
│   ├── final_model.joblib         saved final model
│   └── demo_flows.csv             5,120 held-out flows for the demo
└── README.md
```

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install pandas numpy scipy matplotlib scikit-learn imbalanced-learn shap streamlit joblib pyarrow
```

## Running the pipeline

Run each script from the project root, in order:

```bash
python scripts/01_load_clean_eda.py
python scripts/02_baseline_models.py
python scripts/03_imbalance_strategies.py
python scripts/04_feature_selection.py
python scripts/05_robustness.py
python scripts/06_explainability.py
python scripts/07_train_final_model.py
```

Scripts 02 to 07 read `outputs/cicids2017_clean.parquet`, which script 01 creates. Total runtime is roughly 10 to 15 minutes on a laptop.

## Dashboard

After script 07, copy `outputs/final_model.joblib` and `outputs/demo_flows.csv` into `dashboard/`, then run:

```bash
streamlit run dashboard/app.py
```

The dashboard shows a ranked queue of flows above an adjustable threat-score threshold, explains any selected alert with SHAP, can group the three web attacks into one family, and accepts your own CSV with the CIC-IDS2017 flow columns. The threat score is one minus the model's probability that a flow is benign.

<!-- Add a screenshot of the dashboard at docs/dashboard.png and reference it here. -->

## Method summary

- **Cleaning:** strip column names, repair label characters, remove infinite/missing values, exact duplicates and constant columns.
- **Split:** 70/30 stratified with a fixed seed. Scaling, feature ranking and resampling are fitted on training data only, and the test set is never resampled.
- **Metrics:** macro-F1 (every class counts equally), weighted-F1, macro PR-AUC, false-alarm rate and attack detection rate. Accuracy is not used as a headline metric because 83% of flows are benign.
- **Robustness tests:** five random splits, multiplicative feature noise (5% to 50%), and leave-one-day-out, which removes an attack type from training to test unseen attacks.

## Limitations

- The data comes from a simulated lab network, and no second dataset was tested.
- Random splits put flows from the same attack session on both sides, so performance on genuinely new sessions is probably lower.
- Heartbleed, Infiltration and SQL Injection have 3, 11 and 6 test flows, so their scores are unreliable.
- Destination port and TCP window-size features rank highly and may reflect how the lab attacks were run. This is untested.
- The model uses flow statistics only. It cannot read request content, so attacks that differ only in content (XSS versus SQL Injection) cannot be told apart.

## Future work

Retrain without port and window-size features, test on CIC-UNSW-NB15, use time-ordered splits within each attack, add anomaly detection for unseen attacks, calibrate thresholds to realistic traffic volumes, and add request-content features for web attacks.

## References

1. I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward generating a new intrusion detection dataset and intrusion traffic characterization," in *Proc. ICISSP*, 2018, pp. 108-116.
2. L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5-32, 2001.
3. N. V. Chawla et al., "SMOTE: Synthetic minority over-sampling technique," *J. Artif. Intell. Res.*, vol. 16, pp. 321-357, 2002.
4. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems 30*, 2017.

## Author

 Name  : Keshav Sharma

## License

Add a license of your choice (for example MIT) or remove this section. The CIC-IDS2017 dataset belongs to the Canadian Institute for Cybersecurity and is not redistributed here; follow its terms of use.
