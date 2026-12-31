# Eido for Mac

A native Mac version of the Streamlit and PyCaret app in this repository. The machine learning engine is written in Swift, so it needs no Python and no server. Your data stays on your Mac. Only the examples (File > Examples) use the internet: they come from the UCI Machine Learning Repository when you open them.

## Run it

You need macOS 14.4 or later, and Xcode or its command-line tools.

```shell
cd EidoMac
./make-app.sh     # builds Eido.app
open Eido.app
```

To work on it in Xcode, open `Package.swift`. To run the tests:

```shell
swift test -c release -Xswiftc -enable-testing
```

`StressTests` runs every method on real files. It is skipped unless `EIDO_STRESS` names a folder with the files and a `datasets.json` that describes them.

## From a file to predictions

1. **Data**: open a file, choose the column to predict and read the warnings.
2. **Explore** and **Prepare** are optional. The recommended settings suit most files.
3. **Train Models** prepares the data, compares every model on the same folds and trains the best one. Tune it, or build a blend, if you want more.
4. **Analyze** shows whether you can trust it and what it relies on.
5. **Predict** new rows, then keep the model as a file.

The column to predict (◎) and a model's predictions (✦) are purple on every screen and come first in the tables. Exported files keep the column order of your file.

Changing a setting in Prepare keeps the models you trained, marked with a clock. Choosing another file, target or task clears them, and Eido asks first.

## Where the original features went

| Original page | Here | Added |
|---|---|---|
| Home, DataInfo | Data, Explore | Five correlation methods, warnings about columns that leak the answer, drag and drop, CSV delimiter and encoding detection |
| Preprocessing | Prepare | Preparation is refitted inside every fold, so validation scores are not inflated |
| Training | Train | Best-blend search that includes tuned models, Bayesian (TPE) tuning, early stopping of weak trials, a guess as the yardstick, and a mark on models too close to the best to call |
| Model Analysis | Analyze | A trust summary, SHAP for every model including ensembles, calibration chart, table view of every chart |
| Prediction and Save | Predict | Approximate prediction ranges, possible classes at a chosen confidence, reopening saved models |
| Backward Analysis | Inverse Design | Direct search for inputs with limits and fixed values |

## How scores are measured

- The number of folds is chosen by the size of the file: 10, or 5 above 5,000 training rows and 3 above 100,000. You can set it yourself in Prepare, under Validation.
- Files with at most 500 training rows are scored with 5 folds repeated 5 times, unless you turn it off in Prepare or use group folds. One round of folds is too noisy to rank models on so few rows.
- Every leaderboard includes a guess: the average, or how common each class is.
- "Tied" means that the difference to the best model could be chance, by the corrected resampled t-test of Nadeau and Bengio at 5%. It does not prove that the models are equally good.
- Tuned models and best blends are scored again on new folds, because the best of many tries is partly the luckiest.
- The data checks look at each column alone. They are warnings to look into, not proof of a problem.

## Differences from PyCaret

- With group folds, the group column is not used as an input, and stacking keeps groups whole as well.
- Prediction ranges come from out-of-fold errors. They usually cover close to the chosen share of rows, but this is not guaranteed.
- The boosting models follow the methods of XGBoost, LightGBM and CatBoost but are not those libraries. Scores will be close, not identical.
- The Conditional GAN and Copula GAN use a Wasserstein critic with weight clipping. They are simpler than the SDV versions.
- "Incremental" PCA gives the same result as linear PCA, so the app offers only linear and kernel.
- With more than 40,000 training rows in a fold, tuning trials use a random 40,000 of them. The best settings and the default are then scored on all rows. The learning, validation and feature elimination charts use at most 40,000 rows.
- Explanations cover up to 200 rows, and as few as 40 for very large forests.
- When one class holds 75% of the rows or more, models are ranked by AUC unless you choose another metric.
- Some methods train on a random sample when the file is large: Gaussian process 1,000 rows, kernel ridge 3,000, radial and regression SVM 5,000, and clustering methods that need all pairwise distances 3,000.
- Scatter charts draw at most 3,000 random rows of each kind, and the Cook's distance chart always includes the most influential rows. ROC and precision-recall lines leave out points that would not visibly move the line. Silhouette scores use 2,000 random rows.
- Date columns become year, month, day, weekday and hour. A running count of days is left out, because it would let models look up neighboring rows. Time zones are read but not used.
- Models are saved as `.eidomodel` files. Pickle files from the original app cannot be opened.
- Old `.xls` files need to be saved as `.xlsx` first.

## Accuracy check

On identical splits of the Elongation sample, linear regression, ridge and Bayesian ridge give the same average R² as scikit-learn to three decimals. `testAccuracyMatchesReference` compares twelve models with scikit-learn averages measured on other random splits.

The `PB` column in that sample is the row number divided by 1000. Without it, the models score about zero, so do not read the sample's scores as real predictive skill.

## Explore

| View | What it shows | Based on |
| --- | --- | --- |
| Related to the target | Every column against the one to predict: correlation, rank correlation, mutual information, F or chi-squared test, the cross-validated score of a small tree on that column alone, and overlap with the other columns (VIF) | `f_regression`, `f_classif`, `mutual_info_*` |
| Compare With | Any two columns: scatter chart with average and straight line, boxes, or shares | |
| Correlation | Every pair of columns | |
| Data Map | Principal components with their weights, or t-SNE, colored by any column | `PCA`, `TSNE` |
| Unusual Rows | The 200 rows that differ most, with the column that stands out | `IsolationForest`, `LocalOutlierFactor` |

- Tests against scikit-learn 1.10 cover the scores of these views. For two text columns Eido uses the chi-squared test of independence, which differs from scikit-learn's `chi2`.
- Mutual information uses 4,000 random rows, the score alone 2,000, VIF 50,000, the component map 20,000, t-SNE 1,000, the isolation forest 200,000 and the local outlier factor 3,000. Data Map and Unusual Rows use number columns only.

## Correlation methods

| Method | What it finds | Rows used |
|---|---|---|
| Pearson | Straight-line relations | All |
| Spearman | Steady rises or falls, by rank | 100,000 random rows at most |
| Kendall | The same, more robust on small files (tau-b) | 10,000 random rows at most |
| Distance | Any relation, also curved, without a direction | 500 random rows at most |
| Mixed | Numbers and categories together: Pearson without its sign, correlation ratio and Cramér's V | All |

Each pair uses the rows where both values are known. The map shows at most 100 columns and always keeps the one to predict, and Mixed leaves out text columns with more than 50 different values.

## Code layout

- `Sources/EidoCore`: the engine, with no user interface code.
- `Sources/Eido`: the SwiftUI app.
- `Tests/EidoCoreTests`: engine tests, using the sample files in `../test`.
