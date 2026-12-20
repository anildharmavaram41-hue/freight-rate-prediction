# Freight Rate Prediction

A regression model for estimating freight prices using shipment
characteristics, route history, geography and market conditions.

The development dataset contains 48,000 shipments from January through
October 2025. The prediction period covers 12,000 shipments in November
and December 2025.

## Data exploration

Several observations influenced the modelling approach.

- Median revenue per mile decreased from $2.95 for shipments of
  100 miles or less to $1.87 for shipments exceeding 3,000 miles.
- Refrigerated shipments had a higher median rate per mile than
  dry van and flatbed shipments.
- The correlation between quote_signal and posted_rate repeatedly
  changed direction across months. The feature was excluded.
- Eight cities appeared exclusively in the prediction dataset,
  affecting 1,447 shipments.
- The training data contained 300 missing weights, 292 negative
  weights and 374 missing market indices.

## Modelling approach

The model estimates dollars per mile and converts the estimate
back to the total shipment price.

Cubic splines capture nonlinear relationships between pricing,
distance and shipment weight. Equipment-specific interactions
allow these relationships to vary across trailer types.

The remaining features include:

- Pickup and delivery coordinates
- Shared city effects
- Directional route effects
- Day of the week and time trend
- Quarter-end proximity
- Market index and deviation from the daily market average

Ridge regression controls the influence of individual coefficients.
Directional route indicators receive stronger regularization to
reduce sensitivity to infrequently observed routes.

Six iteratively reweighted fits reduce the influence of extreme
residuals using a threshold of $0.07 per mile.

## Data preparation

Negative weights are treated as sign errors. Missing weights are
replaced with equipment-specific medians learned from the training
portion of each split.

Missing market indices are filled using available observations
from the same date, with the training median as a fallback.

Unknown cities and routes receive zero categorical contributions.
Geographical coordinates and shipment characteristics remain
available for prediction.

## Validation

Each experiment trains on historical observations and evaluates
the following two months.

| Training period | Evaluation period | Training rows | Evaluation rows |
|---|---|---:|---:|
| Jan-Apr | May-Jun | 19,110 | 9,696 |
| Jan-Jun | Jul-Aug | 28,806 | 9,671 |
| Jan-Aug | Sep-Oct | 38,477 | 9,523 |

Preprocessing parameters are fitted separately within each
training window.

### Model comparison

| Model | Pooled MAE |
|---|---:|
| Equipment-level median rate | $219.28 |
| Robust regression with spline features | $134.85 |
| Geographic, calendar and market features | $94.39 |
| Directional routes and market deviations | $90.74 |

Intermediate model implementations are available in the Git history.

### Final model performance

| Period | MAE | RMSE | Median AE | WAPE |
|---|---:|---:|---:|---:|
| May-Jun | $91.61 | $628.65 | $25.12 | 3.73% |
| Jul-Aug | $88.52 | $618.68 | $24.03 | 3.72% |
| Sep-Oct | $92.12 | $629.14 | $24.90 | 3.85% |

The final model reduced pooled mean absolute error by approximately
58.6% relative to the equipment-level baseline.

The difference between median absolute error and RMSE reflects
the influence of unusually large pricing errors.

### Geographical stress test

Eight cities were excluded from the January-August training data.
Evaluation was restricted to September-October shipments involving
at least one excluded city.

| Metric | Result |
|---|---:|
| Training shipments | 29,402 |
| Evaluation shipments | 2,288 |
| MAE | $92.16 |
| RMSE | $540.27 |
| Median absolute error | $28.70 |
| WAPE | 4.16% |

The experiment provides a separate estimate of performance on
unfamiliar geographical locations.

## Project structure

```text
freight-rate-prediction/
├── explore.py
├── baseline.py
├── model.py
├── evaluate.py
├── stress_test.py
├── predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproduction

Tested with Python 3.12.10.

Create and activate a virtual environment.

```bash
python -m venv .venv
```

Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies.

```bash
python -m pip install -r requirements.txt
```

Place the original assessment datasets in the following directory.

```text
inputs/
├── train_test.csv
├── validation.csv
├── validation_predictions_template.csv
└── december_chart_inputs.csv
```

Run the exploration and evaluation scripts.

```bash
python explore.py
python baseline.py
python evaluate.py
python stress_test.py
```

Train on the complete development dataset and generate predictions.

```bash
python predict.py
```

The prediction script creates:

```text
validation_predictions.csv
data/december_chart_inputs.csv
```

Place the supplied score.py in the project root and run:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates both prediction files and generates:

```text
scorer_results/candidate_december.png
```

The original datasets and assessment scoring utility are excluded
from version control.

## December route

The December exercise holds the shipment characteristics constant.

| Attribute | Value |
|---|---|
| Pickup | Lexington |
| Delivery | Fort Wayne |
| Distance | 360 miles |
| Equipment | Dry Van |
| Weight | 32,000 lb |
| Prediction period | December 1-31, 2025 |

City coordinates are recovered from historical shipment records.
The daily market index is estimated from the available unlabeled
shipment features for each date.

Predicted rates range from $829.74 to $882.14, with an average
of $856.22.

## Limitations

Daily market aggregation assumes observations for the corresponding
date are available at prediction time. A real-time pricing system
would require an evaluation using information available at the
moment of quotation.

The development period covers ten months, limiting the ability
to estimate annual seasonality and December-specific holiday effects.

All reported accuracy metrics come from historical development
experiments. Final prediction accuracy requires the withheld labels.