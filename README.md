# Divar Price Predictor

Predicts the sale price (in toman) of Iranian real-estate ads collected from Divar.
This is the practical part of HW3 of the Machine Learning course at Sharif University of Technology (Fall 2026).
The metric is RMSLE (lower is better).

## The task

- **Training data:** public Divar real-estate ads, mostly from Apr–Dec 2024 (prices of 2024).
- **Test data:** 20,000 newly collected ads from Sep–Nov 2026, without prices (prices of 2026).
- **Goal:** predict `price_value` for every test ad.
- **Main difficulty:** the labels are noisy (placeholder prices, typos) and the test prices are much higher than the training prices because of inflation.
- **Rules:** the model must be a neural network or a decision tree that we train ourselves. Convolution, recurrent and attention layers, normalization layers, pre-trained models and tree ensembles (Random Forest, XGBoost, ...) are not allowed.

## Approach

### 1. Cleaning
- Keep only fixed-price ads (`price_mode == "مقطوع"`) with a price between 1e8 and 2e11 toman.
- Remove placeholder prices such as `1111111111` or `123456789...`.
- Drop sparse months (fewer than 25% of the biggest month).
- Remove extreme outliers: ads whose log price per m² is more than 2.2 away from the median of their city and property type (about 3.4% of the rows).

### 2. Target
Instead of the raw price, the model predicts the **log price per square meter**.
The monthly price trend is estimated from the data and removed, so every training ad is expressed at the level of the last two months.
At prediction time the log of the building size is added back.

### 3. Features
- Numeric: building and land size (log), rooms, building age, floor, total floors, floor ratio, latitude and longitude.
- Missing-value flags for the columns that have many missing values.
- One-hot encoding of property type, user type, deed type and balcony.
- **Hierarchical target encoding** of location, computed **out-of-fold** (to avoid leakage) with shrinkage toward the parent level:
  type → city → neighborhood → GPS grid (0.05°, 0.01°, 0.002°).

### 4. Model
A single scikit-learn `MLPRegressor`:

| Setting | Value |
|---|---|
| Hidden layers | 256 – 128 – 64 (ReLU) |
| Optimizer | Adam, learning rate 1e-3 (adaptive), L2 `alpha=1e-4` |
| Batch size | 1024 |
| Stopping | early stopping on 10% of the training data |
| Inputs / target | standardized (inputs clipped to ±6) |
| Seed | 42 |

Validation RMSE on a random 20% split (de-trended log price per m², 2024 data): **0.656**.
This number does not include inflation, so it is not the leaderboard score.

### 5. Inflation shift
Test prices are from 2026, so a constant `INFLATION_SHIFT = 0.90` is added to the predicted log price (a factor of about 2.5 on the price).
The value was chosen using the public leaderboard.
Final predictions are clipped to [1e8, 1e12] toman.

## How to run

1. Put `real_estate_ads.csv` and `test.csv` in a `data/` folder next to the notebook.
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Run `main.ipynb` from top to bottom.
4. The notebook writes `submission_final.csv` with the columns `id` and `price_value`.

Seeds are fixed, so running the notebook again gives (almost) the same file.

## Project structure

```
.
├── main.ipynb              # cleaning, features, model, submission
├── requirements.txt        # library versions
├── submission_final.csv    # predictions for the test set
└── data/                   # not included (put the two CSV files here)
```

## Notes

- The data is not included in this repository.
- The inflation shift is a single constant for all ads. In reality inflation is not the same for every city and property type, so this is the biggest source of error left.
- Only NumPy, pandas and scikit-learn are used.

## Course

This project was done for the Machine Learning course in the Computer Engineering Department of Sharif University of Technology.
