# Household Energy Consumption Prediction Using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange.svg)](https://scikit-learn.org/)
[![Methodology](https://img.shields.io/badge/Methodology-CRISP--DM-green.svg)](#methodology--crisp-dm)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

This project develops a machine learning model to predict household electricity consumption one hour ahead using historical electricity usage data.

The project follows the **CRISP-DM methodology** and is organised across three notebooks covering:

- Data understanding and exploratory analysis
- Data preparation and feature engineering
- Model development and evaluation

The project demonstrates an end-to-end machine learning workflow applied to a real-world household energy forecasting problem.

The best-performing model, **Random Forest**, achieved:

- **MAE:** 0.1660 kW
- **RMSE:** 0.2465 kW
- **R²:** 0.8854

---

## Problem Statement

Accurate short-term electricity consumption forecasting can support better energy planning, demand management, and load forecasting.

This project addresses the following question:

> *Can historical household electricity consumption data be used to predict household electricity consumption one hour ahead?*

**Target Variable:** Global Active Power (kW)

**Prediction Horizon:** One hour ahead

**Problem Type:** Supervised Machine Learning — Regression

---

## Dataset

**Source:** [UCI Machine Learning Repository — Individual Household Electric Power Consumption](https://archive.ics.uci.edu/ml/datasets/Individual+household+electric+power+consumption)

| Property | Value |
|---|---|
| Observations | 2,075,259 minute-level records |
| Period | December 2006 — November 2010 |
| Original Features | 9 columns |
| Missing Values | Approximately 1.25% of numerical observations |
| Granularity | One-minute intervals |

### Key Variables

| Column | Description |
|---|---|
| `Global_active_power` | Total household active power — **target variable** |
| `Global_reactive_power` | Household reactive power consumption |
| `Voltage` | Average household voltage |
| `Global_intensity` | Average current intensity |
| `Sub_metering_1` | Kitchen energy consumption |
| `Sub_metering_2` | Laundry energy consumption |
| `Sub_metering_3` | Water heater and air-conditioning energy consumption |

---

## Project Structure

```text
household-energy-consumption-prediction/
│
├── data/
│   ├── raw/
│   │   └── household_power_consumption.txt
│   │
│   └── processed/
│       ├── hourly_household_power.csv
│       └── model_ready_data.csv
│
├── models/
│   └── random_forest_model.pkl
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_Data_Preparation_and_Feature_Engineering.ipynb
│   └── 03_Model_Development_and_Evaluation.ipynb
│
├── reports/
│   ├── figures/
│   └── model_results.csv
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Methodology — CRISP-DM

This project follows the **Cross-Industry Standard Process for Data Mining (CRISP-DM)** methodology to structure the machine learning workflow.

```text
Business Understanding
        ↓
Data Understanding
        ↓
Data Preparation
        ↓
Modeling
        ↓
Evaluation
        ↓
Future Deployment
```

The workflow was implemented across three notebooks.

---

## Notebook 01 — Data Understanding

The first notebook explores the raw dataset to understand its structure, quality, statistical characteristics, and electricity consumption patterns.

### Key Findings

- The dataset contains **2,075,259 observations** and **9 columns**.
- Data was recorded at one-minute intervals.
- Approximately **1.25% of numerical observations contained missing values**.
- The identical missing-value pattern across numerical variables suggests temporary measurement or recording interruptions.
- `Global_active_power` is positively skewed, with most observations occurring at lower consumption levels and occasional high-demand spikes.
- The mean household electricity consumption was approximately **1.092 kW**.
- `Global_intensity` showed a near-perfect correlation of approximately **0.999** with `Global_active_power`.

---

## Notebook 02 — Data Preparation & Feature Engineering

The second notebook prepares the raw data for machine learning.

### Data Preparation

The following steps were performed:

- Combined the `Date` and `Time` columns into a datetime index.
- Verified chronological ordering.
- Confirmed that there were no duplicate timestamps.
- Filled missing values using linear interpolation.
- Resampled the original minute-level data into hourly observations.
- Aggregated the dataset from **2,075,259 minute-level observations** to **34,589 hourly observations**.

### Feature Engineering

#### Temporal Features

- `Hour`
- `DayOfWeek`
- `Day`
- `Month`
- `Quarter`
- `Year`
- `Is_Weekend`

`Is_Weekend` was encoded as:

- `0` — Weekday
- `1` — Weekend

#### Lag Features

- `Lag_1` — Previous hour's consumption
- `Lag_24` — Same hour on the previous day
- `Lag_168` — Same hour during the previous week

#### Rolling Features

- `Rolling_Mean_24h`
- `Rolling_Std_24h`

A `.shift(1)` operation was applied before calculating rolling statistics to ensure that only historical information was used.

### Final Dataset

The final model-ready dataset contains:

**34,421 observations × 19 columns**

---

## Notebook 03 — Model Development & Evaluation

The third notebook trains, evaluates, compares, and interprets the forecasting models.

### Train-Test Split

Because this is a time-series problem, the data was split chronologically without random shuffling.

| Dataset | Samples |
|---|---:|
| Training Set | 27,536 |
| Testing Set | 6,885 |

**Training Period:** December 2006 — February 2010

**Testing Period:** February 2010 — November 2010

---

## Models

Three approaches were evaluated.

### 1. Naive Baseline

A persistence model was used as the baseline.

The model assumes that the next electricity consumption value will be similar to the most recent observed value.

### 2. Linear Regression

Linear Regression was used as a simple machine learning benchmark.

During initial modelling, `Global_intensity` produced unrealistically high performance due to its near-perfect relationship with the target variable. The feature was removed before final model evaluation to avoid potential leakage.

### 3. Random Forest Regressor

A Random Forest Regressor was trained to capture more complex and non-linear relationships between the available features and electricity consumption.

---

## Results

The models were evaluated using:

- **MAE — Mean Absolute Error**
- **RMSE — Root Mean Squared Error**
- **R² — Coefficient of Determination**

| Model | MAE (kW) | RMSE (kW) | R² |
|---|---:|---:|---:|
| Naive Baseline | 0.3808 | 0.5894 | 0.3447 |
| Linear Regression | 0.2155 | 0.2885 | 0.8430 |
| **Random Forest** | **0.1660** | **0.2465** | **0.8854** |

### Best Model

The **Random Forest Regressor** achieved the best overall performance.

Compared with the Naive Baseline, it reduced the MAE from **0.3808 kW to 0.1660 kW**, representing approximately a **56.4% reduction in average prediction error**.

The final model explained approximately **88.54% of the variation** in household electricity consumption.

---

## Key Findings

### 1. Potential Data Leakage Was Identified

`Global_intensity` had an almost perfect correlation of approximately **0.999** with `Global_active_power`.

When initially included in the model, Linear Regression achieved an unrealistically high:

- MAE: **0.0128 kW**
- RMSE: **0.0203 kW**
- R²: **0.9992**

After removing `Global_intensity`, the model produced more realistic results:

- MAE: **0.2155 kW**
- RMSE: **0.2885 kW**
- R²: **0.8430**

This demonstrates the importance of investigating unusually strong model performance and checking for potential data leakage.

### 2. Historical Consumption Is Useful for Forecasting

The engineered lag and rolling features helped capture temporal dependencies in household electricity consumption.

Features such as `Lag_1`, `Lag_24`, and `Lag_168` provide information about recent, daily, and weekly consumption patterns.

### 3. Random Forest Performed Best

Random Forest outperformed both the Naive Baseline and Linear Regression.

The model achieved an average prediction error of **0.1660 kW**, which is approximately **15.2% of the average household consumption** of 1.092 kW.

### 4. Peak Consumption Is More Difficult to Predict

Model diagnostic plots showed that predictions generally follow actual consumption patterns, although some high-consumption periods tend to be under-predicted.

Improving peak-demand forecasting is therefore an important area for future work.

---

## Feature Importance


Feature importance analysis showed that `Sub_metering_3` was the most influential feature in the evaluated Random Forest model, followed by historical consumption features such as `Lag_1`.

However, an important forecasting consideration is that sub-metering measurements may not be available before the future period being predicted in a real-world one-hour-ahead forecasting system.

Future versions of this project should therefore evaluate a stricter feature set containing only information that is genuinely available at prediction time.

---

## Limitations

- The dataset represents electricity consumption from a single household.
- The model may not generalise directly to other households or environments.
- External variables such as weather, occupancy, and electricity prices were not included.
- Some electrical measurements may not be available before the prediction period in a real-world forecasting system.
- High electricity consumption peaks are more difficult to predict accurately.
- The models were evaluated using a single chronological train-test split.
- The project currently performs offline prediction rather than real-time forecasting.

---

## Future Work

Possible improvements include:

- Creating a forecasting feature set using only variables available at prediction time.
- Comparing the current model with a model based only on historical and temporal features.
- Performing Random Forest hyperparameter tuning.
- Adding weather and other external variables.
- Testing additional models such as XGBoost and LightGBM.
- Using time-series cross-validation.
- Improving peak-demand prediction.
- Building an interactive Streamlit forecasting application.
- Extending the approach to multiple households.

---

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/a-a-qasim/household-energy-consumption-prediction.git
cd household-energy-consumption-prediction
```


### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### Windows

```bash
.venv\Scripts\activate
```

### Mac/Linux

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip).

Place the extracted file in:

```text
data/raw/household_power_consumption.txt
```

### 5. Run the Notebooks

Run the notebooks in the following order:

```text
01_data_understanding.ipynb

02_Data_Preparation_and_Feature_Engineering.ipynb

03_Model_Development_and_Evaluation.ipynb
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.13 | Core programming language |
| Pandas | Data manipulation and time-series processing |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning models and evaluation |
| Joblib | Model serialization |
| Jupyter Notebook | Interactive data science workflow |
| Visual Studio Code | Development environment |



---

## Author

**Abubakar Abubakar Qasim**

Electrical Engineering Student | ALX Data Science Graduate

[LinkedIn](https://www.linkedin.com/in/abubakarabubakarqasim) · [GitHub](https://github.com/a-a-qasim)


---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.