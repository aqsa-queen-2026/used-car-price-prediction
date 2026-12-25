# Used Car Price Prediction System

## Problem
Buyers and sellers often do not know the fair price of a used car.

## Dataset
Pakistan Used Car Prices 2023 (PakWheels data, Kaggle,
by Talha Barkaat Ahmad, license CC BY-SA 4.0)

## Results (test data)
| Model | MAE (PKR) | R2 |
|---|---|---|
| Linear Regression | 1,145,441 | 0.626 |
| Random Forest | 317,217 | 0.952 |

## How to run
    pip install -r requirements.txt
    streamlit run app/app.py

## Limitations
Prices reflect the dataset period, not today's market.
Cars up to model year 2022 only.
