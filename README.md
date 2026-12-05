# House Price Prediction

A small scikit-learn example that trains a linear regression model using house
area, bedroom and bathroom counts, and age. The included CSV is illustrative
sample data, not a source of real market valuations.

## Run

```powershell
python -m pip install -r requirements.txt
python house_price_prediction.py
```

Provide a different property to estimate with command-line options:

```powershell
python house_price_prediction.py --area-sqft 1800 --bedrooms 3 --bathrooms 2 --age-years 5
```

The script reports holdout-set mean absolute error and R², then estimates the
price for the supplied property.
