import argparse
import csv
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


DATA_PATH = Path(__file__).parent / "data" / "housing.csv"
FEATURE_COLUMNS = ("area_sqft", "bedrooms", "bathrooms", "age_years")
TARGET_COLUMN = "price_usd"


def load_housing_data(path: Path) -> tuple[list[list[float]], list[float]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required_columns = set(FEATURE_COLUMNS + (TARGET_COLUMN,))
        missing_columns = required_columns.difference(reader.fieldnames or ())
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Dataset is missing required columns: {missing}")

        features = []
        prices = []
        for row in reader:
            features.append([float(row[column]) for column in FEATURE_COLUMNS])
            prices.append(float(row[TARGET_COLUMN]))

    if len(features) < 4:
        raise ValueError("Dataset must contain at least four houses.")
    return features, prices


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a linear regression model and estimate a house price."
    )
    parser.add_argument("--area-sqft", type=float, default=1500)
    parser.add_argument("--bedrooms", type=float, default=3)
    parser.add_argument("--bathrooms", type=float, default=2)
    parser.add_argument("--age-years", type=float, default=10)
    args = parser.parse_args()

    features, prices = load_housing_data(DATA_PATH)
    x_train, x_test, y_train, y_test = train_test_split(
        features, prices, test_size=0.25, random_state=42
    )

    model = LinearRegression()
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    print(f"Mean absolute error: ${mean_absolute_error(y_test, predictions):,.2f}")
    print(f"R-squared score: {r2_score(y_test, predictions):.3f}")

    house = [[args.area_sqft, args.bedrooms, args.bathrooms, args.age_years]]
    estimated_price = model.predict(house)[0]
    print(f"Estimated house price: ${estimated_price:,.2f}")


if __name__ == "__main__":
    main()
