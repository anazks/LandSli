import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import argparse
import sys
import warnings

# Ignore user warnings for feature names missing when predicting
warnings.filterwarnings('ignore', category=UserWarning)

def main():
    parser = argparse.ArgumentParser(description='Predict Landslide Risk based on Temperature and Humidity.')
    parser.add_argument('-t', '--temp', type=float, help='Temperature (°C)')
    parser.add_argument('-u', '--humidity', type=float, help='Humidity (%)')
    parser.add_argument('-f', '--file', type=str, default='regenerated_landslide_risk_dataset.csv', help='Path to dataset')

    args = parser.parse_args()

    print("Loading dataset...")
    try:
        df = pd.read_csv(args.file)
    except FileNotFoundError:
        print(f"Error: Dataset file '{args.file}' not found.")
        sys.exit(1)

    # Features selected based on user request: Temperature and Humidity
    features = ['Temperature (°C)', 'Humidity (%)']
    target = 'Landslide Risk Prediction'

    # Check if necessary columns exist
    for col in features + [target]:
        if col not in df.columns:
            print(f"Error: Required column '{col}' not found in the dataset.")
            sys.exit(1)

    X = df[features]
    y = df[target]

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training Random Forest Classifier on Temperature and Humidity...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)

    # Evaluate the model
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model validation accuracy: {acc * 100:.2f}%\n")

    # If the user provided inputs, predict for them
    if args.temp is not None and args.humidity is not None:
        # Create a dataframe for the input to avoid feature name warnings
        input_data = pd.DataFrame([{
            'Temperature (°C)': args.temp,
            'Humidity (%)': args.humidity
        }])
        
        prediction = model.predict(input_data)[0]
        
        print(f"--- PREDICTION RESULT ---")
        print(f"Temperature: {args.temp} °C")
        print(f"Humidity:    {args.humidity} %")
        print(f"=> Predicted Landslide Risk: {prediction}")
    else:
        print("To make a prediction, please provide temperature and humidity.")
        print("Example: python predict_landslide.py --temp 25 --humidity 80")

if __name__ == '__main__':
    main()
