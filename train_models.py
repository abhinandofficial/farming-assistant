# train_models.py
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from joblib import dump
import os

def train_yield_model(out_path="models/yield_model.joblib"):
    # Synthetic dataset example
    # Features: [avg_temp_c, total_rain_mm, soil_moisture_pct, fertilizer_kg_per_hectare]
    rng = np.random.RandomState(42)
    n = 2000
    avg_temp = rng.normal(25, 4, size=n)            # degrees C
    total_rain = rng.normal(300, 120, size=n)      # mm per season
    soil_moist = rng.normal(30, 10, size=n)        # %
    fert = rng.normal(50, 30, size=n)              # kg/ha

    # Generate a synthetic yield (tons/ha) with some noise
    yield_tph = (
        0.05 * total_rain
        + 0.8 * (30 - np.abs(avg_temp - 25))   # best temp around 25C
        + 0.03 * soil_moist
        + 0.02 * fert
        + rng.normal(0, 3, size=n)
    )

    X = np.vstack([avg_temp, total_rain, soil_moist, fert]).T
    y = yield_tph

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    print("Train R^2:", model.score(X_train, y_train))
    print("Test R^2:", model.score(X_test, y_test))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    dump(model, out_path)
    print("Saved yield model to", out_path)

if __name__ == "__main__":
    train_yield_model()

    # NOTE: Disease model training template (requires labeled images)
    # If you have folder structure:
    #   data/
    #     healthy/
    #     blight/
    #     rust/
    # Use transfer learning (MobileNetV2) to train a classifier and save as models/disease_model.h5
    #
    # Example (high-level):
    # from tensorflow.keras.applications import MobileNetV2
    # from tensorflow.keras.preprocessing.image import ImageDataGenerator
    # from tensorflow.keras import layers, Model
    #
    # base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
    # x = base.output
    # x = layers.GlobalAveragePooling2D()(x)
    # x = layers.Dense(128, activation='relu')(x)
    # preds = layers.Dense(num_classes, activation='softmax')(x)
    # model = Model(inputs=base.input, outputs=preds)
    # compile and train with ImageDataGenerator.
    #
    # model.save('models/disease_model.h5')
