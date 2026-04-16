import pandas as pd
import numpy as np
import os
import cv2

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error, mean_squared_error
import joblib

df = pd.read_csv('data_auta.csv', sep='\t', encoding='utf-8')

df.replace('N/A', np.nan, inplace=True)

df['Cena_Kc'] = pd.to_numeric(df['Cena_Kc'], errors='coerce')
df['Rok'] = pd.to_numeric(df['Rok'], errors='coerce')
df['Najezd_KM'] = pd.to_numeric(df['Najezd_KM'], errors='coerce')
df['Vykon_kW'] = pd.to_numeric(df['Vykon_kW'], errors='coerce')

df.dropna(subset=['Cena_Kc', 'Rok', 'Model', 'Cesta_k_obrazku'], inplace=True)
df = df[df['Cena_Kc'] > 0]

df['Vykon_kW'] = df['Vykon_kW'].fillna(df['Vykon_kW'].median())
df['Najezd_KM'] = df['Najezd_KM'].fillna(df['Najezd_KM'].median())


df = df[df['Cesta_k_obrazku'].apply(lambda x: os.path.exists(x))]

if len(df) == 0:
    raise ValueError("Nenalezene složka s obrázky")

image_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')

image_features_list = []
processed_indices = []

for index, cesta in df['Cesta_k_obrazku'].items():
    cesta_absolutni = os.path.abspath(str(cesta))

    try:
        img_raw = np.fromfile(cesta_absolutni, np.uint8)
        img = cv2.imdecode(img_raw, cv2.IMREAD_COLOR)

        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))

        img_array = np.expand_dims(img, axis=0)
        img_array = preprocess_input(img_array)

        features = image_model.predict(img_array, verbose=0)
        image_features_list.append(features[0])
        processed_indices.append(index)

    except Exception as e:
        print(f"Chyba při zpracování {cesta_absolutni}: {e}")
        continue

df = df.loc[processed_indices].copy()

img_cols = [f"img_{i}" for i in range(1280)]
df_img = pd.DataFrame(image_features_list, columns=img_cols, index=df.index)
df_combined = pd.concat([df, df_img], axis=1)

print(f"Úspěšně zpracováno {len(df_combined)} fotek")


X = df_combined[['Znacka', 'Model', 'Rok', 'Najezd_KM', 'Palivo', 'Vykon_kW', 'Pohon', 'Prevodovka'] + img_cols]
y = df_combined['Cena_Kc']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

numeric_features = ['Rok', 'Najezd_KM', 'Vykon_kW']
categorical_features = ['Znacka', 'Model', 'Palivo', 'Pohon', 'Prevodovka']
image_features = img_cols

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('img', Pipeline([('scaler', StandardScaler()), ('pca', PCA(n_components=50))]), image_features)
    ])

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

mape = mean_absolute_percentage_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))


print(f"R2 Score: {r2 * 100:.2f} %")
print(f"Průměrná procentuální chyba: {mape * 100:.2f} %")
print(f"Průměrná chyba v korunách (MAE):   ± {mae:,.0f} Kč".replace(',', ' '))
print(f"Chyba s penalizací extrémů (RMSE): ± {rmse:,.0f} Kč".replace(',', ' '))

joblib.dump(model, 'model_predikce_ceny.pkl')
print("Model byl  uložen")