import pandas as pd
import numpy as np
import os
import json
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

df = pd.read_csv('data_auta.csv', sep='\t', encoding='utf-8')

df['Cesta_Absolutni'] = df['Cesta_k_obrazku'].apply(lambda x: os.path.abspath(str(x)))
df = df[df['Cesta_Absolutni'].apply(lambda x: os.path.exists(x))]

min_fotek = 10
pocty = df['Znacka'].value_counts()
caste_znacky = pocty[pocty >= min_fotek].index

df = df[df['Znacka'].isin(caste_znacky)]

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['Znacka'])

BATCH_SIZE = 32
IMG_SIZE = (224, 224)

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)

test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

seznam_vsech_znacek = list(caste_znacky)

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df, x_col="Cesta_Absolutni", y_col="Znacka",
    target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical", shuffle=True,
    classes=seznam_vsech_znacek
)

test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df, x_col="Cesta_Absolutni", y_col="Znacka",
    target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False,
    classes=seznam_vsech_znacek
)

tridy_v_treninku = train_generator.classes
vahy = compute_class_weight('balanced', classes=np.unique(tridy_v_treninku), y=tridy_v_treninku)
slovnik_vah = dict(enumerate(vahy))

slovnik_kategorii = train_generator.class_indices
with open('kategorie_aut.json', 'w', encoding='utf-8') as f:
    json.dump(slovnik_kategorii, f, ensure_ascii=False, indent=4)


base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(len(caste_znacky), activation='softmax')
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=10,
    class_weight=slovnik_vah
)

base_model.trainable = True

for layer in base_model.layers[:100]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001), loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=10,
    class_weight=slovnik_vah
)

model.save('model_rozpoznavani_znacek.h5')
print("Model byl  uložen")