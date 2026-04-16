from flask import Flask, render_template, request
import webbrowser
import numpy as np
import pandas as pd
import cv2
import json
import base64
import joblib
import sys
import os

from tensorflow.keras.models import load_model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def cesta_k_internimu(relativni_cesta):
    try:
        zakladni_slozka = sys._MEIPASS
    except Exception:
        zakladni_slozka = os.path.abspath(".")
    return os.path.join(zakladni_slozka, relativni_cesta)


def cesta_k_externimu(relativni_cesta):
    if getattr(sys, 'frozen', False):
        zakladni_slozka = os.path.dirname(sys.executable)
    else:
        zakladni_slozka = os.path.abspath(".")
    return os.path.join(zakladni_slozka, relativni_cesta)


if getattr(sys, 'frozen', False):
    app = Flask(__name__, root_path=sys._MEIPASS, template_folder='templates')
else:
    app = Flask(__name__)

try:
    with open(cesta_k_externimu('kategorie_aut.json'), 'r', encoding='utf-8') as f:
        slovnik = json.load(f)
    jmena_aut = {cislo: jmeno.replace("_", " ") for jmeno, cislo in slovnik.items()}
except FileNotFoundError:
    print("Soubor kategorie_aut.json nenalezen!")

try:
    model_znacka = load_model(cesta_k_externimu('model_rozpoznavani_znacek.h5'))
    model_cena = joblib.load(cesta_k_externimu('model_predikce_ceny.pkl'))
    model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
    print("Všechny modely byly úspěšně načteny.")
except Exception as e:
    print(f"Chyba při načítání modelů: {e}")


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        rezim = request.form.get('rezim')

        if 'foto' not in request.files or request.files['foto'].filename == '':
            return render_template('index.html', chyba="Nebyla vybrána žádná fotka")

        file = request.files['foto']

        try:
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if img is None:
                return render_template('index.html', chyba="Tento soubor nelze přečíst jako obrázek")

            _, buffer = cv2.imencode('.jpg', img)
            img_base64 = base64.b64encode(buffer).decode('utf-8')

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (224, 224))
            img_array = np.expand_dims(img_resized, axis=0)
            img_array = preprocess_input(img_array)

            if rezim == 'znacka':
                predikce = model_znacka.predict(img_array, verbose=0)[0]
                top_3_indexy = np.argsort(predikce)[-3:][::-1]
                vysledky_znacka = []
                for idx in top_3_indexy:
                    vysledky_znacka.append({
                        'auto': jmena_aut[idx],
                        'sance': round(float(predikce[idx]) * 100, 1)
                    })
                return render_template('index.html', obrazek=img_base64, vysledky_znacka=vysledky_znacka)

            elif rezim == 'cena':
                features = model.predict(img_array, verbose=0)[0]
                img_dict = {f"img_{i}": features[i] for i in range(1280)}

                form_data = {
                    'Znacka': request.form.get('znacka'),
                    'Model': request.form.get('model'),
                    'Rok': int(request.form.get('rok')),
                    'Najezd_KM': int(request.form.get('najezd')),
                    'Palivo': request.form.get('palivo'),
                    'Vykon_kW': float(request.form.get('vykon')),
                    'Pohon': request.form.get('pohon'),
                    'Prevodovka': request.form.get('prevodovka')
                }

                df_input = pd.DataFrame([{**form_data, **img_dict}])
                odhad_ceny = model_cena.predict(df_input)[0]
                cena_hezky = f"{odhad_ceny:,.0f} Kč".replace(',', ' ')

                return render_template('index.html', obrazek=img_base64, vysledek_cena=cena_hezky, info=form_data)

        except Exception as e:
            return render_template('index.html', chyba=f"Chyba při zpracování: {str(e)}")

    return render_template('index.html')


if __name__ == '__main__':
    webbrowser.open_new('http://127.0.0.1:8080/')
    app.run(host='127.0.0.1', port=8080, debug=False, use_reloader=False)