import requests
from bs4 import BeautifulSoup
import csv
import time
import re
import os


def stahni_obrazek(url, nazev, headers):
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            cesta = os.path.join("data/obrazky_aut", nazev)
            with open(cesta, 'wb') as f:
                f.write(response.content)
            return cesta
    except Exception as e:
        pass
    return "N/A"


def scrape_data(pages=1000):
    output_file = 'data_auta.csv'

    if not os.path.exists("data/obrazky_aut"):
        os.makedirs("data/obrazky_aut")


    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(
            ['Znacka', 'Model', 'Cena_Kc', 'Rok', 'Najezd_KM', 'Palivo', 'Motor', 'Vykon_kW', 'Pohon', 'Prevodovka','Cesta_k_obrazku'])

        total_saved = 0
        image_counter = 0
        seen_auta = set()

        for p in range(1, pages + 1):
            url = f"https://www.aaaauto.cz/ojete-vozy/?page={p}"

            try:
                res = requests.get(url, timeout=15)
                if res.status_code != 200:
                    print(f"Error {res.status_code}")
                    break

                soup = BeautifulSoup(res.content, 'html.parser')

                cards = soup.find_all('div', {'data-ga-action': 'list-item'})
                if not cards:
                    cards = [a.find_parent('div') for a in soup.find_all('a', href=True) if
                             '/cz/product/' in a['href'] or '/cz/' in a['href'] and '.html' in a['href']]

                count_on_page = 0
                for card in cards:
                    try:
                        title_tag = card.find(['h2', 'h3'])
                        if not title_tag: continue

                        raw_title = title_tag.get_text()
                        parts = [p.strip() for p in raw_title.split('\n') if p.strip()]

                        if len(parts) >= 2:
                            znacka = parts[0]
                            zbytek = " ".join(parts[1:])
                        else:
                            znacka = parts[0].split(' ')[0]
                            zbytek = parts[0].replace(znacka, '').strip()

                        roky_v_textu = re.findall(r'\b(?:19|20)\d{2}\b', zbytek)

                        if roky_v_textu:
                            rok_z_titulku = roky_v_textu[-1]

                            if ',' in zbytek:
                                model = zbytek.split(',')[0].strip()
                            else:
                                model = zbytek.rsplit(rok_z_titulku, 1)[0].strip()

                            if not model:
                                model = rok_z_titulku
                                rok_z_titulku = None
                        else:
                            model = zbytek.replace(',', '').strip()
                            rok_z_titulku = None

                        valid_prices = []
                        price_elems = card.find_all(
                            lambda tag: tag.name in ['span', 'strong', 'div', 'p'] and 'Kč' in tag.text)

                        for elem in price_elems:
                            text = elem.get_text(strip=True).lower()
                            if "měs" not in text and "od" not in text and "splát" not in text:
                                nums = "".join(filter(str.isdigit, text))
                                if nums:
                                    valid_prices.append(int(nums))

                        price = "0"
                        if valid_prices:
                            nejvyssi_cena = max(valid_prices)
                            if nejvyssi_cena > 20000:
                                price = str(nejvyssi_cena)

                        specs = [li.get_text(strip=True).replace('\xa0', ' ') for li in card.find_all('li')]

                        rok = rok_z_titulku if rok_z_titulku else "N/A"
                        km = "N/A"
                        palivo = "N/A"
                        motor_raw = "N/A"
                        prevodovka = "Manuál"

                        for s in specs:
                            s_lower = s.lower()

                            if rok == "N/A" and re.match(r'^(19|20)\d{2}$', s):
                                rok = s
                            elif "km" in s_lower:
                                km = "".join(filter(str.isdigit, s))
                            elif palivo == "N/A" and any(p in s_lower for p in ["benzín", "benzin", "nafta", "diesel", "hybrid", "elektro", "lpg", "cng"]):
                                if "záruka" not in s_lower and "carlife" not in s_lower:
                                    palivo = re.sub(r'\s+', ' ', s).strip()
                            elif "automat" in s_lower:
                                prevodovka = "Automat"
                            elif "kw" in s_lower or any(m in s_lower for m in ["tdi", "tsi", "crdi", "bluehdi", "dci", "xdrive", "sdrive"]):
                                if "kwh" not in s_lower or "kw" in s_lower.replace("kwh", ""):
                                    motor_raw = s.strip()

                        motor = "N/A"
                        vykon_kw = "N/A"
                        pohon = "4x2"

                        if motor_raw != "N/A":
                            if any(p in motor_raw.lower() for p in ["4x4", "xdrive", "awd", "4matic", "quattro"]):
                                pohon = "4x4"

                            vykon_match = re.search(r'(\d+)\s*kw', motor_raw, re.IGNORECASE)
                            if vykon_match:
                                vykon_kw = vykon_match.group(1)

                            if '/' in motor_raw:
                                motor = motor_raw.split('/')[0].strip()
                            else:
                                motor = re.sub(r',\s*4x4', '', motor_raw, flags=re.IGNORECASE)
                                motor = re.sub(r'\s*\d+\s*kw.*', '', motor, flags=re.IGNORECASE).strip()

                        auto_id = f"{znacka}-{model}-{rok}-{km}"

                        if auto_id in seen_auta:
                            continue

                        seen_auta.add(auto_id)

                        img_tag = card.find('img')
                        cesta_k_obrazku = "N/A"

                        if img_tag:
                            img_url = img_tag.get('data-src') or img_tag.get('src')

                            if img_url:
                                if img_url.startswith('//'):
                                    img_url = 'https:' + img_url

                                nazev_souboru = f"auto_{image_counter + 1}.jpg"
                                stazena_cesta = stahni_obrazek(img_url, nazev_souboru)

                                if stazena_cesta != "N/A":
                                    cesta_k_obrazku = stazena_cesta
                                    image_counter += 1

                        writer.writerow([znacka, model, price, rok, km, palivo, motor, vykon_kw, pohon, prevodovka,
                                         cesta_k_obrazku])
                        count_on_page += 1
                        total_saved += 1

                    except Exception as e:
                        continue

                print(f"Found on page: {count_on_page} Total saved: {total_saved}")
                if count_on_page == 0:
                    print("Nebyla nalezena auta")
                    break

                time.sleep(0.5)

            except Exception as e:
                print(f"Error: {e}")
                break

    print(f"Data saved to: '{output_file}'")
    print(f"Downloaded {image_counter} images")


if __name__ == "__main__":
    scrape_data()