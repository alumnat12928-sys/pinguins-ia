import json
import urllib.request

URL_BASE = "http://127.0.0.1:5000/predict"

pinguins_prova = [
    {
        "descripcio": "Pingüí 1 (Torgersen, bec curt i profund, massa moderada)",
        "dades": {
            "island": "Torgersen",
            "bill_length_mm": 39.1,
            "bill_depth_mm": 18.7,
            "flipper_length_mm": 181.0,
            "body_mass_g": 3750.0,
            "sex": "Male",
        },
    },
    {
        "descripcio": "Pingüí 2 (Biscoe, bec llarg i estret, aleta llarga i gran massa)",
        "dades": {
            "island": "Biscoe",
            "bill_length_mm": 50.0,
            "bill_depth_mm": 16.3,
            "flipper_length_mm": 230.0,
            "body_mass_g": 5700.0,
            "sex": "Male",
        },
    },
]

models = ["logreg", "svm", "dt", "knn"]

for model in models:
    print("=" * 65)
    print(f"MODEL: {model.upper()}  ->  POST {URL_BASE}/{model}")
    print("=" * 65)
    for idx, p in enumerate(pinguins_prova, start=1):
        req = urllib.request.Request(
            f"{URL_BASE}/{model}",
            data=json.dumps(p["dades"]).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            resultat = json.loads(resp.read().decode("utf-8"))

        print(f"\nPetició {idx}: {p['descripcio']}")
        print(f"Entrada:   {p['dades']}")
        print(f"Resposta:  {json.dumps(resultat, ensure_ascii=False)}")
    print()