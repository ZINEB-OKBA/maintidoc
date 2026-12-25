"""Teste le modèle Ollama : vision + JSON.   python test_llm.py [modele]     (ex: groq:qwen/qwen3.8-27b, qwen3.5:latest ou un modèle :cloud)
À lancer APRES build_index.py (utilise une image extraite du manuel)."""
import json
import sys
import time
from pathlib import Path

from maintidoc import config, generation

model = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:latest"
imgs = sorted(config.IMAGES_DIR.rglob("*IMG*.png"))
assert imgs, "Aucune image : lance d'abord python build_index.py"
img = next((p for p in imgs if "P05" in p.name), imgs[0])          # FIG-04 (voyants) si dispo
evidence = [{"id": "P05-TAB01-R01", "page": 5, "type": "ligne_tableau",
             "content": "[4. Voyants] Code: AL-01 | Etat: Orange | Signification: Chemin FC degrade | Reponse: Verifier DIAG-FC-01 et FIG-02"},
            {"id": img.stem, "page": 5, "type": "image", "content": "Image originale."}]
t = time.time()
raw = generation.call_vlm("Que signifie AL-01 ? Decris aussi l'image jointe en une phrase.",
                          evidence, [{"bytes": img.read_bytes()}], model)
print(f"Durée : {time.time() - t:.0f} s | modèle : {model}\n--- sortie brute ---\n{raw}\n--- analyse ---")
try:
    out = generation.parse_json(raw)
    print("JSON valide | statut :", out.get("status"))
    print("citations vérifiables :", generation.validate_citations(out, evidence))
except Exception as ex:
    print("JSON NON valide :", ex)
