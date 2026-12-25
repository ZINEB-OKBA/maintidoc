"""Indexation en ligne de commande :  python build_index.py [--force] [chemin.pdf]"""
import sys
from pathlib import Path

from maintidoc import config, ingest, vectorstore

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pdf = Path(args[0]) if args else config.DEFAULT_PDF
    data = pdf.read_bytes()
    problems = ingest.check_pdf(data)
    if problems and "--ignore-warnings" not in sys.argv:
        print("ATTENTION — PDF suspect :", *problems, sep="\n  - ")
        print("Si le terminal affiche aussi 'zlib error', le fichier est corrompu : recopiez-le depuis le zip d'origine.")
        print("(Scan légitime ou page volontairement vide ? relancez avec --ignore-warnings.) Indexation annulée.")
        sys.exit(1)
    texts, tables, images = ingest.parse_pdf(data)
    n_rows = sum(t["type"] == "ligne_tableau" for t in tables)
    print(f"Extrait : {len(texts)} éléments texte, {len(tables) - n_rows} tableaux, {n_rows} lignes de tableau, {len(images)} images")
    client = vectorstore.get_client()
    try:
        print("Résultat :", vectorstore.index_records(client, texts, tables, images, force="--force" in sys.argv))
    finally:
        client.close()   # évite le warning "Exception ignored in QdrantClient.__del__"
