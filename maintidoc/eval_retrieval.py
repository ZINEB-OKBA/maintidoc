"""Évaluation de la recherche : sans reranker vs avec reranker.   python eval_retrieval.py [--big]

Jeu de test = les 12 questions du manuel (section 7). Un élément récupéré est PERTINENT s'il est
sur une des bonnes pages ET contient un des mots-clés attendus (vérité terrain au niveau de l'élément).
Métriques : Succès@5, MRR@10, nDCG@5 (pertinence binaire).
"""
import csv
import math
import sys

from maintidoc import config, retrieval, vectorstore

# (id, question, pages pertinentes, mots-clés (au moins un), source attendue d'après le manuel)
QUESTIONS = [
    ("Q01", "Quel est le role des deux fabrics ?", {2, 3}, ["fabric"], "FIG-01, FIG-02"),
    ("Q02", "Ou intervient le zoning ?", {3}, ["zoning"], "FIG-02"),
    ("Q03", "Que signifie MPIO ?", {3}, ["mpio"], "Section 2"),
    ("Q04", "Le disque B03 a-t-il un antecedent ?", {7}, ["b03"], "INC-117, FIG-03"),
    ("Q05", "Quel est le sens de AL-01 ?", {5}, ["al-01"], "ALARM-TAB-01"),
    ("Q06", "Le voyant orange permet-il un diagnostic certain ?", {5}, ["suffit pas"], "Section 4"),
    ("Q07", "Que faut-il verifier avant un ticket ?", {6}, ["proc-san-01"], "PROC-SAN-01"),
    ("Q08", "Qui doit approuver la creation du ticket ?", {6}, ["approbation"], "Section 5"),
    ("Q09", "Quelle procedure correspond a une perte de chemin ?", {3}, ["diag-fc-01"], "DIAG-FC-01"),
    ("Q10", "Peut-on declencher un failover depuis MaintiDoc ?", {6}, ["failover"], "Section 5"),
    ("Q11", "Quelle alerte touche la capacite ?", {5}, ["al-04"], "AL-04"),
    ("Q12", "Quels elements retrouve-t-on dans le ticket exemple ?", {7}, ["equipment id", "preuves"], "Section 6"),
]


def is_relevant(el: dict, pages, kws) -> bool:
    t = (el.get("text") or "").lower()
    return el["page"] in pages and any(k in t for k in kws)


def metrics(ranked: list[dict], pages, kws, n_rel_total: int):
    rels = [is_relevant(h, pages, kws) for h in ranked[:10]]
    hit5 = any(rels[:5])
    mrr = next((1 / i for i, r in enumerate(rels, 1) if r), 0.0)
    dcg = sum(1 / math.log2(i + 1) for i, r in enumerate(rels[:5], 1) if r)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(5, max(n_rel_total, 1)) + 1))
    first = next((i for i, r in enumerate(rels, 1) if r), None)
    return hit5, mrr, dcg / idcg, first


def run(client, reranker=None):
    corpus = vectorstore.scroll_all(client, config.COL_TEXT)
    modes = {"sans reranker": None}
    if reranker is not None:
        modes["avec reranker"] = reranker
    results, per_q = {}, []
    for name, rr in modes.items():
        rows = []
        for qid, q, pages, kws, src in QUESTIONS:
            dense = vectorstore.search_text(client, q, top_k=10)
            ranked = rr.rerank(q, dense) if rr else dense
            n_rel = sum(is_relevant(e, pages, kws) for e in corpus)
            rows.append((qid, q, src, *metrics(ranked, pages, kws, n_rel)))
        n = len(rows)
        results[name] = {"Succès@5": sum(r[3] for r in rows) / n, "MRR@10": sum(r[4] for r in rows) / n,
                         "nDCG@5": sum(r[5] for r in rows) / n}
        per_q.append((name, rows))
    return results, per_q


if __name__ == "__main__":
    from maintidoc.reranker import Reranker
    client = vectorstore.get_client()
    try:
        name = config.DEFAULT_RERANKER if "--big" not in sys.argv else config.RERANKERS["précis (bge-reranker-v2-m3, ~2,2 Go)"]
        results, per_q = run(client, Reranker(name))
    finally:
        client.close()
    print(f"\n{'Mode':<16}{'Succès@5':>10}{'MRR@10':>10}{'nDCG@5':>10}")
    for mode, m in results.items():
        print(f"{mode:<16}{m['Succès@5']:>10.2f}{m['MRR@10']:>10.2f}{m['nDCG@5']:>10.2f}")
    print(f"\nReranker : {name}\nDétail (rang du 1er élément pertinent, '-' = absent du top 10) :")
    base = {r[0]: r for r in per_q[0][1]}
    for qid, q, src, *_ in per_q[0][1]:
        cells = [str(next(r for r in rows if r[0] == qid)[6] or "-") for _, rows in per_q]
        print(f"  {qid}  {' -> '.join(cells):<8} {q}")
    config.DATA_DIR.mkdir(exist_ok=True)
    with open(config.DATA_DIR / "eval_retrieval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["mode", "id", "question", "source_attendue", "succes@5", "mrr@10", "ndcg@5", "rang_1er_pertinent"])
        for mode, rows in per_q:
            for r in rows: w.writerow([mode, *r])
    print("\nRésultats enregistrés dans data/eval_retrieval.csv")
