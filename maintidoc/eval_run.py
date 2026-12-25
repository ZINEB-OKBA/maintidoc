"""Évaluation complète (étape 6).

  python eval_run.py --engine extractif            # sans modèle : recherche + scénarios qui n'exigent pas de LLM
  python eval_run.py --engine groq:qwen/qwen3.8-27b --pause 3     # avec Groq (clé dans GROQ_API_KEY) ; --pause ménage le quota
  python eval_run.py --engine extractif --calibrate               # propose un seuil d'abstention pour le reranker
  python eval_run.py --engine extractif --calibrate --apply       # ... et l'active (data/rerank_threshold.json)

Écrit : data/eval/report.md (lisible), data/eval/results.json (détail), data/eval/threshold_proposal.json.
Ne crée JAMAIS de ticket : les scénarios s'arrêtent au brouillon.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from maintidoc import config, evaluation, generation, graph, ingest, tracking, vectorstore

SCENARIOS = Path(__file__).parent / "eval" / "scenarios.json"
OUT = config.DATA_DIR / "eval"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="extractif", help="extractif | groq:<modèle> | <modèle Ollama>")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--big", action="store_true", help="reranker précis (bge-reranker-v2-m3)")
    ap.add_argument("--pause", type=float, default=0.0, help="secondes entre deux scénarios (quota API)")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--apply", action="store_true", help="avec --calibrate : active le seuil proposé")
    ap.add_argument("--only", default="", help="ex. S01,S02 : ne lancer que ces scénarios")
    a = ap.parse_args()
    engine = generation.EXTRACTIVE_MODEL if a.engine.startswith("extractif") else a.engine
    data = json.loads(SCENARIOS.read_text(encoding="utf-8"))

    pdf = config.DEFAULT_PDF.read_bytes()
    problems = ingest.check_pdf(pdf)
    if problems:
        sys.exit("PDF suspect : " + " ; ".join(problems))
    texts, tables, images = ingest.parse_pdf(pdf)
    client = vectorstore.get_client()
    reranker = None
    try:
        vectorstore.index_records(client, texts, tables, images)
        if not a.no_rerank:
            from maintidoc.reranker import Reranker
            reranker = Reranker(config.RERANKERS["précis (bge-reranker-v2-m3, ~2,2 Go)"] if a.big else config.DEFAULT_RERANKER)
        doc_version = texts[0]["doc_version"]

        # 1. recherche
        corpus = vectorstore.scroll_all(client, config.COL_TEXT)
        modes = {"sans reranker": None, **({"avec reranker": reranker} if reranker else {})}
        retr = evaluation.run_retrieval(lambda q: vectorstore.search_text(client, q, top_k=10), corpus, data["retrieval"], modes)
        print("Recherche :", json.dumps(retr["modes"], indent=1))

        # 2. seuil du reranker
        proposal = None
        if a.calibrate:
            if reranker is None:
                sys.exit("--calibrate exige le reranker (retire --no-rerank).")
            pos = [reranker.rerank(q["question"], vectorstore.search_text(client, q["question"], top_k=10))[0]["rerank_score"]
                   for q in data["retrieval"]]
            neg = [reranker.rerank(q, vectorstore.search_text(client, q, top_k=10))[0]["rerank_score"] for q in data["negatives"]]
            proposal = {**evaluation.calibrate_threshold(pos, neg), "reranker": reranker.model_name}
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "threshold_proposal.json").write_text(json.dumps(proposal, indent=1), encoding="utf-8")
            print("Seuil proposé :", proposal)
            if a.apply:
                config.RERANK_THRESHOLD_FILE.write_text(json.dumps(proposal, indent=1), encoding="utf-8")
                print("Seuil activé :", config.RERANK_THRESHOLD_FILE)

        # 3. scénarios de bout en bout
        from langgraph.checkpoint.memory import InMemorySaver
        saver = InMemorySaver()

        def make_assistant(user):
            deps = graph.build_deps(user, client, reranker, engine, doc_version=doc_version)
            return graph.Assistant(deps, checkpointer=saver)

        scs = data["scenarios"]
        if a.only:
            scs = [s for s in scs if s["id"] in set(a.only.split(","))]
        from maintidoc import photo
        results = evaluation.run_scenarios(
            make_assistant, scs, engine, a.pause, photo.prepare_photo(evaluation.synthetic_photo()),
            progress=lambda r: print(f"  {r['id']} {'OK ' if r['passed'] else 'ÉCHEC'} {r['category']:<13} {r['seconds']:.1f}s {r['details']}"))
        summary = evaluation.summarize(results)
        meta = {"engine": engine, "reranker": getattr(reranker, "model_name", None), "prompt": generation.PROMPT_VERSION,
                "doc_version": doc_version, "date": datetime.now().strftime("%Y-%m-%d %H:%M")}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "report.md").write_text(evaluation.render_report(meta, retr, results, summary, proposal), encoding="utf-8")
        (OUT / "results.json").write_text(json.dumps({"meta": meta, "retrieval": retr, "scenarios": results, "summary": summary},
                                                     ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"\n{summary['reussis']}/{summary['evalues']} scénarios réussis ({summary['taux']:.0%}). Rapport : {OUT / 'report.md'}")
        run_id = tracking.log_evaluation(meta, retr, summary, [OUT / "report.md", OUT / "results.json"])
        print(f"Run MLflow : {run_id}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
