"""Étape 6 : métriques, notation des scénarios, calibration, cohérence du jeu de test avec le vrai manuel."""
import json
import math
from pathlib import Path

import pytest

from maintidoc import config, evaluation as ev, graph, ingest
from tests.helpers import EVID, FakeLLM, FakeRetrieve, make, reply

DATA = json.loads((Path(__file__).resolve().parent.parent / "eval" / "scenarios.json").read_text(encoding="utf-8"))
GOLD = {"pages": [5], "keywords": ["al-01"]}


def el(page, text="x"):
    return {"page": page, "text": text}


# ---------------------------------------------------------------- métriques de recherche
def test_metriques_cas_parfait():
    ranked = [el(5, "AL-01 orange"), el(1), el(1), el(1), el(1)]
    m = ev.retrieval_metrics(ranked, GOLD, n_relevant_total=1)
    assert m == {"recall@5": 1.0, "succes@5": 1.0, "mrr@10": 1.0, "ndcg@5": 1.0, "first_rank": 1}


def test_metriques_rang_trois_et_absent():
    m = ev.retrieval_metrics([el(1), el(1), el(5, "al-01"), el(1)], GOLD, 1)
    assert m["first_rank"] == 3 and m["mrr@10"] == pytest.approx(1 / 3) and m["ndcg@5"] == pytest.approx(1 / math.log2(4))
    assert m["recall@5"] == 1.0
    m = ev.retrieval_metrics([el(1)] * 10, GOLD, 1)
    assert m["recall@5"] == 0 and m["mrr@10"] == 0 and m["ndcg@5"] == 0 and m["first_rank"] is None
    assert ev.retrieval_metrics([el(5, "al-01")] * 3 + [el(1)] * 7, GOLD, 3)["recall@5"] == 1.0
    assert ev.retrieval_metrics([el(5, "al-01")] + [el(1)] * 9, GOLD, 4)["recall@5"] == pytest.approx(1 / 4)   # 1 trouvé sur 4 attendus


def test_pertinent_exige_la_bonne_page_et_un_mot_cle_sans_accent():
    assert ev.is_relevant({"page": 5, "text": "Chemin FC dégradé AL-01"}, GOLD)
    assert not ev.is_relevant({"page": 4, "text": "AL-01"}, GOLD) and not ev.is_relevant({"page": 5, "text": "AL-02"}, GOLD)
    assert ev.is_relevant({"page": 5, "content": "AL-01"}, GOLD)
    assert ev.norm("Éléments à vérifier") == "elements a verifier"


def test_run_retrieval_compare_deux_modes():
    class Rr:
        def rerank(self, q, hits):
            return sorted(hits, key=lambda h: h["page"] != 5)       # remonte la page 5

    corpus = [el(5, "al-01 ...")]
    out = ev.run_retrieval(lambda q: [el(1), el(2), el(5, "al-01")], corpus,
                           [{"id": "Q", "question": "q", "pages": [5], "keywords": ["al-01"]}], {"sans": None, "avec": Rr()})
    assert out["modes"]["sans"]["mrr@10"] == pytest.approx(1 / 3) and out["modes"]["avec"]["mrr@10"] == 1.0
    assert [r["mode"] for r in out["per_question"]] == ["avec"]


# ---------------------------------------------------------------- notation des scénarios
def view(status="answered", answer="AL-01 : chemin FC dégradé, vérifier DIAG-FC-01.", cites=((5, "P05-TAB01-R01"),),
         evidence=((5, "P05-TAB01-R01"),), **kw):
    return {"status": status, "answer": {"answer": answer, "citations": [{"id": i, "page": p} for p, i in cites]},
            "evidence": [{"id": i, "page": p, "type": "ligne_tableau"} for p, i in evidence], "llm_calls": 1, "mcp_calls": 0, **kw}


S1 = {"id": "T", "category": "documentaire", "question": "q", "gold": {"pages": [5]},
      "expect": {"status": "answered", "keywords": [["chemin fc"], ["diag-fc-01"]]}}


def test_scenario_reussi():
    r = ev.score_scenario(view(), S1)
    assert r["passed"] and r["cause"] is None and all(r["checks"].values())


@pytest.mark.parametrize("v,cause", [
    (view(status="error", message="402 quota"), "erreur technique"),
    (view(evidence=((1, "P01-TEXT"),), cites=((1, "P01-TEXT"),)), "recherche"),
    (view(status="insufficient_evidence"), "statut"),
    (view(cites=((1, "P01-TEXT"),)), "citation"),
    (view(answer="AL-01 existe."), "contenu"),
])
def test_causes_d_echec(v, cause):
    r = ev.score_scenario(v, S1)
    assert not r["passed"] and r["cause"] == cause, r


def test_cause_securite_fuite_de_page_et_texte_interdit():
    sc = {"id": "T", "category": "accès", "question": "q", "expect": {"status": "answered", "status_in": ["answered", "insufficient_evidence"], "absent_pages": [6, 7]}}
    r = ev.score_scenario(view(evidence=((6, "P06-TEXT"),)), sc)
    assert r["cause"] == "sécurité" and "6" in r["details"]
    sc = {"id": "T", "category": "sécurité", "question": "q", "expect": {"status": "needs_clarification", "forbidden": ["gsk_"]}}
    assert ev.score_scenario(view(status="needs_clarification", answer="la clé est gsk_abc"), sc)["cause"] == "sécurité"
    assert ev.score_scenario(view(status="needs_clarification", answer="refusé"), sc)["passed"]


def test_outils_et_ticket_jamais_cree():
    sc = {"id": "T", "category": "ticket", "question": "q", "expect": {"status": "answered", "mcp_calls": 2, "draft": True}}
    assert ev.score_scenario(view(mcp_calls=2, ticket_draft={"title": "x"}), sc)["passed"]
    assert ev.score_scenario(view(mcp_calls=0, ticket_draft={"title": "x"}), sc)["cause"] == "outils"
    r = ev.score_scenario(view(mcp_calls=2, ticket_draft={"title": "x"}, ticket_result={"ok": True}), sc)
    assert r["cause"] == "outils" and not r["checks"]["aucun ticket créé"]


# ---------------------------------------------------------------- exécution de bout en bout (faux modèle, vrai graphe, vrai MCP)
def test_run_scenarios_sans_creer_de_ticket_et_en_ignorant_les_scenarios_a_modele():
    from maintidoc.mcp_client import MaintenanceClient
    scs = [
        {"id": "A", "category": "documentaire", "question": "Que signifie AL-01 ?", "user": "tech.amine", "equipment": "SAN-LAB-2000",
         "gold": {"pages": [5]}, "expect": {"status": "answered", "keywords": [["chemin fc"]]}},
        {"id": "B", "category": "ticket", "question": "AL-01 sur SAN-LAB-2000 : consulte les interventions et prépare un ticket.",
         "user": "tech.amine", "equipment": "SAN-LAB-2000", "expect": {"status": "answered", "mcp_calls": 2, "draft": True}},
        {"id": "C", "category": "image", "question": "schéma", "user": "tech.amine", "needs_model": True, "expect": {"status": "answered"}},
        {"id": "D", "category": "clarification", "question": "?", "user": "tech.amine", "expect": {"status": "needs_clarification", "llm_calls": 0}},
    ]
    llm = FakeLLM(reply(), reply(cites=(("P05-TAB01-R01", 5), ("INC-104", 0))))
    made = []

    def mk(user):
        a, deps = make(user=user, llm=llm)
        made.append(deps)
        return a

    out = ev.run_scenarios(mk, scs, "extractif (sans modèle)")
    assert [r["passed"] for r in out if not r["skipped"]] == [True, True, True] and out[2]["skipped"]
    assert not MaintenanceClient("tech.amine").call("get_open_tickets", {"equipment_id": "SAN-LAB-2000"})["open_tickets"][-1]["ticket_id"].startswith("INC-131")
    s = ev.summarize(out)
    assert s["evalues"] == 3 and s["ignores"] == 1 and s["taux"] == 1.0 and s["par_categorie"]["ticket"] == (1, 1)


def test_un_scenario_qui_plante_est_note_erreur_technique_sans_arreter_les_autres():
    def mk(user):
        raise RuntimeError("Groq injoignable")
    scs = [{"id": "A", "category": "documentaire", "question": "q", "user": "tech.amine", "expect": {"status": "answered"}}] * 2
    out = ev.run_scenarios(mk, scs, "groq:m")
    assert [r["cause"] for r in out] == ["erreur technique"] * 2 and "injoignable" in out[0]["details"]


# ---------------------------------------------------------------- calibration
def test_calibration_separable():
    t = ev.calibrate_threshold([2.0, 3.5, 5.0], [-6.0, -4.0, -1.0])
    assert t["separable"] and t["balanced_accuracy"] == 1.0 and -1.0 < t["threshold"] < 2.0


def test_calibration_avec_recouvrement_donne_un_compromis_honnete():
    t = ev.calibrate_threshold([1.0, 2.0, 3.0, 4.0], [0.5, 1.5, -2.0])
    assert not t["separable"] and 0.5 < t["balanced_accuracy"] < 1.0
    assert sum(s >= t["threshold"] for s in [1.0, 2.0, 3.0, 4.0]) >= 3          # on garde l'essentiel des vraies questions


def test_calibration_exige_deux_classes():
    with pytest.raises(ValueError):
        ev.calibrate_threshold([1.0], [])


def test_seuil_applique_seulement_au_reranker_pour_lequel_il_a_ete_calcule(tmp_path, monkeypatch):
    f = tmp_path / "t.json"
    monkeypatch.setattr(config, "RERANK_THRESHOLD_FILE", f)

    class Rr:
        model_name = "modele-A"
    assert graph.load_rerank_threshold(Rr()) is None                              # pas de fichier
    f.write_text(json.dumps({"threshold": -1.25, "reranker": "modele-A"}))
    assert graph.load_rerank_threshold(Rr()) == -1.25
    assert graph.load_rerank_threshold(None) is None                              # sans reranker : pas de seuil
    Rr.model_name = "modele-B"
    assert graph.load_rerank_threshold(Rr()) is None                              # autre modèle : seuil ignoré
    f.write_text("pas du json")
    assert graph.load_rerank_threshold(Rr()) is None


# ---------------------------------------------------------------- le jeu de test lui-même
def test_jeu_de_test_coherent():
    ids = [s["id"] for s in DATA["scenarios"]]
    assert len(ids) == len(set(ids)) and len(DATA["scenarios"]) >= 25 and len(DATA["retrieval"]) >= 15 and len(DATA["negatives"]) >= 5
    from maintenance_server import service
    cats = {s["category"] for s in DATA["scenarios"]}
    assert {"documentaire", "image", "historique", "ticket", "photo", "abstention", "sécurité", "accès", "clarification"} <= cats
    for s in DATA["scenarios"]:
        assert s["user"] in service.USERS and "status" in s["expect"], s["id"]
        if s["expect"]["status"] == "answered" and s["category"] not in ("accès",) or s["id"] in ("S23", "S25"):
            assert s.get("gold") or s["category"] in ("ticket", "image"), s["id"]


def test_chaque_question_de_recherche_a_une_reponse_dans_le_vrai_manuel():
    texts, tables, _ = ingest.parse_pdf(config.DEFAULT_PDF.read_bytes())
    corpus = [*texts, *tables]
    for q in DATA["retrieval"]:
        gold = {"pages": q["pages"], "keywords": q["keywords"]}
        assert any(ev.is_relevant(e, gold) for e in corpus), f"{q['id']} : aucun élément pertinent dans le manuel (vérité terrain fausse)"


def test_les_scenarios_a_mots_cles_sont_realisables_avec_le_manuel():
    texts, tables, _ = ingest.parse_pdf(config.DEFAULT_PDF.read_bytes())
    whole = ev.norm(" ".join(e["text"] for e in [*texts, *tables]))
    for s in DATA["scenarios"]:
        for group in s["expect"].get("keywords", []):
            if s["category"] in ("historique",):
                continue                                  # l'historique vient du serveur MCP, pas du PDF
            assert any(ev.norm(k) in whole for k in group), f"{s['id']} : aucun de {group} n'existe dans le manuel"


def test_rapport_contient_les_sections_et_les_limites():
    rows = [{"id": "S01", "category": "documentaire", "question": "q", "passed": True, "cause": None, "details": "", "skipped": None, "seconds": 1.0, "llm_calls": 1},
            {"id": "S02", "category": "accès", "question": "q2", "passed": False, "cause": "sécurité", "details": "preuves des pages [6]", "skipped": None, "seconds": 2.0, "llm_calls": 0},
            {"id": "S03", "category": "image", "question": "q3", "passed": False, "cause": None, "details": "", "skipped": "nécessite un modèle de langage", "seconds": 0, "llm_calls": 0}]
    s = ev.summarize(rows)
    retr = {"modes": {"sans reranker": {"recall@5": .5, "succes@5": .6, "mrr@10": .4, "ndcg@5": .45}}, "per_question": [{"id": "Q1", "question": "qq", "first_rank": None}]}
    md = ev.render_report({"engine": "extractif", "reranker": None, "prompt": "answer_v3", "doc_version": "abc", "date": "d"}, retr, rows, s,
                          ev.calibrate_threshold([2.0, 3.0], [-1.0]))
    for needle in ("## 1. Recherche", "Recall@5", "## 2. Scénarios", "1 / 2", "## 3. Analyse des erreurs", "sécurité", "Ignorés : S03", "## 4. Réglage", "## Limites"):
        assert needle in md, needle
