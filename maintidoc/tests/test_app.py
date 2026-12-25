"""Parcours complet dans l'interface Streamlit (AppTest) : faux modèles, VRAI serveur MCP par stdio."""
import hashlib
import json
import re

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from maintidoc import config, generation, vectorstore

APP = str(config.ROOT / "app.py")
REAL_CALL_VLM = generation.call_vlm        # la fixture le remplace par un faux ; certains tests ont besoin du vrai
Q = "Que signifie le voyant orange AL-01 sur le SAN-LAB 2000 ? Consulte les dernières interventions et prépare un ticket si nécessaire."


def _bow(text, dim):
    v = np.zeros(dim, dtype="float32")
    for w in re.findall(r"[a-z0-9\-]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
    n = np.linalg.norm(v)
    return v / n if n else v


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "QDRANT_PATH", tmp_path / "data" / "qdrant")
    monkeypatch.setattr(config, "IMAGES_DIR", tmp_path / "data" / "images")
    rng = np.random.default_rng(0)
    monkeypatch.setattr(vectorstore, "embed_texts", lambda ts, kind="passage": np.stack([_bow(t, config.TEXT_DIM) for t in ts]))
    monkeypatch.setattr(vectorstore, "embed_images", lambda b: rng.normal(size=(len(b), config.IMAGE_DIM)).astype("float32"))
    monkeypatch.setattr(vectorstore, "embed_image_query", lambda q: rng.normal(size=(1, config.IMAGE_DIM)).astype("float32"))

    def fake_vlm(question, evidence, images, model, num_ctx=4096, num_predict=900, host=None, max_attempts=2, stats=None):
        if stats is not None:
            stats["calls"] = 1
        cites = [{"id": e["id"], "page": e["page"]} for e in evidence if e["type"] != "image"][:2]
        return json.dumps({"status": "answered", "answer": "AL-01 correspond à un chemin FC dégradé (réponse de test).",
                           "citations": cites, "uncertainties": [], "clarification_question": None})
    monkeypatch.setattr(generation, "call_vlm", fake_vlm)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    yield at
    st.cache_resource.clear()


def click(at, label_start):
    btn = next(b for b in at.button if b.label.startswith(label_start))
    btn.click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def pick(at, label, value):
    next(b for b in at.sidebar.selectbox if b.label == label).select(value)


OLLAMA = "Ollama (local ou cloud)"
GROQ = "Groq (API)"
EXTRACTIF = "Mode extractif (sans modèle)"


def launch(at, user="tech.amine", question=Q, provider=OLLAMA):
    at.sidebar.selectbox[0].select(user)
    pick(at, "Moteur de réponse", provider)
    next(c for c in at.sidebar.checkbox if c.label.startswith("Activer le reranker")).set_value(False)  # aucun modèle à télécharger
    at.text_area(key="agent_q").set_value(question)
    at.run()
    click(at, "Lancer")


def texts(at):
    return " ".join([m.value for m in at.markdown] + [h.value for h in at.subheader] + [c.value for c in at.caption]
                    + [s.value for s in at.success] + [w.value for w in at.warning]
                    + [e.value for e in at.error] + [i.value for i in at.info])


def test_parcours_nominal_creation_apres_approbation(ui):
    assert any("indexé" in s.value.lower() or "à jour" in s.value.lower() for s in ui.sidebar.success)
    launch(ui)
    t = texts(ui)
    assert "Réponse sourcée" in t and "approbation requise" in t.lower()
    assert any(b.label.startswith("✅ Approuver") for b in ui.button)
    assert not any("INC-131" in s.value for s in ui.success)          # rien n'est créé avant le clic
    click(ui, "✅ Approuver")
    assert any("INC-131" in s.value for s in ui.success)
    assert not any(b.label.startswith("✅ Approuver") for b in ui.button)   # plus de bouton : pas de double création


def test_modification_bloque_l_approbation_jusqu_a_l_enregistrement(ui):
    launch(ui)
    title = next(t for t in ui.text_input if t.key and t.key.startswith("title_"))   # champ « Titre » du brouillon
    title.set_value("Titre modifié par le technicien")
    ui.run()
    approve = next(b for b in ui.button if b.label.startswith("✅ Approuver"))
    assert approve.disabled is True                                   # contenu modifié : approbation impossible
    click(ui, "💾")
    approve = next(b for b in ui.button if b.label.startswith("✅ Approuver"))
    assert approve.disabled is False                                  # nouveau contenu : nouvelle approbation possible
    click(ui, "✅ Approuver")
    assert any("Titre modifié par le technicien" in s.value for s in ui.success)


def test_refus_ne_cree_aucun_ticket(ui):
    launch(ui)
    click(ui, "🚫 Refuser")
    assert "aucun ticket créé" in texts(ui) and not any("INC-131" in s.value for s in ui.success)


def test_role_lecteur_refuse_par_le_serveur(ui):
    launch(ui, user="lecteur.youssef")
    click(ui, "✅ Approuver")
    assert any("Refus du serveur MCP" in e.value for e in ui.error)


def test_demande_documentaire_simple_sans_ticket(ui):
    launch(ui, question="Que signifie le voyant orange AL-01 ?")
    assert "Réponse sourcée" in texts(ui) and not any(b.label.startswith("✅ Approuver") for b in ui.button)


def test_mode_extractif_depuis_l_interface_sans_appeler_le_modele(ui, monkeypatch):
    appels = []
    monkeypatch.setattr(generation, "call_vlm", lambda *a, **k: appels.append(1) or "{}")
    launch(ui, provider=EXTRACTIF)
    t = texts(ui)
    assert "Réponse sourcée" in t and "extractif" in t.lower() and appels == []
    click(ui, "✅ Approuver")
    assert any("INC-131" in s.value for s in ui.success)


# ---------------------------------------------------------------- Groq et photo depuis l'interface
from PIL import Image  # noqa: E402


def panel_png():
    b = __import__("io").BytesIO()
    Image.new("RGB", (400, 300), (230, 120, 20)).save(b, "PNG")
    return b.getvalue()


class FakeUpload:
    def __init__(self, data, name="panneau.png"):
        self._d, self.name, self.type = data, name, "image/png"

    def getvalue(self):
        return self._d


def give_photo(monkeypatch, data):
    monkeypatch.setattr(st, "file_uploader", lambda label, *a, **k: FakeUpload(data) if "Photo" in label else None)
    monkeypatch.setattr(st, "camera_input", lambda *a, **k: None)


def test_groq_depuis_l_interface_la_cle_ne_s_affiche_pas(ui, monkeypatch):
    import types
    secret = "gsk_CLE-SECRETE-UI"
    sent = []

    def fake_post(url, headers, payload, timeout):
        sent.append((headers["Authorization"], payload["model"]))
        user_text = payload["messages"][-1]["content"]
        user_text = user_text if isinstance(user_text, str) else user_text[0]["text"]
        ids = [a["id"] for a in json.loads(user_text.split("IDs autorisés : ")[1].split("\n")[0]) if a["type"] != "image"][:2]
        body = json.dumps({"choices": [{"message": {"content": json.dumps({
            "status": "answered", "answer": "Réponse Groq simulée.", "citations": [{"id": i, "page": 5 if i.startswith("P05") else 0} for i in ids],
            "uncertainties": [], "clarification_question": None})}}]})
        return types.SimpleNamespace(status_code=200, text=body, json=lambda: json.loads(body))
    monkeypatch.setattr(generation, "call_vlm", REAL_CALL_VLM)
    monkeypatch.setattr(generation, "_http_post", fake_post)
    monkeypatch.setenv("GROQ_API_KEY", secret)
    ui.run()
    launch(ui, provider=GROQ)
    assert sent and sent[0] == (f"Bearer {secret}", "qwen/qwen3.8-27b")
    assert "Réponse Groq simulée." in texts(ui) and secret not in texts(ui)
    assert not any(secret in str(getattr(w, "value", "")) for w in ui.sidebar.text_input)   # champ mot de passe vide


def test_groq_sans_cle_message_clair_et_pas_de_plantage(ui, monkeypatch):
    monkeypatch.setattr(generation, "call_vlm", REAL_CALL_VLM)
    launch(ui, provider=GROQ)
    assert any("Aucune clé" in w.value for w in ui.sidebar.warning)
    assert "GROQ_API_KEY" in texts(ui) and "Erreur" in texts(ui)


def test_photo_sans_code_clarification_depuis_l_interface(ui, monkeypatch):
    give_photo(monkeypatch, panel_png())
    launch(ui, provider=EXTRACTIF, question="Le voyant orange est allumé : quelle est la cause ?")
    t = texts(ui)
    assert "Clarification demandée" in t and "code d'alarme" in t
    assert not any(b.label.startswith("✅ Approuver") for b in ui.button)


def test_photo_avec_code_reponse_et_note_non_analysee(ui, monkeypatch):
    give_photo(monkeypatch, panel_png())
    launch(ui, provider=EXTRACTIF, question="La baie affiche AL-01 en orange. Que signifie-t-il ?")
    t = texts(ui)
    assert "Réponse sourcée" in t and "non analysée" in t and "recherche visuelle par photo" in t


def test_photo_invalide_bloque_le_lancement(ui, monkeypatch):
    give_photo(monkeypatch, b"ceci n'est pas une image")
    ui.run()
    assert any("illisible" in e.value for e in ui.error)
    assert next(b for b in ui.button if b.label.startswith("Lancer")).disabled is True


# ---------------------------------------------------------------- étape 5 : connexion, rôles, journal
@pytest.fixture
def ui_auth(ui, monkeypatch):
    """Même application, avec l'authentification ACTIVE (le défaut en production)."""
    monkeypatch.setenv("MAINTIDOC_AUTH", "on")          # app.py relit la variable à chaque exécution du script
    ui.run()
    assert not ui.exception, [e.value for e in ui.exception]
    return ui


def login(at, user, password):
    next(b for b in at.sidebar.selectbox if b.label == "Compte (fictif)").select(user)
    next(t for t in at.sidebar.text_input if t.label == "Mot de passe").set_value(password)
    next(b for b in at.sidebar.button if b.label == "Se connecter").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_sans_connexion_rien_n_est_accessible(ui_auth):
    assert any(t.label == "Mot de passe" for t in ui_auth.sidebar.text_input)
    assert not ui_auth.tabs and not any(b.label.startswith("Lancer") for b in ui_auth.button)


def test_connexion_refusee_puis_verrouillage_puis_journal(ui_auth):
    from maintidoc import audit
    for _ in range(4):
        login(ui_auth, "tech.amine", "faux")
        assert any("Identifiants incorrects" in e.value for e in ui_auth.sidebar.error)
    login(ui_auth, "tech.amine", "faux")
    assert any("verrouillé" in e.value for e in ui_auth.sidebar.error)
    login(ui_auth, "tech.amine", "demo-amine-2026")                       # même le bon mot de passe est refusé
    assert not any("Connecté" in s.value for s in ui_auth.sidebar.success)
    events = [r["event"] for r in audit.recent(20)]
    assert events.count("login_fail") == 4 and "lockout" in events
    assert "faux" not in str(audit.recent(20))                            # le mot de passe n'est jamais journalisé


def test_connexion_reussie_puis_deconnexion(ui_auth):
    from maintidoc import audit
    login(ui_auth, "resp.salma", "demo-salma-2026")
    assert any("Connecté : resp.salma" in s.value for s in ui_auth.sidebar.success)
    assert any("Journal d'audit" in e.label for e in ui_auth.sidebar.expander)       # visible pour le responsable seulement
    assert audit.recent(1)[0]["event"] == "login_ok"
    next(b for b in ui_auth.sidebar.button if b.label == "Se déconnecter").click()
    ui_auth.run()
    assert any(t.label == "Mot de passe" for t in ui_auth.sidebar.text_input) and audit.recent(1)[0]["event"] == "logout"


def test_le_technicien_ne_voit_pas_le_journal_d_audit(ui_auth):
    login(ui_auth, "tech.amine", "demo-amine-2026")
    assert not any("Journal d'audit" in e.label for e in ui_auth.sidebar.expander)


def _evidence_ids(at):
    return set(re.findall(r"\*\*(P\d\d-[A-Z0-9-]+) — page", " ".join(m.value for m in at.markdown)))


def _run_question(at, question, provider=EXTRACTIF):
    pick(at, "Moteur de réponse", provider)
    next(c for c in at.sidebar.checkbox if c.label.startswith("Activer le reranker")).set_value(False)
    at.text_area(key="agent_q").set_value(question)
    at.run()
    click(at, "Lancer")


def test_lecteur_ne_recoit_aucun_extrait_de_la_procedure_de_ticket(ui_auth):
    login(ui_auth, "lecteur.youssef", "demo-youssef-2026")
    _run_question(ui_auth, "Que faut-il verifier avant un ticket ? Procedure PROC-SAN-01 et approbation")
    ids = _evidence_ids(ui_auth)
    assert not any(i.startswith(("P06", "P07")) for i in ids), ids          # sections 5 et 6 : interne


def test_technicien_recoit_la_procedure_de_ticket(ui_auth):
    login(ui_auth, "tech.amine", "demo-amine-2026")
    _run_question(ui_auth, "Que faut-il verifier avant un ticket ? Procedure PROC-SAN-01 et approbation")
    assert any(i.startswith("P06") for i in _evidence_ids(ui_auth))


def test_onglet_recherche_filtre_aussi_par_role(ui_auth):
    login(ui_auth, "lecteur.youssef", "demo-youssef-2026")
    next(c for c in ui_auth.sidebar.checkbox if c.label.startswith("Activer le reranker")).set_value(False)
    ui_auth.text_area(key="search_q").set_value("PROC-SAN-01 approbation du ticket")
    ui_auth.run()
    click(ui_auth, "Rechercher")
    kept = next(df.value for df in ui_auth.dataframe if "rrf" in df.value.columns)     # tableau « Pages retenues »
    assert len(kept) and not set(kept["page"]) & {6, 7}
    ids = {m for m in re.findall(r"\*\*(P\d\d-[A-Z0-9-]+) — page", " ".join(m.value for m in ui_auth.markdown))}
    assert ids and not any(i.startswith(("P06", "P07")) for i in ids)
