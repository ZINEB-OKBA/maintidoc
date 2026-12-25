import json

from maintidoc import generation as g

EV = [{"id": "P05-TAB01-R01", "page": 5, "type": "ligne_tableau", "content": "[4. Voyants] Code: AL-01 | Etat: Orange | Signification: Chemin FC degrade"},
      {"id": "P05-TEXT", "page": 5, "type": "texte", "content": "Texte de la page 5 " * 40},
      {"id": "P03-IMG01", "page": 3, "type": "image", "content": "Image originale."},
      {"id": "INC-104", "page": 0, "type": "historique_mcp", "content": "INC-104 | 2026-09-18 | Fabric A | Perte temporaire de chemin HBA1"}]


class FakeError(Exception):
    def __init__(self, status_code, text="x"):
        super().__init__(text)
        self.status_code = status_code


def test_messages_d_erreur_explicites():
    assert "Quota" in g.explain_model_error(FakeError(402), "m")
    assert "retiré" in g.explain_model_error(FakeError(410, "retired"), "m")
    assert "ollama signin" in g.explain_model_error(FakeError(401), "m")
    assert "ollama pull" in g.explain_model_error(FakeError(404), "m")
    assert "ne répond pas" in g.explain_model_error(ConnectionError("Failed to connect to Ollama"), "m")


def test_call_vlm_transforme_l_erreur_en_ModelError(monkeypatch):
    import sys, types

    class Boom:
        def __init__(self, **k): pass
        def chat(self, **k): raise FakeError(402)
    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(Client=Boom))
    try:
        g.call_vlm("q", EV, [], "glm-5.3-flash:cloud")
        assert False, "aurait dû lever ModelError"
    except g.ModelError as e:
        assert "Quota" in str(e) and "glm-5.3-flash:cloud" in str(e)


def test_mode_extractif_cite_des_preuves_valides():
    raw = g.extractive_answer("Que signifie AL-01 ?", EV)
    ans = g.parse_answer(raw, EV)
    assert ans["status"] == "answered" and "extractif" in ans["answer"].lower()
    assert all(ok for _, ok in g.validate_citations(ans, EV))
    assert {c["id"] for c in ans["citations"]} == {"P05-TAB01-R01", "INC-104"}   # la ligne AL-01, jamais la page entière ni l'image
    assert any("images ne sont pas analysées" in u for u in ans["uncertainties"])


def test_mode_extractif_sans_preuve_s_abstient():
    ans = g.parse_answer(g.extractive_answer("q", [EV[2]]), EV)
    assert ans["status"] == "insufficient_evidence" and ans["citations"] == []


# ---------------------------------------------------------------- extractif : ligne précise, photo
EV_REAL = [  # ordre réellement observé dans l'interface : page entière, tableau entier, puis lignes
    {"id": "P05-TEXT", "page": 5, "type": "texte", "content": "4. Voyants ... AL-01 Orange ... AL-02 Orange ... AL-03 Rouge"},
    {"id": "P05-TAB01", "page": 5, "type": "tableau", "content": "Code: AL-01 | ... Code: AL-02 | ... Code: AL-03 | ..."},
    {"id": "P05-TAB01-R01", "page": 5, "type": "ligne_tableau", "content": "Code: AL-01 | Etat: Orange | Chemin FC degrade | Verifier DIAG-FC-01 et FIG-02"},
    {"id": "P05-TAB01-R03", "page": 5, "type": "ligne_tableau", "content": "Code: AL-03 | Etat: Rouge | Volume indisponible"},
    {"id": "P01-IMG01", "page": 1, "type": "image", "content": "Image originale."},
]


def test_extractif_prefere_la_ligne_du_code_demande():
    q = "Que signifie le voyant orange AL-01 sur le SAN-LAB 2000 ?"
    ans = g.parse_answer(g.extractive_answer(q, EV_REAL), EV_REAL)
    assert [c["id"] for c in ans["citations"]] == ["P05-TAB01-R01"]          # pas la page, pas la ligne AL-03
    assert "AL-03" not in ans["answer"]


def test_extractif_sans_identifiant_prefere_les_lignes_aux_pages():
    ans = g.parse_answer(g.extractive_answer("Que signifie ce voyant ?", EV_REAL), EV_REAL)
    assert ans["citations"][0]["id"] == "P05-TAB01-R01"


def test_extractif_signale_la_photo_non_analysee():
    raw = g.extractive_answer("AL-01 ?", EV_REAL, photo=True)
    assert any("non analysée" in u for u in g.parse_answer(raw, EV_REAL)["uncertainties"])
    ev = EV_REAL + [{"id": g.PHOTO_ID, "page": 0, "type": "photo_utilisateur", "content": "photo"}]
    assert g.PHOTO_ID not in raw and g.PHOTO_ID not in [c["id"] for c in g.parse_answer(g.extractive_answer("AL-01 ?", ev), ev)["citations"]]


def test_call_vlm_extractif_ne_touche_ni_ollama_ni_groq(monkeypatch):
    monkeypatch.setattr(g, "_http_post", lambda *a, **k: (_ for _ in ()).throw(AssertionError("réseau !")))
    raw = g.call_vlm("AL-01 ?", EV_REAL, [], g.EXTRACTIVE_MODEL)
    assert g.parse_answer(raw, EV_REAL)["status"] == "answered"


def test_parse_json_retire_le_raisonnement():
    assert g.parse_json('<think>je réfléchis {pas du json}</think>\n{"status":"answered","answer":"x"}')["answer"] == "x"


# ---------------------------------------------------------------- Groq (réseau simulé)
import io  # noqa: E402
import types  # noqa: E402

from PIL import Image  # noqa: E402

KEY = "gsk_CLE-SECRETE-DE-TEST-123"


def png(color=(200, 120, 20), size=(300, 200)):
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "PNG")
    return b.getvalue()


class FakeGroq:
    """Remplace g._http_post : enregistre les requêtes, rejoue des réponses."""
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def __call__(self, url, headers, payload, timeout):
        import copy
        self.requests.append({"url": url, "headers": dict(headers), "payload": copy.deepcopy(payload)})   # copie : l'appelant modifie le dict ensuite
        status, body = self.responses.pop(0) if self.responses else (200, GOOD)
        text = body if isinstance(body, str) else json.dumps(body)
        return types.SimpleNamespace(status_code=status, text=text, json=lambda: json.loads(text))


GOOD = {"choices": [{"message": {"content": json.dumps({"status": "answered", "answer": "AL-01 : chemin FC dégradé.",
                                                        "citations": [{"id": "P05-TAB01-R01", "page": 5}],
                                                        "uncertainties": [], "clarification_question": None})}}]}


def groq(monkeypatch, *responses, key=KEY):
    fake = FakeGroq(*responses)
    monkeypatch.setattr(g, "_http_post", fake)
    if key:
        monkeypatch.setenv("GROQ_API_KEY", key)
    else:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return fake


def test_groq_requete_bien_formee(monkeypatch):
    fake = groq(monkeypatch)
    imgs = [{"id": g.PHOTO_ID, "bytes": png()}, {"id": "P05-IMG01", "bytes": png((0, 0, 200))}]
    raw = g.call_vlm("Que signifie AL-01 ?", EV_REAL, imgs, "groq:qwen/qwen3.8-27b")
    assert g.parse_answer(raw, EV_REAL)["status"] == "answered"
    req = fake.requests[0]
    assert req["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert req["headers"]["Authorization"] == f"Bearer {KEY}"
    p = req["payload"]
    assert p["model"] == "qwen/qwen3.8-27b"                                  # préfixe « groq: » retiré
    assert p["response_format"] == {"type": "json_object"} and p["reasoning_effort"] == "none" and p["temperature"] == 0
    user = p["messages"][-1]["content"]
    assert user[0]["type"] == "text" and [x["type"] for x in user[1:]] == ["image_url", "image_url"]
    assert all(x["image_url"]["url"].startswith("data:image/jpeg;base64,") for x in user[1:])
    assert KEY not in json.dumps(p)                                           # la clé n'est jamais dans le contenu envoyé


def test_groq_limite_a_trois_images(monkeypatch):
    fake = groq(monkeypatch)
    g.call_vlm("q", EV_REAL, [{"id": f"I{i}", "bytes": png()} for i in range(5)], "groq:m")
    assert sum(x["type"] == "image_url" for x in fake.requests[0]["payload"]["messages"][-1]["content"]) == 3


def test_groq_sans_cle_ne_fait_aucun_appel(monkeypatch):
    fake = groq(monkeypatch, key=None)
    try:
        g.call_vlm("q", EV_REAL, [], "groq:m")
        assert False
    except g.ModelError as e:
        assert "GROQ_API_KEY" in str(e)
    assert fake.requests == []


def test_groq_erreurs_expliquees_sans_fuite_de_cle(monkeypatch):
    cases = [(401, "Clé API Groq refusée"), (429, "Limite de débit"), (413, "trop volumineuse"),
             (400, "introuvable ou retiré"), (404, "introuvable ou retiré"), (503, "indisponible"),
             (422, "Groq a refusé la requête")]
    for status, expected in cases:
        body = {"error": {"message": f"model_decommissioned {KEY}" if status == 400 else f"erreur {KEY}"}}
        groq(monkeypatch, (status, body))
        try:
            g.call_vlm("q", EV_REAL, [], "groq:m")
            assert False, status
        except g.ModelError as e:
            assert expected in str(e), (status, str(e))
            assert KEY not in str(e)


def test_groq_repli_si_reasoning_effort_refuse(monkeypatch):
    fake = groq(monkeypatch, (400, {"error": {"message": "reasoning_effort not supported"}}), (200, GOOD))
    g.call_vlm("q", EV_REAL, [], "groq:m")
    assert "reasoning_effort" in fake.requests[0]["payload"]
    second = fake.requests[1]["payload"]
    assert "reasoning_effort" not in second and second["reasoning_format"] == "hidden"


def test_groq_deux_tentatives_budget_double(monkeypatch):
    bad = {"choices": [{"message": {"content": "pas du json"}}]}
    fake = groq(monkeypatch, (200, bad), (200, GOOD))
    stats = {}
    raw = g.call_vlm("q", EV_REAL, [], "groq:m", num_predict=900, stats=stats)
    assert g.parse_answer(raw, EV_REAL)["status"] == "answered" and stats["calls"] == 2
    assert [r["payload"]["max_completion_tokens"] for r in fake.requests] == [900, 1800]


def test_groq_reseau_coupe(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setattr(g, "_http_post", lambda *a, **k: (_ for _ in ()).throw(ConnectionError(f"boom {KEY}")))
    try:
        g.call_vlm("q", EV_REAL, [], "groq:m")
        assert False
    except g.ModelError as e:
        assert "injoignable" in str(e) and KEY not in str(e)


def test_groq_la_cle_n_est_pas_transmise_au_serveur_mcp(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    from maintidoc.mcp_client import MaintenanceClient
    assert "GROQ_API_KEY" not in MaintenanceClient("tech.amine")._params().env
