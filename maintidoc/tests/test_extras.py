"""MLflow, Prometheus, bot Telegram (faux Telegram, vrai workflow et vrai serveur MCP)."""
from prometheus_client import REGISTRY

from maintenance_server import service
from maintidoc import monitoring, tracking
from telegram_bot import Bot, parse_users
from tests.helpers import FakeLLM, make, reply

QUESTION = "Que signifie AL-01 sur le SAN-LAB 2000 ? Prépare un ticket."


class FakeApi:
    def __init__(self):
        self.sent = []

    def call(self, method, **p):
        if method == "sendMessage":
            self.sent.append(p)
        return {}


def message(chat, text):
    return {"message": {"chat": {"id": chat, "type": "private"}, "text": text}}


def click(chat, data, sender=None):
    return {"callback_query": {"id": "1", "data": data, "from": {"id": sender or chat}, "message": {"chat": {"id": chat}}}}


def new_bot():
    api = FakeApi()
    return api, Bot(api, {1: "tech.amine"}, lambda user: make(user)[0])


def test_utilisateurs_telegram_valides_seulement():
    assert parse_users("1:tech.amine, 2:inconnu, abc:resp.salma") == {1: "tech.amine"}


def test_chat_inconnu_refuse():
    api, bot = new_bot()
    bot.handle(message(99, QUESTION))
    assert "non autorisé" in api.sent[-1]["text"] and not bot.pending


def test_ticket_seulement_apres_clic_et_une_seule_fois():
    api, bot = new_bot()
    bot.handle(message(1, QUESTION))
    buttons = api.sent[-1]["reply_markup"]["inline_keyboard"][0]
    count = lambda: service.connect().execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    before = count()
    bot.handle(click(1, buttons[0]["callback_data"], sender=99))     # autre personne : ignorée
    assert count() == before
    bot.handle(click(1, buttons[0]["callback_data"]))
    bot.handle(click(1, buttons[0]["callback_data"]))
    assert count() == before + 1 and "plus valide" in api.sent[-1]["text"]


def test_refus_ne_cree_rien():
    api, bot = new_bot()
    bot.handle(message(1, QUESTION))
    bot.handle(click(1, api.sent[-1]["reply_markup"]["inline_keyboard"][0][1]["callback_data"]))
    assert "aucun ticket" in api.sent[-1]["text"]


def test_metriques_enregistrees():
    labels = {"channel": "web", "status": "answered"}
    before = REGISTRY.get_sample_value("maintidoc_requests_total", labels) or 0
    make()[0].ask("m1", "Que signifie AL-01 ?")
    assert REGISTRY.get_sample_value("maintidoc_requests_total", labels) == before + 1
    assert monitoring.channel() == "web"


def test_refus_du_modele_retire_quand_un_ticket_est_demande():
    llm = FakeLLM(reply(answer="AL-01 signale un chemin FC degrade. Je ne peux pas créer de ticket, mais voici les éléments."))
    view = make(llm=llm)[0].ask("t1", QUESTION)
    assert view["answer"]["answer"] == "AL-01 signale un chemin FC degrade."


def test_mlflow_enregistre_une_evaluation(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    import mlflow
    run_id = tracking.log_evaluation({"engine": "extractif", "date": "d"}, {"modes": {"avec reranker": {"recall@5": 0.5}}},
                                     {"taux": 0.9, "reussis": 9}, [], data_dir=tmp_path)
    m = mlflow.get_run(run_id).data.metrics
    assert m["scenarios.taux"] == 0.9 and m["recherche.avec reranker.recall_at_5"] == 0.5
