"""Client Telegram de MaintiDoc (long polling, aucune adresse publique nécessaire).

Variables : TELEGRAM_BOT_TOKEN (créé avec @BotFather) et TELEGRAM_USERS="123456789:tech.amine,987654321:resp.salma".
Seules les discussions PRIVÉES listées sont autorisées ; la création d'un ticket passe par un bouton d'approbation.
Lancer :  python telegram_bot.py
"""
from __future__ import annotations

import os
import sys
import time
import uuid

import httpx

from maintenance_server import service
from maintidoc import audit, config, generation, graph, ingest, monitoring, photo, vectorstore

EQUIPMENTS = [e[0] for e in service.EQUIPMENT]
HELP = ("MaintiDoc (prototype, données fictives).\nÉcris ta question, ou envoie une photo avec le code d'alarme en légende.\n"
        "/eq SAN-LAB-2000 : choisir l'équipement\n/help : cette aide")


def parse_users(raw: str) -> dict[int, str]:
    out = {}
    for item in (raw or "").split(","):
        chat, _, user = item.strip().partition(":")
        if chat.isdigit() and user.strip() in service.USERS:
            out[int(chat)] = user.strip()
    return out


class TelegramApi:
    def __init__(self, token: str):
        self.token = token
        self.base = f"https://api.telegram.org/bot{token}"

    def call(self, method: str, **params):
        try:
            data = httpx.post(f"{self.base}/{method}", json=params, timeout=45).json()
        except Exception as ex:                       # l'URL contient le jeton : ne jamais afficher l'exception brute
            raise RuntimeError(f"Telegram injoignable ({type(ex).__name__})") from None
        if not data.get("ok"):
            raise RuntimeError(f"Telegram {method} : {data.get('description')}")
        return data["result"]

    def download(self, file_id: str) -> bytes:
        path = self.call("getFile", file_id=file_id)["file_path"]
        try:
            r = httpx.get(f"https://api.telegram.org/file/bot{self.token}/{path}", timeout=60)
            r.raise_for_status()
        except Exception as ex:
            raise RuntimeError(f"Téléchargement impossible ({type(ex).__name__})") from None
        return r.content


def format_view(v: dict) -> str:
    ans = v.get("answer") or {}
    parts = [ans.get("answer") or v.get("message") or "Pas de réponse."]
    if ans.get("clarification_question"):
        parts.append("❓ " + ans["clarification_question"])
    if ans.get("citations"):
        parts.append("Sources : " + ", ".join(
            f"{c['id']} ({'historique' if c.get('page') == 0 else 'page ' + str(c.get('page'))})" for c in ans["citations"]))
    parts += ["⚠️ " + u for u in ans.get("uncertainties") or []]
    return "\n\n".join(parts)


class Bot:
    def __init__(self, api, users: dict[int, str], make_assistant):
        self.api, self.users, self.make_assistant = api, users, make_assistant
        self.equipment: dict[int, str] = {}
        self.pending: dict[int, tuple] = {}            # chat -> (assistant, discussion, empreinte du brouillon)

    def send(self, chat: int, text: str, buttons: list | None = None):
        chunks = [text[i:i + 4000] for i in range(0, len(text), 4000)] or ["(vide)"]
        for n, chunk in enumerate(chunks, 1):
            extra = {"reply_markup": {"inline_keyboard": [buttons]}} if buttons and n == len(chunks) else {}
            self.api.call("sendMessage", chat_id=chat, text=chunk, **extra)

    def handle(self, update: dict):
        if "callback_query" in update:
            return self.on_button(update["callback_query"])
        msg = update.get("message") or {}
        chat = (msg.get("chat") or {}).get("id")
        if chat is None or msg["chat"].get("type") != "private":
            return
        user = self.users.get(chat)
        if not user:
            return self.send(chat, f"Accès non autorisé. Ton identifiant Telegram : {chat}. "
                                   "Demande à l'administrateur de l'ajouter à TELEGRAM_USERS.")
        text = (msg.get("text") or msg.get("caption") or "").strip()
        if text.startswith("/"):
            cmd, _, arg = text.partition(" ")
            if cmd == "/eq" and arg.strip().upper() in EQUIPMENTS:
                self.equipment[chat] = arg.strip().upper()
                return self.send(chat, f"Équipement : {self.equipment[chat]}")
            return self.send(chat, HELP)
        image = None
        if msg.get("photo"):
            try:
                image = photo.prepare_photo(self.api.download(msg["photo"][-1]["file_id"]))
            except (ValueError, RuntimeError) as ex:
                return self.send(chat, f"Photo refusée : {ex}")
        if not text and not image:
            return self.send(chat, HELP)
        self.pending.pop(chat, None)
        self.send(chat, "Analyse en cours…")
        assistant, tid = self.make_assistant(user), uuid.uuid4().hex
        view = assistant.ask(tid, text, "", self.equipment.get(chat, EQUIPMENTS[0]), image)
        self.reply(chat, assistant, tid, view)

    def reply(self, chat, assistant, tid, view):
        self.send(chat, format_view(view))
        p = view.get("pending_approval")
        if not p:
            return
        d, cid = p["draft"], p["content_id"]
        self.pending[chat] = (assistant, tid, cid)
        self.send(chat, f"📝 Brouillon de ticket (approbation requise)\n{d['title']}\n\n{d['description']}",
                  [{"text": "✅ Approuver", "callback_data": f"ok:{cid}"}, {"text": "🚫 Refuser", "callback_data": f"no:{cid}"}])

    def on_button(self, cb: dict):
        self.api.call("answerCallbackQuery", callback_query_id=cb["id"])
        chat = ((cb.get("message") or {}).get("chat") or {}).get("id")
        user = self.users.get((cb.get("from") or {}).get("id"))
        if chat is None or not user or cb["from"]["id"] != chat:
            return
        action, _, cid = (cb.get("data") or "").partition(":")
        entry = self.pending.get(chat)
        if not entry or entry[2] != cid or action not in ("ok", "no"):
            return self.send(chat, "Ce brouillon n'est plus valide : relance ta demande.")
        assistant, tid, _ = self.pending.pop(chat)     # un seul usage : un double clic ne fait rien
        view = assistant.decide(tid, {"action": "approve" if action == "ok" else "reject", "content_id": cid})
        r = view.get("ticket_result")
        if r and r.get("ok"):
            self.send(chat, f"🎫 Ticket {r['ticket']['ticket_id']}" + (" (déjà existant)" if r.get("duplicate") else " créé"))
        elif r:
            self.send(chat, f"🔒 Refus du serveur : {r.get('message') or r.get('error')}")
        else:
            self.send(chat, "🚫 Refusé : aucun ticket créé." if action == "no" else format_view(view))

    def run(self):
        offset = 0
        while True:
            try:
                for update in self.api.call("getUpdates", offset=offset, timeout=30,
                                            allowed_updates=["message", "callback_query"]):
                    offset = update["update_id"] + 1
                    try:
                        self.handle(update)
                    except Exception as ex:
                        print(f"Erreur de traitement : {type(ex).__name__}")
                        chat = ((update.get("message") or {}).get("chat") or {}).get("id")
                        if chat in self.users:
                            self.send(chat, "⚠️ Erreur pendant le traitement. Réessaie.")
            except RuntimeError as ex:
                print(ex)
                time.sleep(5)


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        sys.exit("TELEGRAM_BOT_TOKEN manquant (créer le bot avec @BotFather).")
    users = parse_users(os.environ.get("TELEGRAM_USERS", ""))
    os.environ.setdefault("MAINTIDOC_CHANNEL", "telegram")
    engine = os.environ.get("MAINTIDOC_ENGINE") or (
        generation.GROQ_PREFIX + generation.DEFAULT_GROQ_MODEL if os.environ.get("GROQ_API_KEY") else generation.EXTRACTIVE_MODEL)

    from langgraph.checkpoint.memory import InMemorySaver

    from maintidoc.reranker import Reranker

    texts, tables, images = ingest.parse_pdf(config.DEFAULT_PDF.read_bytes())
    # Index séparé : le mode local de Qdrant verrouille son dossier, le bot peut ainsi tourner avec Streamlit.
    client = vectorstore.get_client(config.DATA_DIR / "qdrant_bot")
    vectorstore.index_records(client, texts, tables, images)
    reranker, saver = Reranker(config.DEFAULT_RERANKER), InMemorySaver()

    def make_assistant(user):
        deps = graph.build_deps(user, client, reranker, engine, doc_version=texts[0]["doc_version"])
        return graph.Assistant(deps, checkpointer=saver)

    port = monitoring.start_server(9101)
    print(f"Bot démarré | moteur : {engine} | {len(users)} utilisateur(s) autorisé(s) | métriques : {port}")
    audit.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    Bot(TelegramApi(token), users, make_assistant).run()


if __name__ == "__main__":
    main()
