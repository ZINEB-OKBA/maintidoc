"""MaintiDoc — étapes 1 à 4 : Qdrant + reranker + workflow LangGraph + outils MCP + validation humaine.
Lancer :  streamlit run app.py"""
from __future__ import annotations

import json
import os
import uuid

import pandas as pd
import streamlit as st

from maintenance_server import service
from maintidoc import audit, auth, config, generation, graph, ingest, monitoring, photo, retrieval, vectorstore

st.set_page_config(page_title="MaintiDoc | SAN", page_icon="🗂️", layout="wide")
st.title("MaintiDoc · Assistant documentaire agentique SAN")
st.caption("Prototype didactique : aucune action sur des équipements. Utilisateurs et tickets FICTIFS. "
           "La création d'un ticket exige une approbation humaine explicite.")


monitoring.start_server()                # métriques Prometheus sur http://127.0.0.1:9100/metrics


@st.cache_resource
def get_client():
    return vectorstore.get_client()      # un seul client par processus (le mode local verrouille le dossier)


@st.cache_resource(show_spinner="Chargement du reranker…")
def get_reranker(model_name: str):
    from maintidoc.reranker import Reranker
    return Reranker(model_name)


@st.cache_resource
def get_saver():
    from langgraph.checkpoint.memory import InMemorySaver
    return InMemorySaver()               # mémoire des discussions en cours (nécessaire à l'interruption humaine)


@st.cache_resource
def get_authenticator():
    return auth.Authenticator()          # partagé par toutes les sessions du processus : ouvrir un nouvel onglet ne remet pas le compteur à zéro


AUTH_ON = os.environ.get("MAINTIDOC_AUTH", "on").lower() != "off"      # « off » : tests automatiques seulement


@st.cache_data(show_spinner="Extraction du PDF…")
def load_pdf(data: bytes):
    return ingest.check_pdf(data), ingest.parse_pdf(data)


# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.header("Configuration")
    if AUTH_ON:
        user = st.session_state.get("auth_user")
        if not user:
            st.subheader("🔐 Connexion")
            with st.form("login"):
                account = st.selectbox("Compte (fictif)", list(service.USERS),
                                       format_func=lambda u: f"{u} · {service.USERS[u]['role']}")
                password = st.text_input("Mot de passe", type="password")
                submitted = st.form_submit_button("Se connecter")
            if submitted:
                ok, code = get_authenticator().check(account, password)
                if ok:
                    audit.log(account, "login_ok")
                    st.session_state["auth_user"] = account
                    st.rerun()
                audit.log(account, "lockout" if code == "locked" else "login_fail")
                if code == "locked":
                    st.error(f"Trop d'échecs : compte verrouillé {auth.LOCK_SECONDS} s.")
                else:
                    st.error("Identifiants incorrects.")
            st.caption("Comptes et mots de passe de démonstration : voir le README.")
            st.stop()
        st.success(f"Connecté : {user} · {service.USERS[user]['role']}")
        if st.button("Se déconnecter"):
            audit.log(user, "logout")
            for k in ("auth_user", "thread_id", "res"):
                st.session_state.pop(k, None)
            st.rerun()
    else:
        user = st.selectbox("Utilisateur (fictif)", list(service.USERS),
                            format_func=lambda u: f"{u} · {service.USERS[u]['role']}")
    ROLE = service.USERS[user]["role"]
    PROVIDERS = ["Mode extractif (sans modèle)", "Groq (API)", "Ollama (local ou cloud)"]
    provider = st.selectbox("Moteur de réponse", PROVIDERS, index=1 if os.environ.get("GROQ_API_KEY") else 0)
    if provider == PROVIDERS[0]:
        model_name = generation.EXTRACTIVE_MODEL
        st.caption("Mode dégradé : cite les meilleurs extraits du manuel, sans modèle. Les images ne sont pas analysées.")
    elif provider == PROVIDERS[1]:
        groq_model = st.text_input("Modèle Groq (doit accepter les images)", generation.DEFAULT_GROQ_MODEL)
        typed_key = st.text_input("Clé API Groq (optionnelle si GROQ_API_KEY est définie)", type="password")
        if typed_key.strip():
            os.environ["GROQ_API_KEY"] = typed_key.strip()     # mémoire du processus seulement : jamais écrite sur disque
        if os.environ.get("GROQ_API_KEY"):
            st.caption("✅ Clé présente (jamais écrite sur disque, jamais transmise au serveur MCP).")
        else:
            st.warning("Aucune clé : définis GROQ_API_KEY ou saisis-la ci-dessus.")
        st.caption("Envoyés à Groq : extraits du manuel, images du manuel et ta photo (données fictives de démonstration).")
        model_name = generation.GROQ_PREFIX + groq_model.strip()
    else:
        model_name = st.text_input("Modèle Ollama (doit accepter les images)", "qwen3.5:latest").strip()
        st.caption("Modèle local : lent sur CPU et gourmand en RAM. `:cloud` = chez Ollama (ollama signin, quota requis).")
    ctx = st.select_slider("Contexte (tokens)", options=[2048, 4096, 8192], value=4096)
    use_rerank = st.checkbox("Activer le reranker", value=True)
    rr_label = st.selectbox("Reranker", list(config.RERANKERS), disabled=not use_rerank)
    top_pages = st.slider("Pages retenues après fusion", 1, 5, 3)
    max_elements = st.slider("Éléments de preuve (texte/tableau)", 1, 8, 4)
    max_images = st.slider("Images transmises au VLM", 0, 2, 1)
    force = st.button("Réindexer de force")
    if ROLE == "responsable":
        with st.expander("🧾 Journal d'audit (récent)"):
            st.caption("Qui, quoi, quand. Jamais le contenu des questions, des photos ni des tickets.")
            st.dataframe(pd.DataFrame(audit.recent(30)), hide_index=True)

upload = st.file_uploader("Remplacer le manuel (PDF)", type=["pdf"])
if upload is not None:
    pdf_data, pdf_name = upload.getvalue(), upload.name
elif config.DEFAULT_PDF.exists():
    pdf_data, pdf_name = config.DEFAULT_PDF.read_bytes(), config.DEFAULT_PDF.name
else:
    st.warning("Ajoutez un manuel PDF pour commencer."); st.stop()

problems, (texts, tables, images) = load_pdf(pdf_data)
if problems:
    st.error("PDF suspect, indexation bloquée : " + " ; ".join(problems) +
             ". Si Python affiche 'zlib error', le fichier est corrompu : recopiez-le depuis le zip d'origine.")
    st.stop()

client = get_client()
info = vectorstore.index_records(client, texts, tables, images, force=force)
st.sidebar.success("Index Qdrant déjà à jour" if info["skipped"] else f"Indexé : {info['text']} éléments texte, {info['image']} images")
doc_version = texts[0]["doc_version"] if texts else None
n_rows = sum(t["type"] == "ligne_tableau" for t in tables)


def make_assistant(with_reranker: bool) -> graph.Assistant:
    rr = get_reranker(config.RERANKERS[rr_label]) if (use_rerank and with_reranker) else None
    deps = graph.build_deps(user, client, rr, model_name, ctx, doc_version=doc_version,
                            params={"top_pages": top_pages, "max_elements": max_elements, "max_images": max_images})
    return graph.Assistant(deps, checkpointer=get_saver())


STATUS = {"answered": ("✅", "Réponse sourcée"), "needs_clarification": ("❓", "Clarification demandée"),
          "insufficient_evidence": ("⛔", "Abstention : sources insuffisantes"), "budget_exceeded": ("⏱️", "Budget dépassé"),
          "error": ("⚠️", "Erreur"), "ticket_created": ("🎫", "Ticket créé après approbation"),
          "ticket_duplicate": ("🎫", "Ticket déjà existant : aucun doublon créé"),
          "ticket_rejected": ("🚫", "Brouillon refusé : aucun ticket créé"), "ticket_denied": ("🔒", "Création refusée par le serveur")}


def render_approval(assistant: graph.Assistant, thread_id: str, pending: dict):
    d, cid = pending["draft"], pending["content_id"]
    st.subheader("Brouillon de ticket · approbation requise")
    st.caption(f"Équipement : {d['equipment_id']} · Auteur : {d['user']} · Statut : {d['status']}")
    title = st.text_input("Titre", d["title"], key=f"title_{cid}", max_chars=120)
    desc = st.text_area("Description", d["description"], height=230, key=f"desc_{cid}", max_chars=2000)
    changed = (title.strip(), desc.strip()) != (d["title"].strip(), d["description"].strip())
    c1, c2, c3 = st.columns(3)
    decision = None
    if c1.button("✅ Approuver et créer", type="primary", disabled=changed, key=f"ok_{cid}"):
        decision = {"action": "approve", "content_id": cid}          # l'approbation porte sur CE contenu exact
    if c2.button("💾 Enregistrer la modification", disabled=not changed, key=f"edit_{cid}"):
        decision = {"action": "edit", "title": title, "description": desc}
    if c3.button("🚫 Refuser", key=f"no_{cid}"):
        decision = {"action": "reject"}
    if changed:
        st.info("Contenu modifié : enregistrez la modification, puis approuvez le NOUVEAU contenu (nouvelle validation obligatoire).")
    if decision:
        try:
            with st.spinner("Traitement de la décision…"):
                assistant.decide(thread_id, decision)
            st.rerun()
        except Exception as ex:
            st.error(f"Erreur : {type(ex).__name__}: {ex}")


def render_view(assistant: graph.Assistant, thread_id: str, v: dict):
    icon, label = STATUS.get(v["status"], ("•", v["status"]))
    st.markdown(f"### {icon} {label}")
    if v.get("message"):
        st.warning(v["message"])
    if v["tools_plan"]:
        st.caption("Outils choisis : " + " → ".join(v["tools_plan"]))
    if v.get("user_image"):
        pc1, pc2 = st.columns([1, 3])
        pc1.image(v["user_image"], caption="Votre photo", width=200)
        near = [h for h in ((v.get("retrieval") or {}).get("visual") or []) if h.get("image_path") and os.path.isfile(h["image_path"])][:3]
        if near:
            pc2.caption("Figures du manuel les plus proches de la photo (similarité visuelle CLIP : ce n'est PAS une identification)")
            pc2.image([h["image_path"] for h in near], width=170,
                      caption=[f"{h['figure_id']} · page {h['page']} · sim. {h['score']:.2f}" for h in near])
    ans = v["answer"]
    if ans:
        st.write(ans["answer"])
        if ans.get("clarification_question"):
            st.info("❓ " + ans["clarification_question"])
        for c, ok in v["citations_check"]:
            if not isinstance(c, dict):
                continue
            where = "historique MCP" if c.get("page") == 0 else f"page {c.get('page')}"
            (st.success if ok else st.error)(f"{c.get('id')} · {where} — " +
                                              ("référence présente dans les preuves transmises" if ok else "référence non vérifiable"))
        for u in ans.get("uncertainties", []):
            st.warning(u)
        st.caption("Vérification structurelle des références uniquement : le soutien sémantique reste à contrôler.")
    if v["history"]:
        with st.expander("Historique des interventions (serveur MCP)", expanded=False):
            st.dataframe(pd.DataFrame(v["history"]["interventions"]), hide_index=True)
            if v["open_tickets"]:
                st.caption("Tickets ouverts : " + (", ".join(t["ticket_id"] for t in v["open_tickets"]["open_tickets"]) or "aucun"))
    if v["pending_approval"]:
        render_approval(assistant, thread_id, v["pending_approval"])
    r = v["ticket_result"]
    if r and r.get("ok"):
        t = r["ticket"]
        st.success(f"Ticket {t['ticket_id']} · {t.get('title', '')} · statut : {t['status']}" + (" (déjà existant)" if r.get("duplicate") else ""))
    elif r:
        st.error(f"Refus du serveur MCP : {r.get('message') or r.get('error')}")
    lim = assistant.deps.limits
    a, b, c = st.columns(3)
    a.metric("Appels modèle", f"{v['llm_calls']} / {lim.max_llm_calls}")
    b.metric("Appels MCP", f"{v['mcp_calls']} / {lim.max_mcp_calls}")
    c.metric("Calcul (hors attente humaine)", f"{v['auto_seconds']:.1f} s / {lim.max_seconds:.0f} s")
    with st.expander("Trace du workflow", expanded=False):
        for i, step in enumerate(v["trace"], 1):
            st.write(f"{i}. {step}")
        st.caption("Versions : " + json.dumps(v["meta"], ensure_ascii=False))
    if v["evidence"]:
        with st.expander("Preuves transmises au modèle", expanded=False):
            for e in v["evidence"]:
                st.markdown(f"**{e['id']} — page {e['page']} — {e['type']}**")
                if e["type"] != "image":
                    st.code(e["content"][:900], language=None)
            for im in v["images"]:
                st.image(im["bytes"], caption=f"{im['id']} · {im.get('figure_id') or ''}", width=520)


tab_agent, tab_search = st.tabs(["🤖 Assistant (workflow)", "🔎 Recherche (étape 2)"])

# ------------------------------------------------------------------ onglet Assistant
with tab_agent:
    c1, c2 = st.columns([3, 2])
    with c1:
        question = st.text_area("Demande du technicien", height=110, key="agent_q",
                                value="Que signifie le voyant orange AL-01 sur le SAN-LAB 2000 ? Consulte les dernières interventions et prépare un ticket si nécessaire.")
    with c2:
        visual_query = st.text_input("Recherche visuelle CLIP (optionnelle, anglais conseillé)", "orange warning LED storage array front panel", key="agent_vq")
        equipment = st.selectbox("Équipement concerné", ["SAN-LAB-2000", "SAN-LAB-1000"], key="agent_eq")
    up = st.file_uploader("📷 Photo du panneau (optionnelle)", type=["jpg", "jpeg", "png", "webp"], key="photo_upload")
    with st.expander("…ou prendre une photo avec la caméra"):
        cam = st.camera_input("Caméra", key="photo_cam")
    raw_photo = cam if cam is not None else up
    photo_bytes, photo_error = None, None
    if raw_photo is not None:
        try:
            photo_bytes = photo.prepare_photo(raw_photo.getvalue())
            st.image(photo_bytes, width=240, caption=f"Photo prête ({len(photo_bytes) // 1024} Ko · métadonnées EXIF/GPS retirées · gardée en mémoire seulement)")
        except ValueError as ex:
            photo_error = str(ex)
            st.error(photo_error)
    if photo_bytes and model_name.startswith(generation.GROQ_PREFIX):
        st.warning("Cette photo sera envoyée à Groq. Utilise uniquement des photos de démonstration (pas d'équipement réel ni de données sensibles).")
    if st.button("Lancer l'assistant", type="primary", disabled=photo_error is not None):
        st.session_state["thread_id"] = uuid.uuid4().hex
        try:
            with st.spinner("Workflow en cours (analyse, recherche, modèle…)"):
                make_assistant(True).ask(st.session_state["thread_id"], question, visual_query, equipment, photo_bytes)
        except Exception as ex:
            st.error(f"Erreur du workflow : {type(ex).__name__}: {ex}")
    tid = st.session_state.get("thread_id")
    if tid:
        assistant = make_assistant(False)         # lecture de l'état et décisions : aucun modèle à recharger
        view = assistant.view(tid)
        if view.get("user") and view["user"] != user:
            st.info(f"Cette discussion appartient à « {view['user']} ». Relancez l'assistant pour « {user} ».")
        else:
            render_view(assistant, tid, view)

# ------------------------------------------------------------------ onglet Recherche (étape 2, inchangé)
with tab_search:
    with st.expander("Inventaire de l'index", expanded=False):
        a, b, c, d = st.columns(4)
        a.metric("Éléments texte", len(texts)); b.metric("Tableaux", len(tables) - n_rows)
        c.metric("Lignes de tableau", n_rows); d.metric("Images", len(images))
        st.dataframe(pd.DataFrame([{"id": x["id"], "page": x["page"], "type": x["type"]} for x in [*texts, *tables, *images]]),
                     hide_index=True)
    s1, s2 = st.columns([3, 2])
    with s1:
        sq = st.text_area("Question du technicien", value="Que signifie le voyant orange AL-01 ?", height=95, key="search_q")
    with s2:
        svq = st.text_input("Recherche visuelle CLIP (anglais conseillé)", "orange warning LED storage array front panel", key="search_vq")
    if st.button("Rechercher"):
        try:
            rr = get_reranker(config.RERANKERS[rr_label]) if use_rerank else None
            st.session_state["res"] = {"question": sq, "pdf": pdf_name,
                                       **retrieval.retrieve(client, sq, svq, rr, top_pages=top_pages, role=ROLE,
                                                            max_elements=max_elements, max_images=max_images)}
        except Exception as ex:
            st.error(f"Erreur de recherche : {type(ex).__name__}: {ex}")
    res = st.session_state.get("res")
    if res and res["pdf"] == pdf_name:
        st.subheader("Effet du reranker")
        cols = st.columns(2 if res["reranked"] else 1)
        cols[0].markdown("**Avant (similarité vectorielle)**")
        cols[0].dataframe(pd.DataFrame([{"rang": h["rank"], "id": h["id"], "page": h["page"], "score": round(h["score"], 3)}
                                        for h in res["dense"][:8]]), hide_index=True)
        if res["reranked"]:
            cols[1].markdown("**Après (reranker)**")
            cols[1].dataframe(pd.DataFrame([{"rang": h["rank"], "id": h["id"], "page": h["page"], "avant": h["dense_rank"],
                                             "score": round(h["rerank_score"], 2)} for h in res["reranked"][:8]]), hide_index=True)
        st.subheader("Pages retenues (RRF texte + image)")
        st.dataframe(pd.DataFrame(res["pages"]), hide_index=True)
        with st.expander("Preuves transmises au modèle", expanded=True):
            for e in res["evidence"]:
                st.markdown(f"**{e['id']} — page {e['page']} — {e['type']}**")
                if e["type"] != "image":
                    st.code(e["content"][:1100], language=None)
            for im in res["images"]:
                st.image(im["bytes"], caption=f"{im['id']} · page {im['page']} · {im.get('figure_id') or ''}", width=620)
        if st.button("Générer la réponse (sans workflow)"):
            try:
                with st.spinner("Inférence Ollama…"):
                    raw = generation.call_vlm(res["question"], res["evidence"], res["images"], model_name, ctx)
                try:
                    parsed = generation.parse_answer(raw, res["evidence"])
                    st.markdown("### Réponse"); st.write(parsed["answer"])
                    for citation, ok in generation.validate_citations(parsed, res["evidence"]):
                        (st.success if ok else st.error)(f"{citation['id']} — " + ("référence présente" if ok else "référence non vérifiable"))
                except ValueError:
                    st.warning("Sortie invalide. Réponse brute :"); st.code(raw)
            except Exception as ex:
                st.error(f"Erreur Ollama : {type(ex).__name__}: {ex}")
