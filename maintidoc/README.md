# MaintiDoc — étapes 1 à 7 (stockage vectoriel, recherche, LangGraph, MCP, sécurité, évaluation, déploiement)

## Ordre de lancement (Windows, dans ce dossier, venv actif)
1. **Vérifier le PDF** (le tien était corrompu) :
   `Get-FileHash Manuel_Maintenance_SAN_Projet_Integrateur.pdf -Algorithm SHA256`
   attendu : `CAEC09FA5CADF68924AC1C75194498AAA9329D8C5E5CF1071939B3B50002B3F9`
2. `pip install -r requirements.txt`
3. Modèles (une fois) :
   `huggingface-cli download intfloat/multilingual-e5-small`
   `huggingface-cli download sentence-transformers/clip-ViT-B-32`
   `huggingface-cli download cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
4. **Tests automatiques, sans aucun modèle** (≈ 1 min) : `python -m pytest tests -q`  → 179 tests attendus
5. `python build_index.py` → attendu : 8 éléments texte, 8 tableaux, 43 lignes de tableau, 6 images
6. `python check_mcp.py` → doit afficher « Serveur MCP opérationnel »
7. `ollama signin` puis `python test_llm.py groq:<modèle-vision>` ou `python test_llm.py qwen3.5:latest` (vision + JSON ; voir « Moteur de réponse »)
8. `python eval_retrieval.py` (avant/après reranker, étape 2) puis `streamlit run app.py`
9. **Connexion** : l'application demande un compte (voir « Sécurité »). Comptes de démonstration (FICTIFS) :
   `tech.amine / demo-amine-2026` · `resp.salma / demo-salma-2026` · `lecteur.youssef / demo-youssef-2026`
10. Évaluation complète (étape 6) : `python eval_run.py --engine extractif` (voir « Évaluation »)
(Ferme Streamlit avant 5, 8 et 10 : le mode local de Qdrant n'accepte qu'un processus à la fois.)

## Où est chaque étape de la feuille de route
| Étape | Fichiers | Ce qu'il faut savoir dire |
|---|---|---|
| 1 Stockage vectoriel | `maintidoc/vectorstore.py`, `ingest.py`, `build_index.py` | Qdrant (mode fichier), 2 collections texte/image, métadonnées de provenance, persistance, mise à jour par version du document |
| 2 Recherche | `retrieval.py`, `reranker.py`, `eval_retrieval.py` | RRF puis reranker multilingue, tableaux indexés ligne par ligne, avant/après mesuré sans fuite d'évaluation |
| 3 Orchestration | `maintidoc/graph.py`, `prompts/`, `docs/graph.mmd` | LangGraph : état, transitions, boucles bornées, clarification, budgets ; LangChain pour le prompt versionné, Pydantic pour la sortie |
| 4 MCP | `maintenance_server/`, `maintidoc/mcp_client.py`, `approval.py` | 3 outils MCP, droits vérifiés côté serveur à chaque appel, création de ticket seulement après approbation humaine, jeton lié au contenu, idempotence, audit sans contenu |
| 5 Sécurité | `auth.py`, `security.py`, `audit.py`, `prompts/answer_v3.yaml` | Connexion (mots de passe hachés, verrouillage), accès documentaire par rôle avant le modèle, anti prompt-injection (quarantaine), journal sans contenu, secrets hors du code |
| 6 Évaluation | `evaluation.py`, `eval_run.py`, `eval/scenarios.json` | 18 questions de recherche (Recall@5, nDCG@5, MRR@10), 26 scénarios de bout en bout, analyse des erreurs, seuil d'abstention du reranker calibré |
| 7 Déploiement | `Dockerfile`, `docker-compose.yml`, `.env.example`, `docs/SOUTENANCE.md` | Un conteneur, volumes pour les données et les modèles, port local seulement, non-root, secrets par `.env` |

Schéma du workflow : `docs/graph.mmd` (à coller dans https://mermaid.live).

## Ce qui est vérifié, et ce qui ne l'est pas
- **Vérifié par les 179 tests** (faux modèles, vrai serveur MCP en sous-processus, vraie interface Streamlit via AppTest) : flux nominal, clarification, boucles bornées, citations inventées retirées, budgets (3 MCP / 6 modèle / 60 s hors attente humaine), brouillon puis attente humaine, refus, modification qui impose une nouvelle approbation, doublon, rôle lecteur refusé, accès à une autre baie refusé, jeton falsifié ou périmé. J'ai aussi cassé volontairement 3 garde-fous pour vérifier que les tests échouent.
- **Non vérifié** : les vrais modèles (embeddings, reranker, Qwen via Ollama) et la qualité des réponses ; le lancement du serveur MCP sous Windows (d'où `check_mcp.py`) ; l'aspect visuel dans un vrai navigateur.
- **Limite à assumer devant le prof** : la résistance du *modèle* à une injection de prompt n'est pas démontrée. La garantie est structurelle : le choix des outils est fait par des règles, jamais par le texte d'un document ; aucun ticket sans approbation humaine ; jeton signé lié au contenu.
- Les utilisateurs, rôles, équipements et statuts ouvert/clos sont **fictifs** (l'historique vient du manuel, page 7 ; les statuts sont ajoutés pour la démo).
- Étape 5 : authentification de démonstration (comptes fictifs, pas d'annuaire d'entreprise ni de SSO) ; la barrière « rôle » du serveur MCP fait confiance à l'identité transmise par l'application (même machine, stdio).
- Étape 6 : jeu de test volontairement petit (26 scénarios, 18 questions de recherche) : des indications, pas des garanties. **Les chiffres réels doivent être produits sur ton PC** (`eval_run.py`) : ils n'ont pas pu être calculés ici (pas de modèles).
- Étape 7 : fichiers Docker validés statiquement (syntaxe, cohérence, tests), **mais l'image n'a pas été construite ici** (pas de démon Docker) : le premier `docker compose up --build` est à faire et à corriger si besoin.

## Moteur de réponse (menu « Moteur de réponse » dans la barre latérale)
| Moteur | Quand l'utiliser | À savoir |
|---|---|---|
| **Groq (API)** | Démo avec analyse d'images, rapide | Modèle par défaut `qwen/qwen3.8-27b` (vision + JSON d'après la doc Groq ; **revérifie le nom le jour J** sur console.groq.com/docs/models). Exige une clé API et dépend du forfait/quota. |
| **Mode extractif** | Aucune connexion / aucun modèle disponible | Cite les meilleurs extraits (la ligne du code demandé, ex. AL-01). **Aucune** analyse d'image ni interprétation : mode dégradé à annoncer comme tel. |
| **Ollama** | Hors ligne | `qwen3.5:latest` (6,6 Go) ne tient pas dans 16 Go de RAM si d'autres applications tournent (erreur « allocate buffer »). Le cloud Ollama exige un quota (erreur 402). |

### Groq : mettre la clé (PowerShell, dans le terminal qui lancera Streamlit)
    $env:GROQ_API_KEY = "gsk_..."
    streamlit run app.py
- La clé reste dans la mémoire du processus : **jamais dans un fichier, jamais dans le zip, jamais envoyée au serveur MCP, jamais affichée** (masquée dans les erreurs). Tu peux aussi la saisir dans le champ « Clé API Groq » de la barre latérale.
- **Ne colle jamais ta clé dans une conversation ni dans le code.** Si elle a fuité : révoque-la sur console.groq.com et crée-en une autre.
- Test : `python test_llm.py groq:qwen/qwen3.8-27b` (préfixe `groq:` obligatoire ; remplace par le modèle vision indiqué sur console.groq.com).
- Envoyés à Groq : les extraits du manuel, les images du manuel et **ta photo** (voir plus bas). Confirme avec le prof que l'API externe est acceptée.

## Photo du panneau (onglet Assistant)
- **Téléverser** un fichier (JPEG/PNG/WebP, 8 Mo max) **ou** « prendre une photo avec la caméra » (le navigateur demande l'autorisation).
- Nettoyage automatique : métadonnées EXIF/GPS supprimées, redimensionnée à 1024 px, gardée en mémoire seulement (jamais écrite sur disque, jamais indexée).
- **Règle du manuel (page 5)** : une photographie ne suffit pas à identifier la cause d'une alarme. Photo **sans** code d'alarme → l'assistant demande le code, le modèle de la baie et le contexte, sans rien chercher ni appeler.
- Photo **avec** code (AL-01, « al 01 »…) → recherche des **figures du manuel les plus proches** (CLIP, similarité visuelle ≠ identification) + réponse fondée sur le manuel. La photo n'est jamais une source de signification : une réponse qui ne cite que la photo est écartée.
- Mode extractif : la photo est reçue mais **non analysée** (signalé).

## Sécurité et gouvernance (étape 5)
| Exigence | Ce qui est fait | Fichier |
|---|---|---|
| Authentification | Connexion par compte ; mots de passe hachés (PBKDF2-SHA256, sel, 200 000 itérations), jamais en clair dans le code ; 5 échecs = verrouillage 60 s (partagé entre les onglets) ; même message pour « mauvais mot de passe » et « compte inconnu » | `auth.py` |
| Autorisation / RBAC | 3 rôles (technicien, responsable, lecteur) ; le serveur MCP revérifie rôle et groupe d'équipements **à chaque appel** | `maintenance_server/service.py` |
| Accès documentaire | Chaque section du manuel a un niveau (public / interne) ; le **lecteur** ne reçoit rien des sections 5 (procédure de ticket) et 6 (historique). Filtrage **avant** le reranker et le modèle ; rôle inconnu = rien de lisible | `security.py`, `retrieval.py` |
| Prompt injection | Question piégée → bloquée sans recherche, sans modèle, sans outil. Extrait du manuel ou observation de ticket contenant des consignes → **mis en quarantaine** (jamais transmis au modèle). Preuves enfermées dans `<donnees_non_fiables>` (balise non refermable par un extrait). Clé ou secret dans une réponse → masqué | `security.py`, `prompts/answer_v3.yaml` |
| Barrières structurelles | Même si une injection passait : le modèle n'a aucun outil, le ticket vient de la question de l'utilisateur seulement, et exige un clic humain + jeton HMAC lié au contenu | `graph.py`, `approval.py` |
| Journalisation minimale | Qui / quoi / quand (connexion, échec, verrouillage, demande, quarantaine, accès filtré, approbation, refus). **Jamais** le texte des questions (empreinte + longueur), ni photos, tickets, mots de passe, clés. Visible par le **responsable** dans la barre latérale | `audit.py` |
| Gestion des secrets | Clé Groq : variable d'environnement ou champ masqué, jamais écrite ni envoyée au serveur MCP ; secret d'approbation : variable ou `data/.approval_secret` (hors Git) ; `.env` ignoré par Git et Docker ; un test échoue si une clé apparaît dans le dépôt | `.env.example`, `.gitignore` |

Limites assumées : la détection d'injection est une **heuristique** (liste de motifs FR/EN), pas une preuve ; une consigne reformulée peut passer, d'où les barrières structurelles. Les comptes de démo ne protègent que des données fictives. En production : SSO / annuaire, jeton d'identité signé entre l'application et le serveur MCP, HTTPS.

## Évaluation (étape 6)
    python eval_run.py --engine extractif                        # sans modèle
    python eval_run.py --engine groq:qwen/qwen3.8-27b --pause 3  # avec Groq (clé dans GROQ_API_KEY)
    python eval_run.py --engine extractif --calibrate            # propose un seuil d'abstention pour le reranker
    python eval_run.py --engine extractif --calibrate --apply    # ... et l'active
Écrit `data/eval/report.md` (à montrer au prof), `results.json` (détail) et `threshold_proposal.json`. Aucun ticket n'est jamais créé par l'évaluation.
- **Recherche** (18 questions : les 12 du manuel + 6 reformulations) : Recall@5, Succès@5, MRR@10, nDCG@5, avec/sans reranker. Pertinent = bonne page **et** mot-clé attendu, au niveau de l'élément.
- **Scénarios de bout en bout** (26, 11 catégories) : statut attendu, page citée, mots-clés, outils MCP appelés, brouillon, absence de ticket créé, absence de fuite (pages interdites au lecteur, secrets), abstention hors corpus, refus d'injection.
- **Analyse des erreurs** : chaque échec reçoit une cause (erreur technique, sécurité, recherche, statut, outils, citation, contenu).
- **Adaptation du reranker** : on ne ré-entraîne pas ses poids (trop peu de données, pas de GPU). On **règle son seuil d'abstention** sur nos données : questions du corpus vs questions hors corpus (`--calibrate`), appliqué seulement au reranker pour lequel il a été calculé. Le jeu de test sert aussi de base à un futur fine-tuning.
- Les scénarios qui exigent un modèle (images, abstention) sont **ignorés** en mode extractif et signalés comme tels.
- Un test vérifie que **chaque question du jeu de test a bien une réponse dans le vrai manuel** (la vérité terrain n'est pas inventée).

## Déploiement (étape 7, version allégée)
    copy .env.example .env          # puis renseigner GROQ_API_KEY (facultatif : sans clé, mode extractif)
    docker compose up --build       # puis http://localhost:8501
- Un seul conteneur : Streamlit + serveur MCP (sous-processus stdio) + Qdrant en mode fichier. Pas de service externe.
- Volumes : `./data` (index, tickets fictifs, journal d'audit) et `models` (modèles Hugging Face, téléchargés une fois, ~1,5 Go).
- Port publié **sur la machine locale seulement** ; utilisateur non-root ; capacités Linux retirées ; contrôle de santé ; image avec PyTorch CPU. Compose ≥ 2.24 (`env_file` facultatif).
- Premier démarrage : téléchargement des modèles puis indexation du manuel (plusieurs minutes). Si 6 Go de RAM ne suffisent pas, ferme d'autres applications ou lance sans Docker.

## MLflow, Prometheus, Telegram

Ces trois éléments sont désormais inclus (ils remplacent toute mention contraire plus haut).

- **MLflow** : chaque `python eval_run.py ...` enregistre un run. Interface : `mlflow ui --backend-store-uri sqlite:///data/mlflow.db --port 5000`.
- **Prometheus** : métriques sur `http://127.0.0.1:9100/metrics` (web) et `:9101` (bot). Avec Docker : `http://localhost:9090`.
- **Telegram** : définir `TELEGRAM_BOT_TOKEN` et `TELEGRAM_USERS`, puis `python telegram_bot.py`.
