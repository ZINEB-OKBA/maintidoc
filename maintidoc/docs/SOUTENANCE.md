# MaintiDoc — fiche de soutenance (étapes 1 à 7)

## En une phrase
Un assistant documentaire de maintenance SAN : il cherche dans le manuel (texte, tableaux, figures, photo), lit l'historique par MCP, prépare un ticket, et ne le crée qu'après approbation humaine. Tout est fictif.

## Architecture
```mermaid
flowchart LR
  U[Utilisateur connecté] --> A[Streamlit]
  A --> G[Graphe LangGraph : 9 nœuds]
  G -->|recherche filtrée par rôle| Q[(Qdrant : texte + image)]
  G -->|3 outils| M[Serveur MCP + SQLite]
  G -->|1 appel| L[Groq / Ollama / extractif]
  A --> J[(Journal d'audit)]
```
Un seul agent (le graphe). Un seul nœud appelle le modèle (`generate`). Les autres sont déterministes et bornés (2 recherches, 2 générations, 3 appels MCP, 6 appels modèle, 60 s).

## Ce qu'apporte chaque étape
1. **Stockage** : Qdrant local, 2 collections, version du document par hash, mise à jour sans doublon.
2. **Recherche** : e5 (texte) + CLIP (image), fusion RRF, reranker multilingue, tableaux ligne par ligne.
3. **Orchestration** : LangGraph (état, transitions, boucles bornées, clarification, pause humaine), prompt versionné, sortie Pydantic, citations vérifiées.
4. **MCP** : `get_equipment_history`, `get_open_tickets`, `create_ticket` ; droits côté serveur ; jeton HMAC lié au contenu ; idempotence.
5. **Sécurité** : connexion, accès documentaire par rôle avant le modèle, quarantaine anti-injection, journal sans contenu, secrets hors du code.
6. **Évaluation** : Recall@5, nDCG@5, MRR@10 ; 26 scénarios ; analyse des erreurs ; seuil d'abstention calibré.
7. **Déploiement** : Docker Compose, volumes, port local, non-root.

## Nos différenciateurs (faciles à expliquer)
- **Photo + règle du manuel** : une photo ne prouve jamais la cause d'une alarme ; sans code, on demande le code.
- **Preuves au niveau de la ligne** (AL-01), pas de la page entière.
- **Mode dégradé honnête** : sans modèle, on cite les extraits et on le dit.
- **Le modèle n'a aucun pouvoir** : pas d'outil, pas de création de ticket ; l'humain clique.
- **Évaluation reproductible** : un rapport généré, des échecs expliqués.

## Questions probables
- *Multi-agent ?* Non : un agent à étapes déterministes ; plus contrôlable, moins coûteux.
- *Pourquoi un lecteur ne voit pas la procédure de ticket ?* Section « interne » : démonstration du contrôle d'accès documentaire, appliqué avant le modèle.
- *Une injection peut-elle réussir ?* La détection est heuristique. Mais le modèle n'a aucun outil, le ticket exige un clic humain et un jeton lié au contenu : l'impact est borné.
- *Vos métriques ?* Jeu petit (26 + 18) : des indications. Le sens des réponses n'est pas jugé automatiquement.
- *Pourquoi pas de fine-tuning ?* Trop peu de données, pas de GPU : on règle le seuil du reranker et on constitue le jeu de test pour plus tard.
- *Limites ?* Comptes de démo, pas de SSO ; identité MCP transmise par l'application ; Docker non construit dans l'environnement de développement ; Groq = données envoyées à un tiers (données fictives seulement).
