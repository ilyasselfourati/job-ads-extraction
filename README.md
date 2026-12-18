# JobScope

**Structured information extraction from job postings — comparing classical ML, prompted LLMs, and fine-tuned LLMs on the same task.**

> ⚠️ **Status: in progress.** This README describes the intended scope. Results sections are placeholders until the corresponding milestone is complete. See the [roadmap](#roadmap) for what is actually done.

---

## The problem

A job posting is unstructured prose. Turning it into structured data — seniority, contract type, remote policy, required skills, salary range — is a deceptively hard extraction task: the vocabulary is inconsistent, key facts are often implied rather than stated, and the same concept appears in a dozen phrasings.

It is also a task where the "obvious" 2026 answer (throw an LLM at it) may well be the wrong engineering decision. That is what this project sets out to measure.

## The question

**When is a large language model actually worth it for structured extraction, and when is a linear model on TF-IDF features the better call?**

Three approaches are built against the same dataset, the same schema, and the same evaluation harness:

| Approach | Method | Annotation cost | Expected trade-off |
|---|---|---|---|
| **A. Classical ML** | TF-IDF + linear classifiers, one model per field; CRF for skill spans | High — every field needs labels | Fast and free at inference, blind to unseen vocabulary |
| **B. Prompted LLM** | Schema-constrained generation, validated with Pydantic | None | Zero setup, but latency and per-call cost |
| **C. Fine-tuned LLM** | LoRA adapter on a small open-weights model | Medium — reuses A's labels | The interesting middle ground |

The deliverable is not a demo. It is **a defensible comparison**, including the cases where the LLM loses.

## Evaluation

Accuracy alone would make this project useless. Every approach is scored on four axes:

- **Quality** — per-field F1, with a separate score for skill extraction (set-level precision/recall)
- **Latency** — p50 and p95 per posting
- **Cost** — euros per 1,000 postings, including amortized training
- **Data hunger** — quality as a function of the number of annotated examples

**Human ceiling.** Before any model is trained, 20 postings are re-annotated one week apart to measure annotator self-agreement. No model can meaningfully exceed this ceiling, and reporting a score without it is reporting a number without a scale. That figure will be published here.

## Data

- **Source:** publicly listed job postings, collected with rate limiting and `robots.txt` compliance
- **Volume:** ~500 postings, of which ~150 are hand-annotated
- **Language:** French
- **Schema:** defined as a Pydantic model in `src/schema.py`, with allowed values documented per field
- **Annotation guide:** `docs/annotation-guide.md` — decision rules plus adjudicated ambiguous cases

Raw postings are not redistributed. The repository ships the annotation layer and the collection scripts.

## Architecture

```
scraping → raw JSONL → annotation → train/val/test split
                                          │
                        ┌─────────────────┼─────────────────┐
                        ▼                 ▼                 ▼
                  classical ML      prompted LLM     fine-tuned LLM
                        └─────────────────┼─────────────────┘
                                          ▼
                              evaluation harness
                                          ▼
                         FastAPI service → Docker → CI/CD
                                          ▼
                            drift monitoring + MCP server
```

## Stack

**Modeling** — scikit-learn, sentence-transformers, PEFT/LoRA, Pydantic
**Serving** — FastAPI, Docker
**Ops** — MLflow, GitHub Actions, Evidently
**Integration** — MCP server exposing the corpus as callable tools

## Roadmap

| # | Milestone | Status |
|---|---|---|
| 1 | Dataset — schema, scraping, annotation guide, human ceiling | 🔨 In progress (human ceiling deferred to v2) |
| 2 | Classical ML baseline | ✅ Done — [report](docs/reports/v1.1-classical-baseline.md) |
| 3 | Prompted LLM + evaluation harness | ✅ Done — [report](docs/reports/v1.2-prompted-llm.md) |
| 4 | LoRA fine-tuning | ⬜ Not started |
| 5 | FastAPI service, Docker, CI/CD | Local [FastAPI service](#api-locale) available |
| 6 | Drift monitoring | ⬜ Not started |
| 7 | MCP server | ⬜ Not started |

Each milestone ships as one or more small versions (v1.1, v1.2, …). The detailed version plan and the decisions shared by all versions are in [`docs/planning/roadmap.md`](docs/planning/roadmap.md).

## Results

_Populated as milestones complete. Placeholder table below shows the intended reporting format._

| Approach | Macro F1 | Skills F1 | p95 latency | € / 1k postings |
|---|---|---|---|---|
| Human ceiling | — | — | — | — |
| A. Classical ML | — | — | — | — |
| B. Prompted LLM | — | — | — | — |
| C. Fine-tuned LLM | — | — | — | — |

## Getting started

### Démo locale JobScope

La page React, TypeScript et Tailwind est servie par FastAPI. Depuis la racine
du dépôt, installez les dépendances avec Node.js 22.12+ et npm puis compilez
la page **avant** de démarrer Uvicorn.

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
npm --prefix frontend test
```

Suivez les instructions de [l’API locale](#api-locale) ci-dessous pour les
modèles et le serveur. Ouvrez [JobScope](http://127.0.0.1:8010/), collez une
offre ou sélectionnez **Essayer un exemple**, puis **Analyser**. Si la première
ligne est courte, elle sert d’intitulé. Pour un seul paragraphe, ses premiers
mots servent d’intitulé et le texte complet reste la description.
En développement, `npm --prefix frontend run dev` relaie `/demo` vers le serveur
local sur le port 8010. Ne placez aucune clé dans le projet Vite.

Les graphiques sont une transcription statique des deux évaluations de test
du [rapport MLflow v1.3](docs/reports/v1.3-mlflow.md), vérifiée par Vitest.
Aucune base MLflow n’est servie par l’application.

#### Limites de la démo

- Seul `POST /demo/analyze` accepte une analyse sans clé. Le corps JSON ne
  contient que `text` (1 à 6 000 caractères, corps limité à 24 000 octets).
  Chaque requête valide, même en cache, consomme une des **5 analyses par jour UTC**
  pour l’adresse IPv4 ou le préfixe IPv6 /64 du visiteur. Un réseau partagé peut
  donc partager le quota. Un changement de réseau peut changer ce compteur.
  Gardez `--no-proxy-headers` pour ce lancement local.
- Un verrou par processus protège le cache. Une transaction SQLite réserve
  chaque tentative externe avant son envoi, y compris si elle échoue.
  Les routes web partagent les plafonds suivants, configurables dans
  l’environnement serveur avant le lancement.

| Variable | Par défaut | Portée |
| --- | ---: | --- |
| `JOBSCOPE_LLM_DAILY_CALLS` | 10 | Tentatives par jour UTC |
| `JOBSCOPE_LLM_TOTAL_CALLS` | 50 | Tentatives cumulées, tous jours et visiteurs confondus |

Une valeur nulle, négative ou invalide bloque les nouvelles tentatives.
Le texte formaté est limité à 12 000 octets UTF-8 en plus des consignes fixes.
La sortie est limitée à 256 tokens par appel, sans réessai automatique.
Ces bornes limitent les appels et leur taille. Le montant facturé dépend
du tarif du fournisseur. Les commandes d’évaluation hors serveur ont leur propre usage.

Conservez `data/interim/demo.sqlite3` entre les redémarrages. Cette base locale
contient les compteurs et des empreintes d’adresses, sans texte d’annonce.
Supprimer la base réinitialise le budget. En cas de panne du stockage,
la démo refuse l’analyse. En cas de plafond LLM atteint, de clé OpenAI absente
ou d’échec fournisseur, le résultat classique reste visible. Les réponses en
cache restent utilisables dans la limite des cinq analyses.

### API locale

Depuis la racine du dépôt, vérifiez la présence de `models/seniority.joblib` et
`models/home_office_policy.joblib`. Ces fichiers locaux sont exclus de Git.
Le serveur les charge une fois au démarrage, sans réentraînement.

**Accès local.** Les pages `/docs` et `/openapi.json` sont publiques sur la machine.
Tous les modes de `POST /extract` demandent une clé JobScope dans l'en-tête
`X-API-Key`, y compris le mode classique. Le serveur refuse toute prédiction
si `JOBSCOPE_API_KEY` est absente, vide ou identique à la clé OpenAI.
Utilisez un fichier privé hors du dépôt, réservé à votre compte, contenant
une seule ligne `JOBSCOPE_API_KEY=…` avec une valeur aléatoire de 32 octets
encodée en hexadécimal. Les commandes suivantes supposent que ce fichier
se trouve dans `$HOME\.jobscope\api.env`.

```powershell
uv sync --locked --extra dev
uv run --no-sync --env-file "$HOME\.jobscope\api.env" python -m uvicorn jobscope.api.main:app --host 127.0.0.1 --port 8010 --workers 1 --no-proxy-headers --no-access-log
```

Copiez la clé JobScope dans le presse-papiers sans l'afficher dans PowerShell.

```powershell
(Get-Content -Raw "$HOME\.jobscope\api.env").Trim().Split('=', 2)[1] | Set-Clipboard
```

Ouvrez [Swagger UI](http://127.0.0.1:8010/docs), cliquez sur **Authorize**,
collez la clé dans **JobScope**, puis cliquez sur **Authorize** et **Close**.
Dépliez **POST /extract**, puis cliquez sur **Try it out** et **Execute**.
L'exemple fonctionne sans clé OpenAI. Ne partagez pas la commande curl générée
par Swagger car elle peut contenir votre clé JobScope.
Le [schéma OpenAPI](http://127.0.0.1:8010/openapi.json) est également disponible.
Pour arrêter le serveur dans le terminal, utilisez **Ctrl+C**.

Voici le corps JSON de l’annonce proposée dans Swagger.

```json
{
  "intitule": "Développeur Python senior",
  "description": "6 ans d'expérience. Poste sur site à Lyon.",
  "approach": "classical"
}
```

Les deux textes sont obligatoires. Chaque approche renvoie `seniority`,
`home_office_policy` et `duration_ms` (temps d'extraction hors attente du verrou).

| `approach` | Comportement |
| --- | --- |
| `classical` (par défaut) | Les deux modèles locaux traitent l'annonce. |
| `prompted_llm` | Le champ `cached` indique si le cache a évité un appel. |
| `both` | Les deux résultats sont renvoyés. Si le LLM échoue, la réponse HTTP 200 conserve `classical` et ajoute `llm_error`. |

Les modes avec LLM nécessitent `OPENAI_API_KEY` côté serveur (environnement ou
`.env` local). Si le fichier se trouve dans un autre dossier, ajoutez
`--env-file "C:\chemin\vers\le-projet\.env"` à la commande Uvicorn.
Le cache reste dans le dossier de travail courant.
Ne saisissez jamais la clé OpenAI dans Swagger. Une annonce absente du
cache est transmise à OpenAI et peut entraîner des frais. Utilisez **un seul worker**
et évitez toute évaluation écrivant simultanément dans `data/interim/llm_cache.json`.

#### Traces MLflow (optionnel)

Chaque requête à `POST /extract` ou `POST /demo/analyze` peut être envoyée comme
trace à un serveur MLflow local (OTLP/HTTP). Les traces contiennent la route,
l’approche, les labels prédits, les durées, le statut du cache et les tokens
consommés, jamais le texte de l’annonce, les consignes, les clés ni l’adresse
du visiteur. L’export tourne dans un fil séparé : un serveur MLflow absent
n’affecte pas les réponses de l’API.

| Variable | Par défaut | Rôle |
| --- | --- | --- |
| `JOBSCOPE_TRACING` | désactivé | `1`, `true` ou `yes` active l’export |
| `JOBSCOPE_MLFLOW_URI` | `http://127.0.0.1:5000` | Serveur MLflow, obligatoirement sur `localhost` |
| `JOBSCOPE_MLFLOW_EXPERIMENT` | `jobscope` | Expérience cible, à créer avant le lancement |

L’API ne crée jamais l’expérience : si elle n’existe pas, les traces sont ignorées.
Les requêtes LLM sont traitées une par une pour protéger le cache et les compteurs.

Une clé JobScope absente ou incorrecte donne HTTP 401, une configuration serveur
invalide donne HTTP 503 et une annonce invalide donne HTTP 422.
En mode LLM seul, une configuration indisponible
donne HTTP 503 et une prédiction impossible ou incomplète donne HTTP 502.
Pour exécuter les tests sans appeler le LLM, lancez `uv run --locked pytest`.

## Repository layout

```
src/jobscope/
  schema.py            # Pydantic extraction schema — the contract
  scraping/            # collection scripts
  classical.py         # scikit-learn pipelines
  prompted_llm.py      # prompted LLM and response cache
  evaluation.py        # metrics and evaluation
  api/                 # FastAPI service
models/                # local joblib files (gitignored)
data/
  annotations/         # committed
  raw/                 # gitignored
docs/
  annotation-guide.md
notebooks/             # exploration only — nothing load-bearing
tests/
```

## Contributing

Conventions are documented in [CONTRIBUTING.md](CONTRIBUTING.md). Issues and discussion are welcome.

## License

MIT — see [LICENSE](LICENSE).
