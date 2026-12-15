# Private LLM & Local RAG Workspace

Application web locale privée permettant d'exécuter des modèles de langage open-weights sur un backend GPU distant (ex. **Kaggle 2× NVIDIA T4, 30 Go VRAM**) tout en conservant **100 % des discussions, profils système et documents PDF (RAG)** en local dans **PostgreSQL (`pgvector`)**.

---

## 1. Architecture

![Architecture Private LLM & Local RAG Workspace](./architecture/architecture.png)

Le schéma source modifiable est disponible dans [`architecture/architecture.excalidraw`](./architecture/architecture.excalidraw) (ouvrable sur [excalidraw.com](https://excalidraw.com) ou via l'extension Excalidraw de votre éditeur).

```text
[PC Local : http://127.0.0.1:8787]
   ├── Frontend HTML/CSS/JS (static/index.html)
   ├── Backend FastAPI (src/llm/app.py)
   └── PostgreSQL + pgvector (Docker: pgvector/pgvector:pg16 -> ./data/postgres)
          │
          │  HTTPS Tunnel (Ngrok / pyngrok) + Token Bearer
          ▼
[Backend GPU Distant : Kaggle 2× T4 (30 Go VRAM) / Colab T4]
   ├── Relais FastAPI (:8787) : vérifie Authorization: Bearer <SECRET_TOKEN>
   └── Ollama (:11434)
          ├── Modèles LLM open-weights (Qwen3-14B-abliterated, LYNX-ALPHA, Qwen3.8-27B)
          └── bge-m3 (Embeddings multilingues 1024d pour le RAG local)
```

---

## 2. Choix technologiques et justification

| Composant | Choix retenu | Pourquoi ce choix ? |
| :--- | :--- | :--- |
| **Compute GPU** | **Kaggle Notebooks (2× T4)** | **30 h/semaine** de GPU (30 Go VRAM cumulés) pour exécuter des modèles 7B à 14B quantifiés à coût zéro. |
| **Moteur d'inférence** | **Ollama** | Gestion multi-GPU native, API REST simple (`/api/chat`, `/api/tags`, `/api/embed`) et compatibilité GGUF / Hugging Face. |
| **Base de données** | **PostgreSQL (`pgvector/pgvector:pg16`)** | Intégrité relationnelle (`conversations` -> `messages` avec `ON DELETE CASCADE`) et recherche vectorielle cosinus (`HNSW`) intégrée sans service tiers. |
| **Backend local** | **FastAPI + Uvicorn + Psycopg 3** | Streaming asynchrone (`StreamingResponse` NDJSON), validation Pydantic, driver PostgreSQL moderne. |
| **Frontend** | **HTML / CSS / JS Vanilla** | Zéro étape de build, chargement instantané, coloration syntaxique via `highlight.js`. |
| **Extraction PDF** | **PyMuPDF (`pymupdf`)** | Extraction page par page avec conservation des numéros de page pour les citations RAG. |
| **Tunnel & Sécurité** | **Ngrok (`pyngrok`) + Relais Bearer** | Tunnel HTTPS chiffré sans nom de domaine requis (`*.ngrok-free.dev`), protégé par token aléatoire (`secrets.token_urlsafe` + `hmac.compare_digest`), conteneur non-root (`appuser`), validation stricte des PDF (`%PDF-`, limite 20 Mo). |

---

## 3. Fonctionnalités principales

* **Bascule Local / Distant en 1 clic** : gestion multi-backends (`/api/backends`) directement depuis la barre supérieure pour alterner entre **Ollama Local** (données 100 % sur la machine, via hôte ou profil Docker `--profile local-llm`) et un **backend GPU distant** (tunnel Ngrok ou serveur GPU interne).
* **Souveraineté des données (100 % local)** : historique des échanges, métriques (`tok/s`), profils système et vecteurs RAG stockés dans PostgreSQL (`./data/postgres`).
* **RAG documentaire sur PDF (`pgvector`)** : import sécurisé de PDF (validation `%PDF-` et taille maximale configurable), découpage en blocs (~800 caractères, recouvrement 120), recherche cosinus Top-12 filtrée par seuil minimal de pertinence (`RAG_MIN_SCORE`, défaut `0.35`), isolation du contexte contre l'injection de prompt indirecte et citation du fichier et de la page.
* **Profils et prompts système** : gestion complète de profils métier (`Général`, `Cybersécurité & Python`, `Python Backend & Data`, profils personnalisés).
* **Contrôle temps réel** : streaming NDJSON, compteur `tok/s`, mode raisonnement (`Thinking: OFF / ON`), arrêt de génération (`Stop`), renvoi, suppression, coloration syntaxique et gestion des erreurs de tunnel.
* **Sécurité & DevSecOps** : image Docker non-root avec `HEALTHCHECK`, configuration par variables d'environnement (`.env.example`), tests automatisés `pytest` et pipeline CI GitHub Actions (`ruff` + `pytest`).

---

## 4. Démarrage rapide

### Prérequis
* **Docker** et **Docker Compose**
* *(Optionnel hors conteneur)* **uv** et **Python >= 3.13**
* Un serveur **Ollama** local ou un notebook **Kaggle** (`GPU T4 x2` + `Internet: ON`)

### Étape 1 : Cloner et configurer l'environnement
```bash
git clone https://github.com/Ritchy1Flyer/private-llm-rag-workspace.git
cd private-llm-rag-workspace
cp .env.example .env
```
Modifiez `POSTGRES_PASSWORD` et `DATABASE_URL` dans `.env` avant le lancement.

### Étape 2 : Lancer la stack locale avec Docker Compose
```bash
# Mode standard (connexion à un Ollama sur votre machine ou à un GPU distant)
docker compose up -d --build

# Ou inclure un conteneur Ollama local directement dans Docker Compose
docker compose --profile local-llm up -d --build
```
* `llm-postgres` (`pgvector/pgvector:pg16`) écoute sur `127.0.0.1:5432` et persiste les données dans `./data/postgres`.
* `llm-app` (FastAPI + UI) écoute sur **`http://127.0.0.1:8787`** (avec `host.docker.internal` configuré pour joindre un Ollama installé sur l'hôte).

*(Alternative sans conteneur pour le backend Python : `uv sync && uv run llm`.)*

### Étape 3 : Choisir le backend (Local ou GPU Distant)
* **Mode 100 % local :** sélectionnez **Ollama Local** dans le sélecteur de la barre supérieure (`http://host.docker.internal:11434` depuis Docker, `http://ollama:11434` avec `--profile local-llm`, ou `http://127.0.0.1:11434` hors Docker).
* **Mode GPU distant (Kaggle / Colab) :**
  1. Importez le notebook dans [`notebooks/`](./notebooks/) sur Kaggle (**Accelerator : `GPU T4 x2`**, **Internet : `ON`**) ou Colab (`GPU T4`).
  2. Renseignez votre **Authtoken Ngrok** (`NGROK_TOKEN`) puis exécutez la cellule pour démarrer Ollama, le relais FastAPI sécurisé par token Bearer et le tunnel **Ngrok**.
  3. Dans l'interface (`http://127.0.0.1:8787`), ouvrez **Backends LLM**, sélectionnez **GPU Distant (Tunnel)**, collez l'**URL** (`https://....ngrok-free.dev`) et le **Token secret**, puis cliquez sur **Enregistrer & Activer**.

---

## 5. Tests et qualité de code

```bash
uv sync --group dev
uv run ruff check src tests
uv run pytest -v
```
