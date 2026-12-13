# DocGuard AI

Détection de falsifications locales dans des images de documents (tickets, formulaires).
Un ResNet50 classe des patchs 224x224 pris en pleine résolution ; le score d'une image est le
maximum des scores de ses patchs. Le modèle est exporté en ONNX, suivi avec MLflow, versionné avec
DVC et servi par une API FastAPI (historique dans MongoDB, interface React), le tout
conteneurisé avec Docker Compose et surveillé avec Prometheus et Grafana.

## Pourquoi cette approche

La zone falsifiée occupe en médiane **0,76 %** de l'image (de 0,003 % à 15 %). Redimensionner
l'image entière efface la trace de retouche :

| Approche | AUC test |
|---|---|
| ML classique (LogReg, SVM, Random Forest, XGBoost) sur des caractéristiques globales | 0,49 à 0,53 |
| ResNet50 sur l'image entière redimensionnée à 384 (loss bloquée à 0,693) | 0,505 |
| **ResNet50 sur patchs 224x224 en pleine résolution** | **0,944 à 0,972** |

## Résultats

Jeu de données : AIForge-Doc v2.0 (3 066 paires document falsifié / original / masque, générées
avec GPT-Image-2). Test : 607 images falsifiées et 607 authentiques. Le seuil de décision est
choisi sur la validation uniquement.

| Run (ResNet50) | AUC validation | AUC test | Accuracy test |
|---|---|---|---|
| a2_patch224_r50 (référence : 1 négatif, sans augmentation) | 0,938 | 0,944 | 0,874 |
| a2_aug_r50 (+ flips et rotations de 90 degrés) | 0,962 | 0,966 | 0,906 |
| **a2_neg3_r50 (3 négatifs par positif) : champion** | **0,965** | **0,972** | 0,905 |
| a2_neg3_aug_wd_r50 (3 négatifs, augmentation, weight decay 1e-2) | 0,964 | 0,965 | 0,895 |

Champion : seuil 0,583, **rappel 0,873**, **faux positifs 0,063**.
L'erreur standard de l'AUC est d'environ 0,006 : les trois dernières variantes sont
statistiquement indiscernables, et chaque run n'a qu'une seule seed. Le ViT-Small/16 entraîné avec
le même protocole est dans `export/scam-b/` et `docs/experiments.md`.

**Le modèle regarde-t-il bien la falsification ?** Mesures sur le test, chacune avec un contrôle :

| Mesure | Falsifié | Contrôle ou hasard |
|---|---|---|
| AUC apparié par patch (même endroit, falsifié contre original, 300 paires) | 0,997 | 0,5 |
| Grad-CAM (layer3) : point maximal dans le masque | 76 % | 5,3 % (patch authentique), 9,7 % (hasard) |
| Image entière : le patch de score maximal contient le centre de la zone | 82,9 % | 15,9 % |
| Image entière : le patch de score maximal chevauche la zone | 95,1 % | 22,0 % |

AUC par taille de falsification : de 0,928 (quart le plus petit) à 0,989 (quart le plus grand).

## Architecture

```mermaid
flowchart LR
    subgraph Entrainement["Entraînement (Kaggle, GPU)"]
        K["Notebooks et modules src/"] --> R["Poids .pt et run.json"]
    end
    R --> DVC[("DVC : poids et ONNX")]
    R --> IMP["import_mlflow.py"]
    IMP --> MLF["MLflow : suivi et Model Registry"]
    R --> EXP["export_onnx.py"]
    EXP --> ONNX["model.onnx"]
    ONNX --> MLF
    ONNX --> API
    subgraph Production["Docker Compose"]
        UI["Frontend React (nginx)"] -->|"POST /predict"| API["API FastAPI + ONNX Runtime"]
        API --> MG[("MongoDB : historique")]
        API -->|"/metrics"| PR["Prometheus"]
        PR --> GR["Grafana"]
        PR --> AL["Règles d'alerte"]
    end
    MG --> DR["drift_report.py"]
    MG --> PF["Flow Prefect : dérive, réentraînement, promotion"]
    PF --> MLF
```

| Service | Port local | Rôle |
|---|---|---|
| frontend | 8081 | interface React (upload, verdict, zone suspecte, historique) |
| api | 8000 | FastAPI : `/predict`, `/history`, `/health`, `/metrics`, `/docs` |
| mongo | 27018 (interne 27017) | historique des prédictions |
| mlflow | 5000 | suivi des expériences et Model Registry |
| prometheus | 9090 | collecte des métriques et règles d'alerte |
| grafana | 3000 | tableau de bord (identifiants de démonstration `admin` / `admin`) |

## Structure du dépôt

```
.
├── src/docguard_ai/
│   ├── data/            préparation, validation et découpage des données
│   ├── vision/          cache, caractéristiques, variantes de patchs, Grad-CAM
│   ├── models/          ResNet50 (cnn_kaggle), ViT, ML classique, sous-groupes, robustesse
│   ├── inference/       inférence ONNX (grille de patchs, score = maximum)
│   ├── api/             API FastAPI
│   ├── monitoring/      dérive : test de Kolmogorov-Smirnov et PSI
│   ├── orchestration/   flow Prefect (dérive, réentraînement, promotion)
│   └── tracking/        export des runs et génération du journal d'expériences
├── scripts/             export ONNX, import MLflow, registry, trafic, dérive, latence
├── tests/               parité du prétraitement, API, dérive
├── frontend/            React (Vite) + Dockerfile
├── monitoring/          configuration Prometheus, règles d'alerte, tableaux Grafana
├── export/              runs exportés (run.json, scores, figures) ; poids et ONNX suivis par DVC
├── docs/                journal d'expériences et décisions d'architecture (ADR)
├── reports/             figures et résultats de dérive
├── dvc.yaml, params.yaml
├── docker-compose.yml, Dockerfile.api, Dockerfile.mlflow, requirements-api.txt
└── pyproject.toml
```

## Installation

Prérequis : Python 3.12, Docker Desktop, Node 20 (seulement pour développer le frontend).

```bat
git clone <url-du-depot>
cd DocGuard
python -m venv .venv
.venv\Scripts\activate.bat
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,ml,api]"
```

Récupérer les poids et les ONNX (stockés dans un remote DVC compatible S3, pas dans Git) :

```bat
dvc remote modify --local hf-bucket access_key_id <CLE>
dvc remote modify --local hf-bucket secret_access_key <SECRET>
dvc pull
```

Les identifiants vont dans `.dvc/config.local`, ignoré par Git. Sans accès au remote, `dvc repro`
régénère l'ONNX à partir des poids si tu les as déjà localement.

## Utilisation

### Lancer toute la pile

```bat
docker compose up -d
docker compose ps
curl http://127.0.0.1:8000/health
```

`/health` doit renvoyer `"model":"a2_neg3_r50"` et `"mongo":true`. Ensuite :

- Interface : http://localhost:8081
- Documentation de l'API (Swagger / OpenAPI) : http://localhost:8000/docs
- MLflow : http://localhost:5000
- Prometheus : http://localhost:9090 (cibles : `/targets`, alertes : `/alerts`)
- Grafana : http://localhost:3000, dossier `DocGuard`, tableau `DocGuard AI`

Créer les fichiers de monitoring avant le premier `docker compose up` (Docker crée un dossier à la
place d'un fichier monté qui n'existe pas) :

```bat
python scripts\make_monitoring.py
```

### Prédire

```bat
curl -F "file=@document.png" http://127.0.0.1:8000/predict
```

Réponse (extrait) : `score`, `forged`, `threshold`, `n_patches`, `suspect_box` (patch le plus
suspect, 224x224), `latency_ms`. L'image n'est jamais stockée : MongoDB conserve seulement le
résultat et l'empreinte SHA-256 du fichier.

### Reproduire le suivi des expériences

```bat
dvc repro
python scripts\import_mlflow.py
python scripts\log_onnx_mlflow.py
python scripts\register_champion.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Les 10 runs entraînés sur Kaggle (ML classique, ResNet50, ViT) sont importés depuis leurs
`run.json`, sans réentraînement. Le champion est enregistré sous `docguard-detector`, alias
`champion`.

### Tests et qualité du code

```bat
pytest -q
ruff check src scripts tests
```

Les tests couvrent la parité du prétraitement avec le code d'entraînement (normalisation, padding
blanc, grille de patchs), l'API (avec un faux détecteur) et le calcul de dérive.

## Monitoring

L'API expose `/metrics` : prédictions par verdict, erreurs par type, histogrammes de latence, de
score et de nombre de patchs. Prometheus applique cinq règles (`monitoring/alerts.yml`) : API
injoignable, taux d'erreurs, latence p95, part classée falsifiée trop haute ou trop basse. Les
alertes sont visibles dans Prometheus ; il n'y a pas d'Alertmanager, donc aucun envoi par e-mail.

Dérive des scores : la référence est le jeu de test, le courant est l'historique de l'API.

```bat
python scripts\generate_traffic.py --n 40
python scripts\generate_traffic.py --n 40 --degrade
python scripts\drift_report.py --limit 40
```

| Trafic | KS (score) | PSI (score) | Rappel / faux positifs mesurés via l'API |
|---|---|---|---|
| normal (60 prédictions) | 0,10 (p = 0,57) | 0,12 | 0,85 / 0,05 (20 + 20 images) |
| JPEG qualité 30 (40 prédictions) | 0,46 (p inférieur à 0,0001) | 3,15 | **0,10 / 0,10** (20 + 20 images) |

![Dérive de la distribution des scores](reports/drift_scores.png)

Après compression JPEG qualité 30, le rappel (0,10) égale le taux de faux positifs (0,10) : le
modèle n'a plus de pouvoir de détection. Le monitoring le détecte sans étiquettes, mais il ne dit
pas dans quel sens : ici les scores baissent, donc les falsifications passent.
Règle de décision de la dérive : avec moins de 200 prédictions, seul le test KS décide, car le PSI
est trop bruité sur un petit échantillon.

## Performance de l'inférence (CPU)

La latence est à peu près proportionnelle au nombre de patchs, soit environ 0,13 à 0,17 s par
patch sur un CPU à 4 cœurs :

| Patchs | Latence médiane | Maximum |
|---|---|---|
| 10 ou moins | 0,9 s | 2,6 s |
| 11 à 25 | 2,6 s | 11,4 s |
| 26 à 50 | 6,3 s | 13,9 s |
| 192 (A4 numérisé, 2480x3508) | 27,3 s | 48,7 s |

Régler les threads ONNX Runtime et la taille de lot (`scripts/bench_latency.py`) gagne au mieux
20 à 25 % et ne change pas l'ordre de grandeur. Les pistes restantes (quantification int8, ignorer
les patchs blancs, traitement asynchrone) modifient le comportement ou demandent une
réévaluation de l'AUC avant d'être adoptées.

## Documentation

- `docs/experiments.md` : journal des runs, généré depuis `export/`.
- `docs/decisions/` : décisions d'architecture (données et protocole, détection par patchs,
  sélection du modèle, export ONNX et MLflow).
- `/docs` de l'API : documentation OpenAPI générée par FastAPI.

## Limites connues

- **Un seul générateur de falsifications** (GPT-Image-2), sur des PNG non compressés : la
  généralisation à d'autres générateurs ou à de vraies falsifications n'est pas démontrée.
- **Fragilité à la compression** : le rappel s'effondre sous JPEG qualité 30. La robustesse à
  qualité 95, 85 et 70 est dans `export/scam-a/a2_neg3_r50/robustness.csv`.
- **Une seule seed par run** : les écarts inférieurs à 0,01 entre variantes sont du bruit.
- **Précision en production** : le test est équilibré 50/50. À 1 % de falsifications réelles, avec
  ce rappel et ces faux positifs, moins de 15 % des alertes seraient de vraies falsifications.
- **Latence** : une image A4 numérisée prend environ 30 s sur CPU.
- **Formulaires** : AUC 0,870 et 18 % de faux positifs, mais type de document, source et langue
  sont confondus (les mêmes 83 paires), donc la cause n'est pas établie.
- **Pas de vérité terrain en production** : le monitoring suit des indicateurs indirects
  (distribution des scores, latence, erreurs), pas le rappel réel.
- **XGBoost** n'est pas exporté en ONNX (fichier joblib illisible avec la version locale) ;
  c'est un modèle de comparaison dont l'AUC est proche de 0,5.
- L'entraînement a eu lieu sur GPU Kaggle. En local, le pipeline DVC couvre l'export ONNX ; le
  réentraînement est déclaré dans le flow Prefect mais n'est pas lancé sur un poste CPU.

## État par rapport au cahier des charges MLOps

| Étape | État |
|---|---|
| 1. Cadrage, dépôt Git structuré | Fait |
| 2. Versioning avec DVC | Partiel : poids et ONNX suivis, remote configuré |
| 3. MLflow : suivi, comparaison, Model Registry | Fait |
| 4. Pipeline DVC reproductible, `params.yaml` | Partiel : étape d'export ONNX ; l'évaluation et la lecture de `params.yaml` restent à ajouter |
| 5. API, Dockerfile d'inférence, Swagger | Fait |
| 6. Orchestration Prefect | Partiel : flow écrit ; exécution et captures de l'interface à ajouter |
| 7. CI/CD/CT | Partiel : workflows GitHub Actions écrits ; exécution sur GitHub à confirmer |
| 8. Déploiement, registry, rollback | Partiel : Docker Compose local ; rollback par alias MLflow ; environnements dev, staging et prod à séparer |
| 9. Monitoring, dérive, alertes | Fait (Prometheus, Grafana, KS et PSI) ; pas d'Alertmanager |

## Données

AIForge-Doc v2.0 n'est pas inclus dans ce dépôt. Les index utilisés (`cache/index_*.csv`) sont
fournis ; les images doivent être obtenues auprès de la source du jeu de données.