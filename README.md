# OCR Router — API de routage OCR sans GPU

Route chaque document (image ou PDF) vers le moteur OCR optimal, de la façon
la moins coûteuse qui suffit. Décision traçable dans chaque réponse.

**Contraintes (2026-12-17)** : aucun déploiement de modèle nécessitant un GPU
(LightOnOCR, GLM-OCR, Unlimited-OCR-2 exclus du runtime) ; pas de docling
dans l'API (le dashboard `ocr-decision` le conserve comme référence de mesure).

## Moteurs

| Moteur | Nature | Coût relatif | Force mesurée (dataset « OCR-TO SEND ») |
|---|---|---|---|
| `pdf-text` | extraction couche texte PDF native | ~0 (gratuit, exact) | 1.00 |
| `rapidocr` | OCR CPU local (PP-OCRv6 multi, ONNX) | bas | tableaux 1.00, imprimé 0.90, form 0.64, cases 0.00 |
| `ai-vision` | gateway api-llm-custom (déjà déployée) | moyen | imprimé 0.98, tableau blanc 0.96, cases 0.00 (prompt générique) |
| `ai-thinking` | gateway api-llm-custom (déjà déployée) | plus élevé | cases 0.09 (prompt générique), imprimé 0.99 |

## Cascade de routage (police : `policy.py`, pur et déterministe)

1. **PDF avec couche texte** → extraction directe, zéro OCR (0.3 s mesuré).
2. **Hint explicite** de l'appelant (`hint=handwriting|checkbox|table|form|...`)
   → routage direct d'après les forces mesurées. Manuscrit/cases → `ai-thinking` ;
   formulaire → `ai-vision` ; tableau → `rapidocr` (100 % mesuré, gratuit).
3. **Sinon** → sonde `rapidocr` CPU gratuite. Si confiance moyenne < 0.75
   (`SEUIL_ESCALADE`) → escalade gateway. Les imprimés simples restent sur le
   CPU (confiance mesurée 0.96-0.98 sur le dataset).

**v1.1 — seconde décision `policy.refine`** avant le seuil : marqueurs de
cases ou motifs de retour postal bruités → `ai-thinking` ; groupes de champs
ou fonctions, annotations courtes bruitées sur fond coloré → `ai-vision`.
Le mode fast remplace thinking par vision. Les signaux sont heuristiques,
non calibrés, notamment pour le français administratif. Ni chemin, ni hash,
ni GT ne participent au choix. Pas de détecteur universel de manuscrit.
La confiance OCR ne mesure pas la couverture. La gateway reçoit une consigne
par type. Après une escalade, `meta.sonde_confidence` et `meta.probe_seconds`
tracent le passage CPU. Échec ou sortie vide : repli CPU non mis en cache,
`meta.failed_escalation` indique la cible. Un hint direct ne lance pas de sonde
avant un appel gateway. Les scans PDF gardent leurs pages suivantes sur CPU
(`meta.page_engines`, limite 20 pages, `meta.truncated`).

Déduplication par md5 : rejeu identique → réponse cachée (cache en mémoire,
clé = contenu + hint + qualité).

## API (OpenAPI auto : `/docs`)

- `POST /ocr` — multipart : `file` (image ou PDF), optionnels `hint`, `quality`
  (`fast|balanced|best`). Réponse : `text`, `engine`, `doc_type`,
  `routing_confidence`, `ocr_confidence`, `reason`, `seconds`, `meta`, `cached`.
- `GET /health`, `GET /policy` (table de routage transparente).

Exemple :

```bash
curl -F "file=@scan.pdf" https://.../ocr
curl -F "file=@lettre.jpg" -F "hint=handwriting" https://.../ocr
```

## Lancer

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python fastapi uvicorn python-multipart \
    pypdfium2 rapidocr onnxruntime httpx pytest
.venv/bin/python -m pytest test_router.py -q
.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8951
```

Gateway : `OCR_GATEWAY_BASE_URL` / `OCR_GATEWAY_API_KEY` en env, sinon
lecture de `~/.hermes/config.yaml` (modèle par défaut `custom`).

## Déploiement K8s (microk8s, ns `demo1`)

`https://ocr-router.ailab.infocepo.com` — pattern cluster : image publique
`python:3.12-slim` (aarch64), dépendances épinglées installées par un
initContainer pip (`--target /packages`), code applicatif via ConfigMap
ancrée sur le sha256 des sources, ingress `public` + TLS cert-manager.

```bash
bash deploy.sh   # idempotent : secret + ConfigMap versionnée + apply + rollout status
```

- Secret gateway `ocr-router-gateway` : créé une fois depuis `~/.hermes/config.yaml` (voir `SECRETS.md`).
- Vérification : `curl https://ocr-router.ailab.infocepo.com/health` ; parité
  code repo ↔ pod : `sha256sum` des 3 fichiers vs `kubectl exec ... /srv/app`.
- Redéploie quand le code change (nouveau sha → nouvelle ConfigMap + rollout).

## Validation (2026-12-17, documents réels du dataset)

| Cas | Routage | Temps | Résultat |
|---|---|---|---|
| PDF natif (couche texte) | `pdf-text` | 0.3 s | 42 031 caractères extraits |
| Image imprimée | `rapidocr` (conf 0.98, pas d'escalade) | 6.3 s | 2 019 caractères |
| Tableau (hint) | `rapidocr` (conf 0.96) | 9.3 s | 1 817 caractères |
| Formulaire (hint) | `ai-vision` | 11.4 s | 839 caractères |
| Cases à cocher (hint) | `ai-thinking` | 15.0 s | 1 253 caractères |
| Manuscrit (hint) | `ai-thinking` | 32.7 s | 2 406 caractères |

## Fichiers

- `policy.py` — politique de routage (forces mesurées, coûts, hints) — pur.
- `engines.py` — adapters moteur (PDF text, RapidOCR, gateway).
- `app.py` — API FastAPI (cascade, escalade, cache md5).
- `test_router.py` — tests (policy pur + intégration API sur dataset réel).
- `verify_routes.py` — rejeu multipart local hors production, sans cache ni hint.

## Limites connues

- Forces manuscrites des moteurs gateway **extrapolées** (aucun moteur
  manuscrit mesuré hors GPU dans le benchmark) — le hint `handwriting` envoie
  vers `ai-thinking` (meilleure qualité globale disponible sans GPU).
- RapidOCR ne rend pas les états de cases à cocher (0 % mesuré) : d'où le
  routage direct gateway pour ce type.
- PDF scannés : sonde page par page, escalade sur la première page seulement
  (garde-fou coût) — un PDF scanné long peut donc garder des pages CPU.
- Cache en mémoire (process) : pas de persistance au redémarrage.

## Rejeu local hors production

`.venv/bin/python verify_routes.py branch` : API multipart en processus, fichiers anonymisés par nom uniquement, vraie gateway (coût), sans cache ni hint. Nécessite les répertoires voisins `ocr-router-eval` et `api-ocr`. Les captures contiennent des données personnelles et restent dans le répertoire temporaire privé affiché. Comparaison au run1 historique, pas à un échantillon indépendant.
