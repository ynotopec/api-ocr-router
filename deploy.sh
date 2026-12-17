#!/usr/bin/env bash
# Déploiement idempotent de l'API routeur OCR dans demo1.
# - Secret gateway : créé une fois (clé lue depuis ~/.hermes/config.yaml, jamais affichée)
# - ConfigMap code : nom ancré sur sha256 des sources, réutilisée si identique
# - Deployment/Service/Ingress : apply depuis le repo (cluster == repo)
set -euo pipefail
cd "$(dirname "$0")"
NS=demo1

CODE_SHA=$(cat app.py engines.py policy.py | sha256sum | cut -c1-8)
CM="ocr-router-code-${CODE_SHA}"
echo "[deploy] code sha256=${CODE_SHA} configmap=${CM}"

# --- secret gateway (idempotent) ---
if ! kubectl -n "$NS" get secret ocr-router-gateway >/dev/null 2>&1; then
  GW_KEY=$(python3 -c "
import re, pathlib
t = (pathlib.Path.home() / '.hermes' / 'config.yaml').read_text(encoding='utf-8')
m = re.search(r'api_key:\s*(\S+)', t)
print(m.group(1).strip(\"'\\\"\"))
")
  kubectl -n "$NS" create secret generic ocr-router-gateway --from-literal=api-key="$GW_KEY"
  echo "[deploy] secret ocr-router-gateway créé"
else
  echo "[deploy] secret ocr-router-gateway existe déjà"
fi

# --- configmap code (versionnée par contenu, réutilisée) ---
if ! kubectl -n "$NS" get configmap "$CM" >/dev/null 2>&1; then
  kubectl -n "$NS" create configmap "$CM" \
    --from-file=app.py=app.py \
    --from-file=engines.py=engines.py \
    --from-file=policy.py=policy.py
  echo "[deploy] configmap $CM créée"
else
  echo "[deploy] configmap $CM existe déjà (réutilisée)"
fi

# --- manifests (placeholders rendus) ---
sed -e "s/__CODE_CM__/${CM}/" -e "s/__CODE_SHA__/${CODE_SHA}/" k8s/02-deployment.yaml | kubectl apply -f -
kubectl apply -f k8s/03-service.yaml
kubectl apply -f k8s/04-ingress.yaml

kubectl -n "$NS" rollout status deployment/ocr-router --timeout=900s

echo "[deploy] terminé. Vérifier : curl https://ocr-router.ailab.infocepo.com/health"
