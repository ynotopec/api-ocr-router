# Secrets — ocr-router

Aucun secret en dur dans le repo. `deploy.sh` crée le secret gateway de façon idempotente :

```bash
# clé lue depuis ~/.hermes/config.yaml (première occurrence api_key:)
kubectl -n demo1 create secret generic ocr-router-gateway \
  --from-literal=api-key="<clé gateway, hors repo>"
```

- `ocr-router-gateway` : clé API de la gateway `api-llm-custom` (modèles ai-vision / ai-thinking).
- Le base URL (`https://api-llm-custom.ailab.infocepo.com/v1`) n'est pas sensible : il est en clair dans `k8s/02-deployment.yaml` (env `OCR_GATEWAY_BASE_URL`).

Rotation : `kubectl -n demo1 delete secret ocr-router-gateway` puis relancer `deploy.sh`.
