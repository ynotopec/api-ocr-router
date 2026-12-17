# Secrets — api-ocr-router

Le service utilise ensemble `OCR_GATEWAY_BASE_URL` (HTTPS) et `OCR_GATEWAY_API_KEY`.
En l’absence des deux variables, `gateway_config.py` lit uniquement `model.base_url`
et `model.api_key` de `~/.hermes/config.yaml` avec PyYAML. Une paire partielle est
refusée. Les erreurs des moteurs ne sont pas détaillées dans les réponses HTTP.

`bash deploy.sh` conserve le Secret existant. Si absent, il vérifie que l’URL
correspond au manifeste et transmet la clé à `kubectl` sur stdin, sans argument
sensible. Le pod reçoit la clé via `secretKeyRef`. Restreindre les droits RBAC
sur les Secrets et les pods. Ne jamais versionner la configuration locale.

Rotation dans `demo1` : mettre à jour `api-key` du Secret `ocr-router-gateway`
via le gestionnaire de secrets du cluster, puis `kubectl -n demo1 rollout restart deployment/ocr-router`
et `kubectl -n demo1 rollout status deployment/ocr-router`. Vérifier une requête
avec `hint=form` sur une image non sensible avant de révoquer l’ancienne clé.
`/health` ne teste pas l’authentification gateway.
