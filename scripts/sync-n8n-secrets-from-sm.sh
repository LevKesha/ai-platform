#!/usr/bin/env bash
# Project n8n Secrets Manager values into ns/n8n. Prints names only.
# Missing encryption key or db password fails closed.
set -euo pipefail
NS=n8n
REGION="${AWS_REGION:-eu-central-1}"
CLUSTER="${EKS_CLUSTER_NAME:-dev-cluster}"
HOST="$(python3 -c 'import json; print(json.load(open("platform-infra.dev.json", encoding="utf-8"))["n8n_domain_name"])')"
if [ -z "$HOST" ]; then
  echo "n8n_domain_name missing" >&2
  exit 1
fi
umask 077
tmpdir="$(mktemp -d)"
chmod 0700 "$tmpdir"
trap 'rm -rf "$tmpdir"' EXIT

ENC="$(aws secretsmanager get-secret-value --secret-id "${CLUSTER}-n8n/encryption-key" --region "$REGION" --query SecretString --output text)"
if [ -z "$ENC" ] || [ "$ENC" = "None" ]; then
  echo "missing n8n encryption key secret" >&2
  exit 1
fi
DB_PASS="$(aws secretsmanager get-secret-value --secret-id "${CLUSTER}-n8n-db/db-password" --region "$REGION" --query SecretString --output text)"
if [ -z "$DB_PASS" ] || [ "$DB_PASS" = "None" ]; then
  echo "missing n8n db password secret" >&2
  exit 1
fi
DB_HOST="$(aws rds describe-db-instances --db-instance-identifier "${CLUSTER}-n8n-db" --region "$REGION" --query 'DBInstances[0].Endpoint.Address' --output text)"
if [ -z "$DB_HOST" ] || [ "$DB_HOST" = "None" ]; then
  echo "n8n db host missing" >&2
  exit 1
fi
printf '%s' "$ENC" > "$tmpdir/n8n-encryption-key"
printf '%s' "$DB_PASS" > "$tmpdir/n8n-db-password"
unset ENC DB_PASS

kubectl -n "$NS" create secret generic n8n-secret \
  --from-literal=N8N_HOST="$HOST" \
  --from-literal=N8N_EDITOR_BASE_URL="https://${HOST}" \
  --from-literal=WEBHOOK_URL="https://${HOST}/" \
  --from-file=N8N_ENCRYPTION_KEY="$tmpdir/n8n-encryption-key" \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl -n "$NS" create secret generic n8n-db-secret \
  --from-literal=DB_POSTGRESDB_HOST="$DB_HOST" \
  --from-literal=DB_POSTGRESDB_PORT="5432" \
  --from-literal=DB_POSTGRESDB_DATABASE="n8n" \
  --from-literal=DB_POSTGRESDB_USER="n8nadmin" \
  --from-file=DB_POSTGRESDB_PASSWORD="$tmpdir/n8n-db-password" \
  --dry-run=client -o yaml | kubectl apply -f -
echo "synced n8n secrets"
