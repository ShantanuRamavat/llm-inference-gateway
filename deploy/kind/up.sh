#!/usr/bin/env bash
# Create a kind cluster, load locally built images, install metrics-server (for the HPA) and the chart.
# Usage (from the repo root): bash deploy/kind/up.sh
set -euo pipefail

CLUSTER=llm-gateway
TAG=dev

kind get clusters | grep -qx "$CLUSTER" || kind create cluster --config deploy/kind/kind-config.yaml

docker build -t llm-gateway:$TAG .
docker build -t llm-gateway-classifier:$TAG -f classifier/Dockerfile .
kind load docker-image llm-gateway:$TAG llm-gateway-classifier:$TAG --name "$CLUSTER"

# metrics-server needs --kubelet-insecure-tls on kind.
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl -n kube-system patch deployment metrics-server --type=json \
  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]' || true

helm upgrade --install llm-gateway deploy/helm/llm-gateway \
  --set image.repository=llm-gateway --set image.tag=$TAG --set image.pullPolicy=Never \
  --set classifierImage.repository=llm-gateway-classifier --set classifierImage.tag=$TAG \
  --set service.type=NodePort --wait --timeout 5m

kubectl patch svc llm-gateway --type=json -p='[{"op":"replace","path":"/spec/ports/0/nodePort","value":30080}]'
echo "Gateway: http://localhost:8088  (kubectl get hpa llm-gateway -w to watch autoscaling)"
