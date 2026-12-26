#!/usr/bin/env bash
# Builds the image, deploys it to a local kind cluster and opens it on port 8080
set -e

cd "$(dirname "$0")"

if ! docker info > /dev/null 2>&1; then
  echo "Docker is not running. Open Docker Desktop and try again."
  exit 1
fi

docker build -t waste-classifier:v1 .

if ! kind get clusters 2> /dev/null | grep -qx waste; then
  kind create cluster --name waste
fi
kind load docker-image waste-classifier:v1 --name waste

kubectl --context kind-waste apply -f kube-config/deployment.yaml -f kube-config/service.yaml
kubectl --context kind-waste rollout restart deployment/waste-classifier
kubectl --context kind-waste rollout status deployment/waste-classifier --timeout=120s

echo "API ready at http://localhost:8080/docs (Ctrl+C to stop)"
echo "To delete the cluster: kind delete cluster --name waste"
kubectl --context kind-waste port-forward service/waste-classifier 8080:80
