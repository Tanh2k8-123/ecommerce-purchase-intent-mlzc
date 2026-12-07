# Cloud & Kubernetes Deployment Guide

This service is lightweight enough (~256–512 MB RAM) to deploy on **Render.com Free Tier**, **Hugging Face Spaces (Docker)**, or a **Kubernetes cluster** (local Kind / Docker Desktop K8s or managed cloud K8s).

---

## Option A — Deploy Free on Render.com (Docker Web Service)

1. Push this repository to GitHub.
2. Sign in to [Render](https://render.com/) → **New +** → **Web Service** → select your GitHub repo.
3. Configure:
   * **Runtime:** `Docker`
   * **Instance Type:** `Free` (512 MB RAM — plenty for our LightGBM/XGBoost tabular model!)
   * **Health Check Path:** `/health`
   * *(Render automatically injects `PORT`, which our `Dockerfile` honors via `${PORT:-7860}`.)*
4. Click **Create Web Service** and verify once live:
   ```bash
   uv run python test.py --url https://<your-service>.onrender.com
   ```
5. **Teardown:** Go to *Settings → Delete Web Service* when done (Free tier costs \$0).

---

## Option B — Deploy Free on Hugging Face Spaces (Docker SDK)

1. Create a new public Space on [Hugging Face](https://huggingface.co/) with **SDK = Docker (Blank)** and **CPU basic (Free)**.
2. Prepend YAML metadata to the Space's `README.md`:
   ```yaml
   ---
   title: E-Commerce Purchase Intent API
   emoji: 🛒
   colorFrom: blue
   colorTo: green
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```
3. Push directly (all artifacts are `< 5 MB`, no Git LFS needed!):
   ```bash
   git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/ecommerce-purchase-intent-api
   git push hf main
   ```
4. Test live endpoint & Swagger UI at `https://<YOUR_HF_USERNAME>-ecommerce-purchase-intent-api.hf.space/docs`.

---

## Option C — Deploy to Kubernetes (Kind / Docker Desktop K8s — Module 10)

All manifests live under [`k8s/`](../k8s/) (`deployment.yaml`, `service.yaml`, `hpa.yaml`).

### 1. Build Docker Image & Load into Local Cluster
```bash
docker build -t purchase-intent-api:latest .

# If using Kind:
kind create cluster --name mlzc-capstone2
kind load docker-image purchase-intent-api:latest --name mlzc-capstone2
```
*(If using Docker Desktop Kubernetes, the locally built image is already available with `imagePullPolicy: IfNotPresent`.)*

### 2. Apply Manifests & Wait for Ready Pods
```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml

kubectl rollout status deployment/purchase-intent-api
kubectl get pods,svc,hpa
```

### 3. Port-Forward & Test Live Kubernetes Service
```bash
kubectl port-forward service/purchase-intent-service 7860:80

# In another terminal:
uv run python test.py --url http://localhost:7860
```

### 4. Cleanup / Teardown
```bash
kubectl delete -f k8s/
# If using Kind:
kind delete cluster --name mlzc-capstone2
```

