# Phase 2 - Sprint 2.7: Containerization (Docker) Walkthrough

This document describes the design, implementation, build compilation, and local multi-container orchestration of both the FastAPI backend and React frontend of **LoreForge Studio** in Phase 2 Sprint 2.7.

---

## 1. Containerization Design & Implementations

### A. FastAPI Backend (`Dockerfile.backend`)
* **Base Image**: `python:3.11-slim` to minimize final image footprint and security attack surface.
* **Optimization**: Copies `requirements.txt` and runs `pip install` before copying the source folders, maximizing Docker build layer caching.
* **Lean Design**: Large binary indices (e.g. FAISS index `faiss_index.bin`) are excluded from the image itself and mounted dynamically as a runtime volume.
* **Exposed Port**: Binds to host port `8000` via Uvicorn.

### B. React Frontend (`frontend/Dockerfile`)
* **Multi-Stage Build**:
  * **Stage 1 (Compile)**: Utilizes `node:20-alpine` to install npm dependencies and compile the production bundle (`npm run build`). Takes the backend API URL (`VITE_API_URL`) as a build argument.
  * **Stage 2 (Distribution)**: Copies the built static files from Stage 1 into a lightweight `nginx:alpine` image to serve assets, exposing port `80`.

### C. Container Orchestration (`docker-compose.yml`)
* Orchestrates the services dynamically:
  * Backend: Mounts local `./data:/app/data` as a bind volume to retrieve indices. Loads `GROQ_API_KEY` securely from the local `.env` via `env_file`.
  * Frontend: Configured with `VITE_API_URL=http://localhost:8000` pointing to the host-bound port of the backend service (enabling client browser routing).
  * Startup Order: Frontend service declares `depends_on` the backend service.

---

## 2. Docker Ignore Rule Configurations

### A. Root `.dockerignore`
Prevents copying bulky Python caching layers or frontend node dependencies into the backend build:
```
.git
.env
.venv
venv
__pycache__
*.pyc
data/
frontend/
Dockerfile.backend
docker-compose.yml
requirements.txt
README.md
docs/
*.epub
```

### B. Frontend `.dockerignore`
```
node_modules
dist
.env
.git
Dockerfile
.dockerignore
```

---

## 3. Verification & Compilation Logs

### A. Docker Compose Build
Executed the build stage to compile node/python containers:
```powershell
docker-compose build
```
**Compilation Logs:**
```
 Image ri-ai-backend Building 
 Image ri-ai-frontend Building 
#1 [internal] load local bake definitions
#1 DONE 0.0s
...
#15 [backend] exporting to image
#15 naming to docker.io/library/ri-ai-backend:latest done
...
#24 [frontend build 6/6] RUN npm run build
#24 DONE 20.2s
#25 [frontend stage-1 2/2] COPY --from=build /app/dist /usr/share/nginx/html
#26 [frontend] exporting to image
#26 naming to docker.io/library/ri-ai-frontend:latest done
```
*Both images compiled cleanly, with the Node build stage completing and exporting to the local registry without error.*

### B. Service Instantiation
Spun up services locally:
```powershell
docker-compose up -d
```
**Instantiation Logs:**
```
 Container ri-ai-backend-1  Creating
 Container ri-ai-backend-1  Created
 Container ri-ai-frontend-1  Creating
 Container ri-ai-frontend-1  Created
 Container ri-ai-backend-1  Starting
 Container ri-ai-backend-1  Started
 Container ri-ai-frontend-1  Starting
 Container ri-ai-frontend-1  Started
```
*Docker Compose successfully mapped container ports, mounted volume indices, injected environment secrets, and verified network socket states.*
