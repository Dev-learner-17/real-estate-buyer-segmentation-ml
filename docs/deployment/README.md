# Parcl Enterprise Deployment Guide

## 1. Docker Compose (Recommended for On-Prem / Standard Cloud)
Deploy both the Streamlit frontend and FastAPI backend together using Docker Compose.

```bash
docker-compose up --build -d
```
- **Streamlit**: http://localhost:8501
- **FastAPI**: http://localhost:8000/docs

## 2. Streamlit Cloud
If deploying only the frontend to Streamlit Community Cloud:
1. Push this repository to GitHub.
2. Link your Streamlit Cloud account to the repo.
3. Set the Main file path to `app.py`.
4. Add the `auth/users.yaml` secrets (or inject via Streamlit Secrets Manager).
5. Deploy.

## 3. Azure App Service
1. Create a new Azure App Service (Web App for Containers).
2. Point the image source to your Docker Hub or ACR registry containing the multi-stage `Dockerfile`.
3. Set the `WEBSITES_PORT` environment variable to `8501`.
4. Configure persistent storage mounts for `logs/` and `monitoring/`.

## 4. AWS ECS (Fargate)
1. Push the Docker image to ECR.
2. Create a Fargate Task Definition mapping port 8501.
3. Configure an Application Load Balancer to route 443 -> 8501.
4. Inject `users.yaml` via AWS Secrets Manager using a custom startup script if needed.
