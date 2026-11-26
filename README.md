# 👁️ Real-Time Deep Learning Vision & Perception Service

[![Python 3.11](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Perception-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Tests-Passed-brightgreen)](tests/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](Dockerfile)

> **Production-grade AI Engineer portfolio project**: Real-time computer vision inference service engineered with **PyTorch**, **OpenCV**, and **FastAPI**. Features continuous frame perception, temporal multi-object tracking, 3D camera-frame spatial coordinate estimation, and semantic segmentation pixel masks.

---

## 💼 Recruiter & Hiring Manager Quick-Read

> **Resume Match (AppEvolve / Deep Learning Vision & Inference Service)**:  
> *"Built advanced perception models processing temporal sequences of camera frames to identify, track, and segment objects dynamically in real time. Designed optimized inference pipelines handling continuous video streams with minimal latency, translating sequential visual data into accurate spatial coordinates and pixel-level object boundaries."*

---

## 🏛️ Architecture & Endpoints

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/api/v1/detect` | `POST` | Real-time object detection with bounding boxes and spatial 3D coordinates |
| `/api/v1/track` | `POST` | Continuous temporal tracking across frame sequences with persistent IDs |
| `/api/v1/segment` | `POST` | Pixel-level semantic segmentation masks (drivable surface, obstacles) |
| `/health` | `GET` | Service telemetry and device acceleration health checks |

---

## ⚡ Quickstart

```bash
git clone https://github.com/Shoaib-Akhtarr/realtime-vision-perception-service.git
cd realtime-vision-perception-service

# Run tests
pytest -v tests/

# Start API service
uvicorn app.main:app --reload --port 8000
```
Interactive Swagger docs: `http://localhost:8000/docs`

---

## 👨‍💻 Author
**Shoaib Akhtar** — AI Engineer · [GitHub](https://github.com/Shoaib-Akhtarr) · [LinkedIn](https://www.linkedin.com/in/shoaib-akhtar-133103300/)
