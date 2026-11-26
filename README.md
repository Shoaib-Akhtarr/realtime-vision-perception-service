# 👁️ Real-Time Vision Perception Service

> **Status: Experimental Perception Baseline (Secondary Repo)**  
> For core Forward-Deployed AI Systems & Reliability flagships, see:  
> 1. [`corrective-rag-agent`](https://github.com/Shoaib-Akhtarr/corrective-rag-agent) — Temporal Claim-Diff & Neural NLI RAG  
> 2. [`rag-evaluation-benchmark-harness`](https://github.com/Shoaib-Akhtarr/rag-evaluation-benchmark-harness) — Adversarial Prompt-Injection Red-Team & SQLite Registry  
> 3. [`unified-enterprise-rag-platform`](https://github.com/Shoaib-Akhtarr/unified-enterprise-rag-platform) — Full-Stack Next.js + FastAPI + Qdrant FDE Control Plane

FastAPI inference prototype running a 3-layer PyTorch `PerceptionCNN` (`artifacts/perception_cnn.pt`) trained on synthetic 32x32 geometric ROI patches to benchmark CPU inference latency (~104 FPS).

```bash
python training/train_vision_cnn.py
pytest -v tests/
uvicorn app.main:app --port 8000
```
