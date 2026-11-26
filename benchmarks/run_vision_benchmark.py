import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.vision.detector import detector


def main():
    # Warmup
    detector.detect()
    latencies = []
    for _ in range(50):
        t0 = time.perf_counter()
        dets = detector.detect()
        latencies.append((time.perf_counter() - t0) * 1000)

    avg_ms = round(sum(latencies) / len(latencies), 3)
    fps = round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0.0

    train_metrics = json.load(open(os.path.join(ROOT, "benchmarks", "training_metrics.json"), "r", encoding="utf-8"))
    report = {
        "model": train_metrics["model"],
        "val_accuracy": train_metrics["val_accuracy"],
        "avg_cpu_inference_ms": avg_ms,
        "estimated_cpu_fps": fps,
        "sample_detections": dets,
    }
    with open(os.path.join(ROOT, "benchmarks", "benchmark_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md = (
        "# Real-Time Vision Perception Benchmark\n\n"
        f"- **Model:** {report['model']}\n"
        f"- **Validation Accuracy:** **{report['val_accuracy']*100:.1f}%**\n"
        f"- **CPU Inference Latency:** **{avg_ms} ms/frame** (~{fps} FPS)\n"
    )
    with open(os.path.join(ROOT, "benchmarks", "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
