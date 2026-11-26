"""CPU judge v2: retain an obtained model reply even if placement lookup fails.

The audited v1 module and all prior snapshots are deliberately unchanged.
"""
import time
from .revision_semantic_judge import CpuOllama, SCHEMA, verdict


class CpuOllamaV2(CpuOllama):
    def generate(self, request):
        payload = {"model": self.model, "messages": request["messages"], "stream": False,
                   "format": SCHEMA, "keep_alive": "10m",
                   "options": {"num_gpu": 0, "num_thread": 4, "num_ctx": 4096,
                               "num_predict": 32, "temperature": 0, "seed": 42}}
        if "thinking" in getattr(self, "metadata", {}).get("capabilities", []):
            payload["think"] = False
        began = time.perf_counter()
        reply = self.call("chat", payload, timeout=300)
        raw = reply.get("message", {}).get("content", "")
        result = {"request_id": request["request_id"], "raw": raw, "correct": None,
                  "reply": reply, "elapsed_seconds": time.perf_counter() - began,
                  "options": payload["options"], "model_digest": self.expected_digest,
                  "origin": "actual_local_model_judgment", "ground_truth": False,
                  "hardware_ok": False, "backend_version": "cpu_v2_retain_obtained_reply"}
        try:
            result["cpu_runner_receipt"] = self.check_cpu()
            result["hardware_ok"] = True
        except Exception as exc:
            result["error"] = "Placement verification failed: " + type(exc).__name__
            result["error_type"] = type(exc).__name__
            return result
        if reply.get("done") is not True or reply.get("done_reason") != "stop":
            result["error"] = "Incomplete or token-truncated judge response"
            return result
        try:
            result["correct"] = verdict(raw)
        except ValueError as exc:
            result["error"] = str(exc)
        return result
