"""Blinded post-hoc semantic requests and fail-closed CPU-only Ollama execution.

Never changes references or candidate responses. A judge annotation is not ground
truth. Full denominators and raw incomplete/error outcomes are retained.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

from .io_utils import rows, load, save, write_rows

SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["correct", "incorrect"]}},
          "required": ["verdict"], "additionalProperties": False}
VERSION = "blind_raw_response_publisher_contract_cpu_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def request_for(label, raw, prompts):
    if not isinstance(raw, str):
        raise ValueError("Exact complete raw candidate string required")
    refusal = label["expected_response"] == "insufficient_evidence"
    body = {"question": label["question_text"],
            "reference_answer": json.loads(label["gold_json"]) if label.get("gold_json") else None,
            "expected_answer_type": label.get("answer_type"),
            "answer_normalization": label.get("answer_normalization"), "model_response": raw}
    messages = [{"role": "system", "content": prompts["refusal" if refusal else "answerable"]},
                {"role": "user", "content": json.dumps(body, ensure_ascii=False)}]
    return {"request_id": digest(messages), "messages": messages,
            "stratum": "refusal" if refusal else "answerable",
            "question_sort_key": digest(label["question_text"])}


def export(prepared, publisher_labels, executions, destination, prompts):
    destination = Path(destination)
    if destination.exists():
        raise ValueError("New blinded export destination required")
    labels = rows(Path(prepared) / "labels.jsonl")
    source = rows(publisher_labels)
    by_label = {x["id"]: x for x in labels}
    by_source = {x["item_id"]: x for x in source}
    if len(labels) != 379 or len(by_label) != 379 or len(by_source) != len(source) or set(by_label) != set(by_source):
        raise ValueError("Exact complete379 publisher/frozen question population required")
    for ident, label in by_label.items():
        original = by_source[ident]
        reference = json.loads(original["gold_json"]) if original.get("gold_json") else None
        if label["reference"] != reference or label["expected_abstention"] != (original["expected_response"] == "insufficient_evidence"):
            raise ValueError("Frozen reference or refusal label drift")
        if label["label_origin"] != "publisher_annotations":
            raise ValueError("Publisher labels only")
    requests, mapping, inputs = {}, [], {str(publisher_labels): file_sha(publisher_labels),
                                        str(Path(prepared)/"labels.jsonl"): file_sha(Path(prepared)/"labels.jsonl")}
    for model, execution in executions.items():
        execution = Path(execution)
        complete = load(execution / "complete.json")
        if complete.get("actual_run") is not True or complete.get("pilot") is not False:
            raise ValueError("Full actual reader execution only; no pilot")
        inputs[str(execution / "predictions.jsonl")] = file_sha(execution / "predictions.jsonl")
        selected = [r for r in rows(execution / "predictions.jsonl") if r["arm"] in ("p00", "p11")]
        expected = {(i, a, m) for i in by_label for a in ("p00", "p11") for m in ("free", "json")}
        identities = [(r["id"], r["arm"], r["mode"]) for r in selected]
        if len(identities) != len(set(identities)) or set(identities) != expected:
            raise ValueError("Missing/duplicate/foreign primary answer cell")
        for row in selected:
            if row.get("origin") != "actual_run" or row.get("model") != model or row.get("dataset") != "voxmem":
                raise ValueError("Wrong reader/result provenance")
            request = request_for(by_source[row["id"]], row["raw"], prompts)
            rid = request["request_id"]
            if rid in requests and requests[rid] != request:
                raise ValueError("Content hash collision")
            requests[rid] = request
            mapping.append({"request_id": rid, "id": row["id"], "model": model, "arm": row["arm"], "mode": row["mode"],
                            "stratum": request["stratum"], "group_id": by_label[row["id"]]["group_id"],
                            "evidence_type": by_label[row["id"]]["evidence_type"], "raw_sha256": hashlib.sha256(row["raw"].encode()).hexdigest()})
    if set(executions) != {"small", "strong"} or len(mapping) != 3032:
        raise ValueError("Both full readers and3032 primary cells required")
    destination.mkdir(parents=True)
    ordered = sorted(requests.values(), key=lambda r: (r["question_sort_key"], r["request_id"]))
    write_rows(destination / "blind_requests.jsonl", ordered)
    write_rows(destination / "private_condition_mapping.jsonl", sorted(mapping, key=lambda x: (x["model"], x["id"], x["arm"], x["mode"])))
    contract = {"version": VERSION, "posthoc_on_exposed_questions": True, "primary_cells": len(mapping), "questions": 379,
                "unique_requests": len(ordered), "source_hashes": inputs, "prompts": prompts,
                "blind_request_file_sha256": file_sha(destination / "blind_requests.jsonl"),
                "mapping_file_sha256": file_sha(destination / "private_condition_mapping.jsonl"),
                "candidate_representation": "unmodified complete raw model response", "model_annotations_not_ground_truth": True,
                "official_benchmark_leaderboard_score": False, "missing_judgments_retained_in_denominator": True,
                "gpu_used": False, "analysis_code_sha256": file_sha(__file__)}
    save(destination / "export_contract.json", contract)
    return contract


def verdict(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate judge key")
            result[key] = value
        return result
    value = json.loads(raw, object_pairs_hook=unique)
    if value not in ({"verdict": "correct"}, {"verdict": "incorrect"}):
        raise ValueError("Judge schema mismatch")
    return value["verdict"] == "correct"


class CpuOllama:
    def __init__(self, model, expected_digest, endpoint="http://127.0.0.1:11435"):
        if endpoint != "http://127.0.0.1:11435":
            raise ValueError("Only the isolated loopback CPU service is accepted")
        self.model, self.expected_digest, self.endpoint = model, expected_digest, endpoint
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        inventory = self.call("tags")
        found = [x for x in inventory["models"] if x["name"] == model]
        if len(found) != 1 or found[0]["digest"] != expected_digest:
            raise ValueError("Model digest differs from frozen inventory")
        self.metadata = found[0]
        self.version = self.call("version")
        self.check_cpu(allow_empty=True)

    def call(self, endpoint, payload=None, timeout=120):
        request = urllib.request.Request(self.endpoint + "/api/" + endpoint,
            data=None if payload is None else json.dumps(payload, ensure_ascii=False).encode(),
            headers={} if payload is None else {"Content-Type": "application/json"})
        with self.opener.open(request, timeout=timeout) as reply:
            return json.load(reply)

    def check_cpu(self, allow_empty=False):
        loaded = self.call("ps")["models"]
        if not loaded and not allow_empty:
            raise ValueError("No loaded CPU runner receipt")
        for model in loaded:
            if model.get("size_vram") != 0 or model.get("digest") != self.expected_digest:
                raise ValueError("Unexpected runner or GPU allocation; stop evaluation")
        return loaded

    def generate(self, request):
        payload = {"model": self.model, "messages": request["messages"], "stream": False,
                   "format": SCHEMA, "keep_alive": "10m",
                   "options": {"num_gpu": 0, "num_thread": 4, "num_ctx": 4096, "num_predict": 32,
                               "temperature": 0, "seed": 42}}
        if "thinking" in getattr(self, "metadata", {}).get("capabilities", []):
            payload["think"] = False
        began = time.perf_counter()
        reply = self.call("chat", payload, timeout=300)
        elapsed = time.perf_counter() - began
        raw = reply.get("message", {}).get("content", "")
        result = {"request_id": request["request_id"], "raw": raw, "correct": None,
                  "reply": reply, "elapsed_seconds": elapsed, "options": payload["options"],
                  "model_digest": self.expected_digest, "origin": "actual_local_model_judgment",
                  "ground_truth": False, "hardware_ok": False}
        # Check actual placement for every request, not just a requested CPU flag.
        try:
            result["cpu_runner_receipt"] = self.check_cpu()
            result["hardware_ok"] = True
        except ValueError as exc:
            result["error"] = str(exc)
            return result
        if reply.get("done") is not True or reply.get("done_reason") != "stop":
            result["error"] = "Incomplete or token-truncated judge response"
            return result
        try:
            result["correct"] = verdict(raw)
        except ValueError as exc:
            result["error"] = str(exc)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--publisher-labels", required=True)
    parser.add_argument("--small-execution", required=True)
    parser.add_argument("--strong-execution", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    evaluation = Path("data/multisession_public/voxmem/evaluation")
    prompts = {k: (evaluation / name).read_text(encoding="utf-8") for k, name in
               (("answerable", "answerable_judge_prompt.txt"), ("refusal", "ar_judge_prompt.txt"))}
    contract = export(args.prepared, args.publisher_labels, {"small": args.small_execution, "strong": args.strong_execution}, args.destination, prompts)
    print(json.dumps({k: contract[k] for k in ("primary_cells", "questions", "unique_requests", "gpu_used")}))


if __name__ == "__main__":
    main()
