"""
Evaluation script for the CG Legal RAG.
Computes retrieval metrics (recall@k, MRR) and generation metrics (keyword hit).
"""
import json
import re
import sys
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Ensure project root is on path for module imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PROJECT_ROOT = Path(__file__).resolve().parents[2]

try:
    from src.retrieval.retriever import hybrid_search, detect_source_filter
except ImportError as e:
    print(f"Error importing required modules: {e}")
    def hybrid_search(*args, **kwargs) -> List[Dict]: return []
    def detect_source_filter(*args, **kwargs) -> str: return "none"

EVAL_SET_PATH = PROJECT_ROOT / "data/evaluation/eval_set.json"
RESULTS_PATH = PROJECT_ROOT / "data/evaluation/results.json"

# If the user expects the old law, accept the new law (and vice versa)
EQUIVALENT_ACTS = {
    "ipc": ["bns", "indian penal", "bharatiya nyaya"],
    "bns": ["ipc", "indian penal", "bharatiya nyaya"],
    "crpc": ["bnss", "criminal procedure", "bharatiya nagarik"],
    "bnss": ["crpc", "criminal procedure", "bharatiya nagarik"],
    "criminal_procedure": ["bnss", "bharatiya nagarik"],
    "iea": ["bsa", "evidence", "bharatiya sakshya"],
    "iea_1872": ["bsa", "evidence", "bharatiya sakshya"],
    "bsa": ["iea", "evidence", "bharatiya sakshya"],
}

def load_eval_set(path: Path) -> List[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[ERROR] Could not load eval set: {e}")
        sys.exit(1)

def _normalize(s: str | None) -> str:
    if not s:
        return ""
    return str(s).lower().replace("_", " ").replace("-", " ").strip()

def section_matches(retrieved_section: str | None, expected_section: str | None) -> bool:
    if not expected_section:
        return True 
    if not retrieved_section:
        return False 
    
    # Strip "(Part X)"
    r_clean = re.sub(r'\s*\(part\s*\d+\)', '', str(retrieved_section), flags=re.IGNORECASE)
    
    # Extract just the alphanumeric section number (e.g., "11(g)" -> "11", "302" -> "302")
    r_match = re.match(r'^(\d+[A-Z]?)', r_clean.strip().upper())
    e_match = re.match(r'^(\d+[A-Z]?)', str(expected_section).strip().upper())
    
    if not r_match or not e_match:
        return False
        
    r = r_match.group(1)
    e = e_match.group(1)
    
    # Match exact, or match sub-sections (e.g. retrieved 11, expected 11(g) -> pass)
    return r == e or r_clean.upper().startswith(e)

def source_matches(retrieved_source: str | None, expected_source: str | None) -> bool:
    if not expected_source:
        return True
    if not retrieved_source:
        return False 

    norm_expected = _normalize(expected_source)
    norm_retrieved = _normalize(retrieved_source)
    
    # Exact match
    if norm_expected in norm_retrieved:
        return True
        
    # Check equivalence (IPC vs BNS, CrPC vs BNSS)
    for base_act, equivalents in EQUIVALENT_ACTS.items():
        if base_act in norm_expected:
            for eq in equivalents:
                if eq in norm_retrieved:
                    return True
                    
    return False

def is_relevant(result: Dict[str, Any], expected_source: str | None, expected_section: str | None) -> bool:
    meta = result.get("metadata", {})
    src_ok = source_matches(meta.get("source"), expected_source)
    
    sec_val = meta.get("section") or meta.get("article") or meta.get("para") or ""
    sec_ok = section_matches(sec_val, expected_section)
    
    return src_ok and sec_ok

def recall_at_k(results: List[Dict], expected_source: str | None, expected_section: str | None, k: int) -> int:
    for r in results[:k]:
        if is_relevant(r, expected_source, expected_section):
            return 1 
    return 0

def reciprocal_rank(results: List[Dict], expected_source: str | None, expected_section: str | None) -> float:
    for i, r in enumerate(results):
        if is_relevant(r, expected_source, expected_section):
            return 1.0 / (i + 1)
    return 0.0

def run_retrieval_eval(eval_set: List[Dict], top_k: int = 20) -> Tuple[List[Dict], Dict]:
    rows: List[Dict] = []
    metrics: Dict[str, List[float]] = {
        "recall@1": [], "recall@3": [], "recall@5": [], "recall@10": [], "mrr": []
    }

    for item in eval_set:
        qid = item["id"]
        question = item["question"]
        expected_source = item.get("expected_source")
        expected_section = item.get("expected_section")

        if expected_source is None:
            print(f"[SKIP] {qid} — not-found test")
            rows.append({"id": qid, "question": question, "expected_source": None, 
                         "expected_section": None, "detected_filter": "N/A",
                         "recall@1": 0, "recall@3": 0, "recall@5": 0, "recall@10": 0, "mrr": 0.0, "top5": []})
            continue

        try:
            # Use exhaustive=True, but note that retriever.py now detects filters even in exhaustive mode!
            results = hybrid_search(question, top_k=top_k, exhaustive=True)
        except Exception as e:
            print(f"[ERROR] {qid}: {e}")
            continue

        detected_filter = detect_source_filter(question)

        r1 = recall_at_k(results, expected_source, expected_section, 1)
        r3 = recall_at_k(results, expected_source, expected_section, 3)
        r5 = recall_at_k(results, expected_source, expected_section, 5)
        r10 = recall_at_k(results, expected_source, expected_section, 10)
        mrr = reciprocal_rank(results, expected_source, expected_section)

        metrics["recall@1"].append(float(r1))
        metrics["recall@3"].append(float(r3))
        metrics["recall@5"].append(float(r5))
        metrics["recall@10"].append(float(r10))
        metrics["mrr"].append(mrr)

        top_sections = []
        for r in results[:5]:
            meta = r.get("metadata", {})
            top_sections.append({
                "source": meta.get("source", ""),
                "section": meta.get("section") or meta.get("article") or meta.get("para") or "",
                "snippet": r.get("text", "")[:100].replace("\n", " "),
                "match_type": r.get("match_type", ""),
            })

        rows.append({
            "id": qid, "question": question,
            "expected_source": expected_source, "expected_section": expected_section,
            "detected_filter": detected_filter,
            "recall@1": r1, "recall@3": r3, "recall@5": r5, "recall@10": r10, 
            "mrr": round(mrr, 3), "top5": top_sections,
        })

    print("\n===== RETRIEVAL METRICS =====")
    n = len(metrics["recall@1"])
    if n == 0: return rows, {}

    summary: Dict[str, Any] = {"total_evaluated": float(n)}
    for k in ["recall@1", "recall@3", "recall@5", "recall@10"]:
        sum_val = sum(metrics[k])
        avg = sum_val / n
        summary[k] = round(avg, 3)
        print(f"{k}: {avg:.3f}  ({int(sum_val)}/{n})")
    
    summary["mrr"] = round(sum(metrics["mrr"]) / n, 3)
    print(f"MRR: {summary['mrr']:.3f}")

    return rows, summary

def run_notfound_eval(eval_set: List[Dict]) -> List[Dict]:
    print("\n===== NOT-FOUND TESTS =====")
    try:
        from src.generation.generator import generate_answer
    except ImportError:
        return []

    rows: List[Dict] = []
    for item in eval_set:
        if item.get("expected_source") is not None: continue
        qid, question = item["id"], item["question"]
        try:
            answer_data, _ = generate_answer(question, top_k=5, verbose=False) 
            answer_text = answer_data.get("answer", "")
            passed = "not found" in answer_text.lower()
            print(f"[{'PASS' if passed else 'FAIL'}] {qid}: '{answer_text[:100]}...'")
            rows.append({"id": qid, "question": question, "answer": answer_text, "passed": passed})
        except Exception as e:
            print(f"[ERROR] {qid}: {e}")
    return rows

def save_results(retrieval_rows, summary, notfound_rows):
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "retrieval": retrieval_rows, "notfound": notfound_rows}, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Detailed results written to {RESULTS_PATH}")

def main():
    eval_set = load_eval_set(EVAL_SET_PATH)
    print(f"--- Starting Evaluation on {len(eval_set)} Questions ---")

    retrieval_rows, summary = run_retrieval_eval(eval_set, top_k=20)

    notfound_rows = run_notfound_eval(eval_set)

    save_results(retrieval_rows, summary, notfound_rows)

if __name__ == "__main__":
    main()