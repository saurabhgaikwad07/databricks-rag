"""
Evaluation runner.
Usage: python eval/run_eval.py --modes dense,hybrid
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from langchain_openai import ChatOpenAI

import config
from rag.graph import graph

ROOT = Path(__file__).parent.parent
QUESTIONS_PATH = Path(__file__).parent / "questions.csv"
RESULTS_CSV = Path(__file__).parent / "results.csv"
RESULTS_MD = Path(__file__).parent / "results.md"

JUDGE_SYSTEM = """\
You are evaluating whether an AI answer is faithful to its cited source chunks.
Answer YES if every factual claim is directly supported by the provided chunks.
Answer NO if any claim goes beyond or contradicts the chunks.
First line: YES or NO. Second line: one-sentence reason.\
"""

JUDGE_HUMAN = """\
Question: {question}

Answer (ignore the Sources list at the end): {answer}

Source chunks:
{chunks}\
"""


def judge_faithfulness(question: str, answer: str, chunks: list[dict]) -> tuple[bool, str]:
    if not chunks:
        return False, "no chunks provided"
    formatted = "\n\n".join(
        f"[{i + 1}] {c['text'][:600]}" for i, c in enumerate(chunks)
    )
    llm = ChatOpenAI(
        model=config.JUDGE_MODEL or config.CHAT_MODEL or "openai/gpt-4o-mini",
        api_key=config.OPENROUTER_API_KEY,
        base_url=config.OPENROUTER_BASE_URL,
        temperature=0,
    )
    resp = llm.invoke([
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": JUDGE_HUMAN.format(
            question=question, answer=answer, chunks=formatted
        )},
    ])
    lines = resp.content.strip().splitlines()
    verdict = lines[0].strip().upper().startswith("YES") if lines else False
    reason = lines[1].strip() if len(lines) > 1 else lines[0] if lines else ""
    return verdict, reason


def is_refusal(answer: str) -> bool:
    return answer.strip().startswith("I couldn't find")


def run_mode(mode: str, questions: list[dict]) -> list[dict]:
    rows = []
    for q in questions:
        qid = q["id"]
        question = q["question"]
        expected_url = q["expected_url"]
        answerable = q["answerable"].strip().lower() == "true"

        t0 = time.time()
        try:
            result = graph.invoke({"question": question, "mode": mode})
        except Exception as exc:
            print(f"  {qid} [{mode}]  ERROR: {exc}")
            rows.append({
                "id": qid, "question": question, "mode": mode,
                "hit": False, "faithful": None, "refusal_correct": None,
                "latency_s": round(time.time() - t0, 2), "error": str(exc),
                "answer": "", "judge_reason": "",
            })
            continue
        latency = round(time.time() - t0, 2)

        answer = result.get("answer", "")
        chunks = result.get("graded_chunks") or result.get("chunks") or []
        retrieved_urls = {c["url"] for c in result.get("chunks", [])}

        # Hit: expected_url in retrieved top-6
        hit = bool(expected_url) and (expected_url in retrieved_urls)

        # Faithfulness: only for answered answerable questions
        refused = is_refusal(answer)
        faithful = None
        judge_reason = ""
        if answerable and not refused:
            faithful, judge_reason = judge_faithfulness(question, answer, chunks)
        elif not answerable and refused:
            faithful = None  # N/A

        # Refusal correctness
        refusal_correct = None
        if not answerable:
            refusal_correct = refused

        rows.append({
            "id": qid,
            "question": question,
            "mode": mode,
            "hit": hit,
            "faithful": faithful,
            "refusal_correct": refusal_correct,
            "latency_s": latency,
            "error": "",
            "answer": answer[:300],
            "judge_reason": judge_reason,
        })
        print(
            f"  {qid} [{mode}]  hit={hit}  faithful={faithful}  "
            f"refusal_correct={refusal_correct}  {latency}s"
        )

    return rows


def summarise(rows: list[dict], mode: str) -> dict:
    mode_rows = [r for r in rows if r["mode"] == mode]
    answerable = [r for r in mode_rows if r["refusal_correct"] is None and r["faithful"] is not None]
    unanswerable = [r for r in mode_rows if r["refusal_correct"] is not None]
    hittable = [r for r in mode_rows if r["hit"] is not None]

    hit_rate = sum(r["hit"] for r in hittable) / len(hittable) if hittable else 0
    faith_rate = sum(r["faithful"] for r in answerable) / len(answerable) if answerable else 0
    refusal_acc = sum(r["refusal_correct"] for r in unanswerable) / len(unanswerable) if unanswerable else 0
    latencies = [r["latency_s"] for r in mode_rows if r["latency_s"] is not None]
    median_lat = statistics.median(latencies) if latencies else 0

    return {
        "mode": mode,
        "hit_rate": round(hit_rate * 100, 1),
        "faithfulness_pct": round(faith_rate * 100, 1),
        "refusal_accuracy": round(refusal_acc * 100, 1),
        "median_latency_s": round(median_lat, 1),
        "n": len(mode_rows),
    }


def worst_failures(rows: list[dict], mode: str, n: int = 3) -> list[dict]:
    mode_rows = [r for r in rows if r["mode"] == mode]
    failures = [
        r for r in mode_rows
        if r["hit"] is False
        or r["faithful"] is False
        or r["refusal_correct"] is False
    ]
    return failures[:n]


def write_results_md(summaries: list[dict], all_rows: list[dict], modes: list[str]):
    lines = ["# Eval Results\n"]

    # Summary table
    lines.append("## Summary\n")
    lines.append("| Mode | Hit Rate | Faithfulness | Refusal Acc | Median Latency |")
    lines.append("|------|----------|--------------|-------------|----------------|")
    for s in summaries:
        lines.append(
            f"| {s['mode']} | {s['hit_rate']}% | {s['faithfulness_pct']}% "
            f"| {s['refusal_accuracy']}% | {s['median_latency_s']}s |"
        )

    # Worst failures per mode
    for mode in modes:
        failures = worst_failures(all_rows, mode)
        if not failures:
            continue
        lines.append(f"\n## Worst failures — {mode}\n")
        for r in failures:
            cause = []
            if not r["hit"]:
                cause.append("retrieval miss")
            if r["faithful"] is False:
                cause.append(f"faithfulness: {r['judge_reason']}")
            if r["refusal_correct"] is False:
                cause.append("incorrect refusal")
            lines.append(f"**{r['id']}** {r['question']}")
            lines.append(f"- Cause: {'; '.join(cause) or 'unknown'}")
            lines.append(f"- Answer: {r['answer'][:200]}\n")

    RESULTS_MD.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {RESULTS_MD}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", default="dense,hybrid")
    args = parser.parse_args()
    modes = [m.strip() for m in args.modes.split(",")]

    with open(QUESTIONS_PATH, newline="") as f:
        questions = list(csv.DictReader(f))

    print(f"Running eval: {len(questions)} questions × {modes} modes\n")

    all_rows: list[dict] = []
    for mode in modes:
        print(f"--- mode: {mode} ---")
        all_rows.extend(run_mode(mode, questions))

    # Write CSV
    fieldnames = ["id", "question", "mode", "hit", "faithful", "refusal_correct",
                  "latency_s", "answer", "judge_reason", "error"]
    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Wrote {RESULTS_CSV}")

    summaries = [summarise(all_rows, m) for m in modes]
    write_results_md(summaries, all_rows, modes)

    print("\n=== Summary ===")
    for s in summaries:
        print(
            f"{s['mode']:12}  hit={s['hit_rate']}%  faithful={s['faithfulness_pct']}%  "
            f"refusal={s['refusal_accuracy']}%  median_lat={s['median_latency_s']}s"
        )


if __name__ == "__main__":
    main()
