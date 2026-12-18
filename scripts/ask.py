"""
Run the RAG pipeline from the command line.
Usage: python scripts/ask.py "question" [--mode hybrid|dense]
"""
import sys
import argparse
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from rag.graph import graph

parser = argparse.ArgumentParser()
parser.add_argument("question", nargs="+")
parser.add_argument("--mode", default="hybrid", choices=["hybrid", "dense"])
args = parser.parse_args()

q = " ".join(args.question)
print(f"\nQ: {q}  [mode={args.mode}]\n{'-' * 60}")

t0 = time.time()
result = graph.invoke({"question": q, "mode": args.mode})
latency = time.time() - t0

print(result["answer"])
print(f"\nLatency: {latency:.1f}s")
