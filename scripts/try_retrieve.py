"""
Test retrieval from the command line.
Usage: python scripts/try_retrieve.py "How does Auto Loader detect new files?"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from rag.retrieve import hybrid

if len(sys.argv) < 2:
    print('Usage: python scripts/try_retrieve.py "your question"')
    sys.exit(1)

q = " ".join(sys.argv[1:])
results = hybrid(q)

print(f"\nQuery: {q}\n")
for i, r in enumerate(results, 1):
    print(f"{i}. score={r['score']:.4f}  [{r['topic']}]")
    print(f"   url:     {r['url']}")
    print(f"   section: {r['section'] or '(top-level)'}")
    print()
