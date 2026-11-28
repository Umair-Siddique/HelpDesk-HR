"""Build / update the policy vector index.

    python -m app.rag.ingest           # incremental: only new or changed documents
    python -m app.rag.ingest --force   # re-embed everything
"""

import argparse
import json

from app.rag.service import get_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest policy documents into the vector index")
    parser.add_argument("--force", action="store_true", help="re-embed all documents")
    args = parser.parse_args()
    report = get_index().ingest(force=args.force)
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
