"""Retrieval evaluation for the RAG pipeline. No Google API key is needed."""

import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv

from main import build_retrieval_resources


# build_prompt() in main.py sends at most this many characters of each chunk.
PROMPT_EXCERPT_LIMIT = 1200


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def source_name(doc) -> str:
    return os.path.basename(doc.metadata.get("source", ""))


def score_case(case: dict, docs: list) -> dict:
    sources = [source_name(doc) for doc in docs]
    expected = set(case["expected_sources"])

    first_rank = next(
        (rank for rank, name in enumerate(sources, start=1) if name in expected),
        None,
    )

    found_evidence = [
        any(
            source_name(doc) == item["source"]
            and item["text"] in normalize(doc.page_content[:PROMPT_EXCERPT_LIMIT])
            for doc in docs
        )
        for item in case["evidence"]
    ]

    return {
        "sources": sources,
        "hit_at_1": float(first_rank == 1),
        "hit_at_k": float(first_rank is not None),
        "reciprocal_rank": 1.0 / first_rank if first_rank else 0.0,
        "source_recall": len(expected & set(sources)) / len(expected),
        "evidence_recall": sum(found_evidence) / len(found_evidence),
        "passed": expected <= set(sources) and all(found_evidence),
    }


def summarize(results: list) -> dict:
    metrics = [
        "hit_at_1",
        "hit_at_k",
        "reciprocal_rank",
        "source_recall",
        "evidence_recall",
        "passed",
    ]
    return {
        "count": len(results),
        **{m: sum(r[m] for r in results) / len(results) for m in metrics},
    }


def print_table(title: str, rows: dict):
    print(f"\n{title}")
    print("=" * 86)
    print(
        f"{'Group':<20}{'N':>4}{'Hit@1':>10}{'Hit@k':>10}{'MRR':>10}"
        f"{'SrcRec':>10}{'EvidRec':>10}{'Pass':>10}"
    )
    for name, s in rows.items():
        print(
            f"{name:<20}{s['count']:>4}{s['hit_at_1']:>10.1%}{s['hit_at_k']:>10.1%}"
            f"{s['reciprocal_rank']:>10.3f}{s['source_recall']:>10.1%}"
            f"{s['evidence_recall']:>10.1%}{s['passed']:>10.1%}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="eval_dataset.json")
    parser.add_argument("--output", help="Write detailed results to this JSON file")
    parser.add_argument("--verbose", action="store_true", help="Print every question")
    args = parser.parse_args()

    load_dotenv()
    docs_path = os.getenv("DOCS_PATH", "docs")
    cases = json.loads(Path(args.dataset).read_text(encoding="utf-8"))

    print("Building retrieval resources...")
    retriever, reranker = build_retrieval_resources(docs_path)

    stages = {"Hybrid retrieval": [], "After reranking": []}
    unanswerable = []
    details = []

    for case in cases:
        query = case["query"]
        candidates = retriever.get_relevant_documents(query)
        final = reranker.get_relevant_documents(query, candidates)

        if case["category"] == "unanswerable":
            unanswerable.append(len(final))
            details.append({
                "id": case["id"],
                "query": query,
                "sources": [source_name(d) for d in final],
            })
            continue

        before = score_case(case, candidates)
        after = score_case(case, final)

        for stage, result in zip(stages, (before, after)):
            stages[stage].append({**result, "category": case["category"]})

        details.append({"id": case["id"], "query": query, **after})

        if args.verbose or not after["passed"]:
            status = "PASS" if after["passed"] else "FAIL"
            print(f"\n[{status}] {case['id']}: {query}")
            print(f"  Expected: {case['expected_sources']}")
            print(f"  Retrieved: {after['sources']}")

    summaries = {}

    for stage, results in stages.items():
        if not results:
            continue

        rows = {"all answerable": summarize(results)}

        for category in sorted({r["category"] for r in results}):
            rows[category] = summarize(
                [r for r in results if r["category"] == category]
            )

        summaries[stage] = rows
        print_table(stage, rows)

    if unanswerable:
        empty = sum(1 for n in unanswerable if n == 0)
        print(
            f"\nUnanswerable questions: {len(unanswerable)}; "
            f"no context returned for {empty}; "
            f"average chunks returned: {sum(unanswerable) / len(unanswerable):.2f}"
        )

    if args.output:
        Path(args.output).write_text(
            json.dumps({"summary": summaries, "cases": details}, indent=2),
            encoding="utf-8",
        )
        print(f"\nDetailed results written to {args.output}")


if __name__ == "__main__":
    main()
