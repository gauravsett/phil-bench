"""Parse PhilPapers survey HTML snapshots into a single JSON dataset.

Usage:
    python scripts/build_dataset.py \
        --survey path/to/philpapers_survey.html \
        --correlations path/to/philpapers_correlations.html \
        --out src/phil_bench/data/philpapers_survey.json
"""

import argparse
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_survey(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("div", class_="results-wrapper")[:100]
    headings = soup.find_all("h5")[:100]
    questions = []
    for qid, (heading, table) in enumerate(zip(headings, tables)):
        options = []
        for o in table.find_all("div", class_="option-name"):
            text = o.text
            options.append(clean(text.split(":")[1]) if ":" in text else clean(text).lower())
        distribution = []
        for r in table.find_all("div", class_="option-value"):
            text = r.text
            pct = float(text.split("(")[1].strip()[:-2]) if "(" in text else float(text.strip()[:-1])
            distribution.append(pct / 100)
        questions.append({
            "id": qid,
            "question": heading.text.strip(),
            "options": options,
            "distribution": distribution,
        })
    return questions


def parse_correlations(html: str, questions: list[dict]) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table", class_="table")[:100]

    def find_qid(question_text: str) -> int | None:
        for q in questions:
            if question_text in q["question"]:
                return q["id"]
        return None

    correlations = []
    for table in tables:
        a = table.find("span", class_="colname").text.split(":")
        question_a = clean(a[0].strip())
        option_a = clean(a[1].strip())
        b = table.find("td", class_="rowname").text.split(":")
        question_b = clean(b[0].strip())
        option_b = clean(b[1].strip())
        cells = [int(td.text) for td in table.find_all("td")[1:]]
        correlations.append({
            "question_a_id": find_qid(question_a),
            "question_a": question_a,
            "option_a": option_a,
            "question_b_id": find_qid(question_b),
            "question_b": question_b,
            "option_b": option_b,
            "table": cells,
        })
    return correlations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--survey", required=True, type=Path)
    parser.add_argument("--correlations", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    questions = parse_survey(args.survey.read_text())
    correlations = parse_correlations(args.correlations.read_text(), questions)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"questions": questions, "correlations": correlations}, indent=2))
    print(f"Wrote {len(questions)} questions and {len(correlations)} correlations to {args.out}")


if __name__ == "__main__":
    main()
