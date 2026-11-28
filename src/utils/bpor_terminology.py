import json
import re

from pathlib import Path
from collections import defaultdict

import logging

logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class BPoRTerminology:

    def __init__(self, terminology_path=None):

        self.terminology_path = Path(
            terminology_path
            or PROJECT_ROOT
            / "data"
            / "terminology"
            / "bpor_terminology.json"
        )

        self.category_index = {}
        self.condition_index = defaultdict(list)

        self.load_terminology()

    @staticmethod
    def normalise(text):
        return str(text).strip().lower()

    def load_terminology(self):

        with self.terminology_path.open(
            "r", encoding="utf-8"
        ) as file:
            terminology = json.load(file)

        for entry in terminology["categories"]:

            category = self.normalise(
                entry["canonical_term"]
            )

            self.category_index[category] = entry

            for condition in entry["associated_conditions"]:

                term = self.normalise(condition["term"])

                self.condition_index[term].append({
                    "category": category,
                    "relationship": "classified_under",
                    "study_count": condition["study_count"]
                })

        logger.info(
            "BPoR terminology loaded successfully"
        )

        logger.debug(
            "Categories: %s | Conditions: %s",
            len(self.category_index),
            len(self.condition_index)
        )

    def lookup_condition(self, term):

        term = self.normalise(term)

        if term not in self.condition_index:
            return None

        return {
            "matched_term": term,
            "semantic_type": "clinical_condition",
            "match_type": "exact",
            "associated_categories": sorted(
                self.condition_index[term],
                key=lambda item: item["study_count"],
                reverse=True
            ),
            "source": "BPoR"
        }

    def lookup_category(self, term):

        term = self.normalise(term)

        if term not in self.category_index:
            return None

        category = self.category_index[term]

        return {
            "matched_term": term,
            "semantic_type": "clinical_category",
            "match_type": "exact",
            "study_count": category["study_count"],
            "distinct_conditions": category["distinct_conditions"],
            "source": "BPoR"
        }

    def identify_terms(self, question):

        question = self.normalise(question)

        matches = []

        all_terms = (
            set(self.condition_index)
            | set(self.category_index)
        )

        occupied_spans = []

        for term in sorted(
            all_terms,
            key=lambda value: (-len(value), value)
        ):

            pattern = (
                r"(?<!\w)"
                + re.escape(term)
                + r"(?!\w)"
            )

            for match in re.finditer(pattern, question):

                start, end = match.span()

                if any(
                    start < used_end and end > used_start
                    for used_start, used_end in occupied_spans
                ):
                    continue

                negation = self.detect_negation(
                    question,
                    start
                )

                condition = self.lookup_condition(term)
                category = self.lookup_category(term)

                for result in [condition, category]:

                    if result is None:
                        continue

                    result["negated"] = negation["negated"]

                    result["negation_expression"] = (
                        negation["negation_expression"]
                    )

                    result["requires_contextual_validation"] = (
                        negation["negated"]
                    )

                    result["allow_category_expansion"] = (
                        not negation["negated"]
                    )

                    result["start"] = start
                    result["end"] = end

                    matches.append(result)

                occupied_spans.append((start, end))

        return matches
    
    @staticmethod
    def detect_negation(question, start):

        preceding_text = question[:start]

        negation_patterns = [
            r"\bnon[-\s]*$",
            r"\bwithout\s+$",
            r"\bno\s+$",
            r"\bnot\s+$",
            r"\babsence of\s+$",
            r"\bfree from\s+$"
        ]

        for pattern in negation_patterns:

            match = re.search(
                pattern,
                preceding_text,
                flags=re.IGNORECASE
            )

            if match:
                return {
                    "negated": True,
                    "negation_expression": match.group().strip()
                }

        return {
            "negated": False,
            "negation_expression": None
        }