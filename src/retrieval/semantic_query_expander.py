import re
from typing import Dict, List

from src.utils.bpor_terminology import BPoRTerminology


class SemanticQueryExpander:
    """
    Expands domain-specific terminology while preserving
    the original query and protecting named entities.

    Canonical concepts are also returned separately to
    support semantic context retrieval.
    """

    # ---------------------------------------------------------
    # Generic organisation-name patterns
    # ---------------------------------------------------------

    ORGANISATION_PATTERNS = [

        # NHS Trust and NHS Foundation Trust names
        r"\b(?:[A-Z][\w&'’.-]*\s+){0,12}"
        r"(?i:NHS\s+(?:Foundation\s+)?Trust)\b",

        # NHS organisations
        r"\b(?i:NHS\s+(?:England|Scotland|Wales))\b",

        # Integrated Care Boards
        r"\b(?:[A-Z][\w&'’.-]*\s+){0,12}"
        r"(?i:Integrated\s+Care\s+Board)\b",

        # NIHR Research Delivery Network organisations
        r"\b(?i:NIHR\s+(?:Regional\s+)?"
        r"Research\s+Delivery\s+Network)\b",
    ]

    def __init__(
        self,
        terminology: List[Dict],
        enable_bpor_terminology: bool = True
    ):
        self.terminology = terminology

        self.bpor_terminology = (
            BPoRTerminology()
            if enable_bpor_terminology
            else None
        )

    # ---------------------------------------------------------
    # Compile terminology matching pattern
    # ---------------------------------------------------------

    @staticmethod
    def _compile_pattern(term: str):

        return re.compile(
            r"(?<!\w)"
            + re.escape(term)
            + r"(?!\w)",
            flags=re.IGNORECASE
        )

    # ---------------------------------------------------------
    # Identify protected named entities
    # ---------------------------------------------------------

    def _identify_protected_entities(
        self,
        query: str
    ) -> List[Dict]:

        protected_entities = []

        # Protect quoted names and study titles
        quoted_pattern = r'"[^"\n]+"|“[^”\n]+”'

        for match in re.finditer(quoted_pattern, query):

            protected_entities.append({
                "text": match.group(),
                "start": match.start(),
                "end": match.end(),
                "type": "quoted_entity",
            })

        # Protect organisation names
        for pattern in self.ORGANISATION_PATTERNS:

            for match in re.finditer(pattern, query):

                protected_entities.append({
                    "text": match.group(),
                    "start": match.start(),
                    "end": match.end(),
                    "type": "organisation",
                })

        return protected_entities

    # ---------------------------------------------------------
    # Check whether a term overlaps a protected entity
    # ---------------------------------------------------------

    @staticmethod
    def _is_protected(
        start: int,
        end: int,
        protected_entities: List[Dict]
    ) -> bool:

        return any(
            start < entity["end"]
            and end > entity["start"]
            for entity in protected_entities
        )

    def _identify_bpor_terminology(
        self,
        query: str,
        protected_entities: List[Dict]
    ) -> List[Dict]:

        if self.bpor_terminology is None:
            return []

        matches = self.bpor_terminology.identify_terms(
            query
        )

        results = []

        # Lookup positions refer to the normalised query.
        # Account for leading whitespace in the original.
        offset = len(query) - len(query.lstrip())

        for match in matches:

            result = dict(match)

            start = result["start"] + offset
            end = result["end"] + offset

            result["start"] = start
            result["end"] = end

            protected = self._is_protected(
                start,
                end,
                protected_entities
            )

            result["protected"] = protected

            result["original"] = query[start:end]

            result["clinical_condition_verified"] = False

            result["requires_contextual_validation"] = True

            if protected or result.get("negated", False):

                result["allow_category_expansion"] = False

            results.append(result)

        return results

    # ---------------------------------------------------------
    # Main semantic normalisation method
    # ---------------------------------------------------------

    def expand(self, query: str) -> Dict:

        expansions = []
        ambiguous_terms = []
        related_terms_found = []

        canonical_concepts = set()
        replacements = []

        protected_entities = (
            self._identify_protected_entities(query)
        )

        # Identify database-derived BPoR terminology
        bpor_terminology_matches = (
            self._identify_bpor_terminology(
                query=query,
                protected_entities=protected_entities
            )
        )

        # Continue existing terminology normalisation
        for concept in self.terminology:

            canonical = concept["canonical_term"]
            acronyms = concept.get("acronyms", [])
            variants = concept.get("variants", [])
            related_terms = concept.get("related_terms", [])
            ambiguous = concept.get("ambiguous", False)
            domain = concept.get("domain")
            source = concept.get("source")

            normalisable_terms = [
                *acronyms,
                *variants,
            ]

            # -------------------------------------------------
            # Detect acronyms and terminology variants
            # -------------------------------------------------

            for term in normalisable_terms:

                if not term:
                    continue

                pattern = self._compile_pattern(term)

                for match in pattern.finditer(query):

                    original_text = match.group()

                    protected = self._is_protected(
                        match.start(),
                        match.end(),
                        protected_entities
                    )

                    # -----------------------------------------
                    # Ambiguous terminology
                    # -----------------------------------------

                    if ambiguous:

                        ambiguous_terms.append({
                            "term": original_text,
                            "candidate": canonical,
                            "domain": domain,
                            "source": source,
                        })

                        continue

                    # -----------------------------------------
                    # Record the canonical concept
                    # -----------------------------------------

                    canonical_concepts.add(canonical)

                    expansions.append({
                        "original": original_text,
                        "canonical": canonical,
                        "type": (
                            "acronym"
                            if term in acronyms
                            else "variant"
                        ),
                        "domain": domain,
                        "source": source,
                        "protected": protected,
                    })

                    # -----------------------------------------
                    # Preserve protected named entities
                    # -----------------------------------------

                    if protected:
                        continue

                    # Avoid expanding an identical term
                    if (
                        original_text.casefold()
                        == canonical.casefold()
                    ):
                        continue

                    # -----------------------------------------
                    # Register replacement
                    # -----------------------------------------

                    replacements.append({
                        "start": match.start(),
                        "end": match.end(),
                        "replacement": (
                            f"{original_text} ({canonical})"
                        ),
                    })

            # -------------------------------------------------
            # Detect canonical terminology directly
            # -------------------------------------------------

            canonical_pattern = (
                self._compile_pattern(canonical)
            )

            for match in canonical_pattern.finditer(query):

                if ambiguous:

                    ambiguous_terms.append({
                        "term": match.group(),
                        "candidate": canonical,
                        "domain": domain,
                        "source": source,
                    })

                    continue

                canonical_concepts.add(canonical)

                expansions.append({
                    "original": match.group(),
                    "canonical": canonical,
                    "type": "canonical",
                    "domain": domain,
                    "source": source,
                    "protected": self._is_protected(
                        match.start(),
                        match.end(),
                        protected_entities
                    ),
                })

            # -------------------------------------------------
            # Detect related terminology
            # -------------------------------------------------

            for related in related_terms:

                if not related:
                    continue

                pattern = self._compile_pattern(related)

                for match in pattern.finditer(query):

                    related_terms_found.append({
                        "term": match.group(),
                        "related_to": canonical,
                        "domain": domain,
                        "source": source,
                    })

        # -----------------------------------------------------
        # Resolve overlapping replacements
        # Prefer the longest matching expression
        # -----------------------------------------------------

        replacements.sort(
            key=lambda item: (
                -(item["end"] - item["start"]),
                item["start"]
            )
        )

        selected_replacements = []

        for replacement in replacements:

            overlaps = any(
                replacement["start"] < existing["end"]
                and replacement["end"] > existing["start"]
                for existing in selected_replacements
            )

            if not overlaps:
                selected_replacements.append(replacement)

        # -----------------------------------------------------
        # Apply replacements from right to left
        # Preserve original character positions
        # -----------------------------------------------------

        expanded_query = query

        for replacement in sorted(
            selected_replacements,
            key=lambda item: item["start"],
            reverse=True
        ):

            expanded_query = (
                expanded_query[:replacement["start"]]
                + replacement["replacement"]
                + expanded_query[replacement["end"]:]
            )

        # -----------------------------------------------------
        # Return semantic normalisation results
        # -----------------------------------------------------

        return {
            "original_query": query,
            "expanded_query": expanded_query,
            "expansions": expansions,
            "ambiguous_terms": ambiguous_terms,
            "related_terms": related_terms_found,
            "canonical_concepts": sorted(canonical_concepts),
            "protected_entities": protected_entities,
            "bpor_terminology_matches": bpor_terminology_matches,
        }