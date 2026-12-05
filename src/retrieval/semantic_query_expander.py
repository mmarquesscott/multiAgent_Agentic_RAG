import re
from typing import Dict, List

from src.terminology.bpor_terminology import BPoRTerminology
from src.terminology.cpms_terminology import CPMSTerminology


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
        r"\b(?:[A-Z][\w&'’.-]*\s+(?:(?:and|of|the|&)\s+)?){0,12}"
        r"(?i:NHS\s+(?:Foundation\s+)?Trust)\b",

        # NHS organisations
        r"\b(?i:NHS\s+(?:England|Scotland|Wales))\b",

        # Integrated Care Boards
        r"\b(?:[A-Z][\w&'’.-]*\s+(?:(?:and|of|the|&)\s+)?){0,12}"
        r"(?i:Integrated\s+Care\s+Board)\b",

        # NIHR Research Delivery Network organisations
        r"\b(?i:NIHR\s+(?:Regional\s+)?"
        r"Research\s+Delivery\s+Network)\b",
    ]

    def __init__(
        self,
        terminology: List[Dict],
        enable_bpor_terminology: bool = True,
        enable_cpms_terminology: bool = True
    ):
        self.terminology = terminology
        self.cpms_terminology = (
            CPMSTerminology() if enable_cpms_terminology else None
        )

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
            flags=0 if term == "IS" else re.IGNORECASE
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
        protected_entities = self._identify_protected_entities(query)
        bpor_matches = self._identify_bpor_terminology(
            query, protected_entities
        )
        cpms_matches = (
            self.cpms_terminology.identify_terms(query, protected_entities)
            if self.cpms_terminology is not None else []
        )
        candidates = []
        related_terms_found = []
        expansions = []
        ambiguous_terms = []
        canonical_concepts = set()
        replacements = []
        suppressed_matches = []

        # Collect all matches before accepting any canonical concept.
        for concept in self.terminology:
            canonical = concept["canonical_term"]
            domain = concept.get("domain")
            source = concept.get("source")
            terms = [(canonical, "canonical")]
            terms += [(t, "acronym") for t in concept.get("acronyms", [])]
            terms += [(t, "variant") for t in concept.get("variants", [])]
            for term, kind in terms:
                if not term:
                    continue
                for match in self._compile_pattern(term).finditer(query):
                    start, end = match.span()
                    overlaps = [e for e in protected_entities
                                if start < e["end"] and end > e["start"]]
                    # A complete organisation name may be recognised, but
                    # embedded terms and quoted expressions are not actionable.
                    full_organisation = bool(overlaps) and all(
                        e["type"] == "organisation"
                        and (start, end) == (e["start"], e["end"])
                        for e in overlaps
                    ) and kind == "canonical"
                    candidate = {
                        "original": match.group(), "canonical": canonical,
                        "type": kind, "domain": domain, "source": source,
                        "start": start, "end": end,
                        "protected": bool(overlaps),
                        "ambiguous": concept.get("ambiguous", False),
                    }
                    if overlaps and not full_organisation:
                        suppressed_matches.append({**candidate, "reason": "protected_entity"})
                    else:
                        candidates.append(candidate)
            # Related terms remain diagnostic associations, not expansions.
            for term in concept.get("related_terms", []):
                if not term:
                    continue
                for match in self._compile_pattern(term).finditer(query):
                    if not self._is_protected(*match.span(), protected_entities):
                        related_terms_found.append({
                            "term": match.group(), "related_to": canonical,
                            "domain": domain, "source": source,
                        })

        # Group identical spans so alternative interpretations are retained.
        groups = {}
        for candidate in candidates:
            span = (candidate["start"], candidate["end"])
            group = groups.setdefault(span, {})
            key = candidate["canonical"].casefold()
            if key not in group:
                group[key] = candidate
            elif candidate["ambiguous"]:
                group[key]["ambiguous"] = True

        selected_spans = []
        for start, end in sorted(groups, key=lambda s: (-(s[1]-s[0]), s[0])):
            matches = list(groups[(start, end)].values())
            if any(start < b and end > a for a, b in selected_spans):
                suppressed_matches.extend(
                    {**m, "reason": "overlapping_match"} for m in matches
                )
                continue
            selected_spans.append((start, end))
            if len(matches) > 1 or any(m["ambiguous"] for m in matches):
                for m in matches:
                    ambiguous_terms.append({
                        "term": m["original"], "candidate": m["canonical"],
                        "domain": m["domain"], "source": m["source"],
                    })
                continue
            m = matches[0]
            canonical_concepts.add(m["canonical"])
            expansions.append({k: m[k] for k in (
                "original", "canonical", "type", "domain", "source", "protected"
            )})
            if not m["protected"] and m["original"].casefold() != m["canonical"].casefold():
                replacements.append((start, end, f'{m["original"]} ({m["canonical"]})'))

        expanded_query = query
        for start, end, replacement in sorted(replacements, reverse=True):
            expanded_query = expanded_query[:start] + replacement + expanded_query[end:]

        return {
            "original_query": query,
            "expanded_query": expanded_query,
            "expansions": expansions,
            "ambiguous_terms": ambiguous_terms,
            "related_terms": related_terms_found,
            "canonical_concepts": sorted(canonical_concepts),
            "protected_entities": protected_entities,
            "bpor_terminology_matches": bpor_matches,
            "cpms_terminology_matches": cpms_matches,
            "suppressed_matches": suppressed_matches,
        }
