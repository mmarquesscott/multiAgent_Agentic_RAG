"""Experimental LLM-only projection. Never use the projection for deterministic validation."""
import json
from dataclasses import dataclass

CANDIDATE_KEYS = ('selection_method', 'available_rule_groups', 'candidate_rule_groups', 'intent_mapped_rule_groups', 'intent_mapped_columns', 'intent_mapped_metrics', 'selected_metrics')

def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)

@dataclass(frozen=True)
class OptimisationResult:
    llm_context: str
    original_characters: int
    projected_characters: int
    excluded_paths: tuple
    exceeds_limit: bool
    @property
    def savings(self):
        return self.original_characters - self.projected_characters

def optimise_context(context: str, *, limit: int = 20000, experimental: bool = False) -> OptimisationResult:
    """Opt-in projection of seven audited top-level diagnostic metadata keys.

    Invalid input raises; no truncation or silent fallback. Caller must retain
    original context and enforce exceeds_limit independently.
    """
    if not isinstance(context, str):
        raise TypeError('context must be a JSON string')
    if type(limit) is not int or limit <= 0:
        raise ValueError('limit must be a positive integer')
    if type(experimental) is not bool:
        raise TypeError('experimental must be bool')
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj: raise ValueError(f'Duplicate JSON key: {k}')
            obj[k] = v
        return obj
    obj = json.loads(context, object_pairs_hook=unique)
    if not isinstance(obj, dict): raise ValueError('Expected JSON object')
    meta = obj.get('selection_metadata', {})
    if not isinstance(meta, dict): raise ValueError('Invalid selection_metadata')
    original = compact(obj)
    excluded = []
    if experimental:
        for key in CANDIDATE_KEYS:
            if key in meta:
                del meta[key]
                excluded.append('/selection_metadata/' + key)
    projected = compact(obj)
    return OptimisationResult(projected, len(original), len(projected), tuple(excluded), len(projected)>limit)
