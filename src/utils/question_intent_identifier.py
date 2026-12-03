"""Deterministic candidate intent identification; absence is not proof of absence."""
import re


class _CandidateIntentIdentifier:
    COMMON = {
        'aggregate_count': r'\b(how many|number of|count of|count\s+(?:studies|activity records|participant activity records)|total number|total recruitment|total (?:studies|activities|activity records))\b',
        'record_list': r'\b(list|show|find|identify|which studies|what studies|give me|examples of)\b',
        'temporal_analysis': r'\b(financial year|fiscal year|during|between|since|before|after|q[1-4]|20\d{2}|last year|last month)\b',
        'comparative_analysis': r'\b(compare|comparison|versus|vs\.?|more than last|difference between|year.on.year)\b',
    }
    CPMS = {
        'managing_specialty': r'\bmanaging special(?:ty|ity)\b',
        'specialty_filter': r'\b(special(?:ty|ity)|subspecial(?:ty|ity)|oncology|cancer|cardiovascular|neurology)\b',
        'approved_activity': r'\bapproved\s+(?:(?:participant|recruitment)\s+)?(?:activity|activities|records)\b',
        'participant_recruitment': r'\b(total recruitment|recruitment (?:count|activity|figures|records)|participants recruited|participant recruitment|participant activit(?:y|ies))\b',
        'historical_study_status': r'\b(previously|historical (?:study )?status|ever suspended|ever (?:open|closed)|status history|while (?:studies|they) were)\b',
        'portfolio_membership': r'\b(?:nihr\s+)?portfolio\b',
    }
    # A shared noun phrase may qualify two explicitly coordinated scopes.
    SHARED_SAMPLE_SCOPE = re.compile(
        r'\b(?:(?:uk|united kingdom)\s+and\s+(?:overall|global|worldwide|total)|'
        r'(?:overall|global|worldwide|total)\s+and\s+(?:uk|united kingdom))'
        r'\s+(?:(?:planned|target)\s+)*(?:sample sizes?|recruitment targets?|target sample sizes?)\b',
        re.I,
    )
    BPOR = {
        'uk_sample_size': r'\b(?:uk|united kingdom)\s+(?:(?:planned|target|recruitment)\s+)*(?:sample sizes?|recruitment targets?|target sample sizes?)\b',
        'overall_sample_size': r'\b(?:overall|global|worldwide|total)\s+(?:(?:planned|target)\s+)*(?:sample sizes?|recruitment targets?|target sample sizes?)\b',
        'participant_eligibility': r'\b(eligib\w*|suitable for|aged|age range|\d+[- ]year[- ]old|female only|male only)\b',
        'clinical_phase': r'\bphase\s+(?:early\s+)?(?:[1-4]|iv|iii|ii|i)\b',
        'recruitment_geography': r'\b(?:recruiting|recruitment)\s+(?:in|across|within)\s+(?:the\s+)?(?:uk|united kingdom|england|scotland|wales|northern ireland)\b',
        'recruitment_status': r'\b(currently recruiting|open to recruitment|not recruiting|completed studies|stopped studies)\b',
    }

    def identify(self, question, database, normalized_question='', canonical_concepts=None, bpor_terminology_matches=None):
        db = database.strip().casefold()
        if db not in ('cpms', 'cpms_rag', 'bpor', 'bpor_rag'):
            raise ValueError(f'Unsupported database: {database}')
        cpms = db.startswith('cpms')
        patterns = {**self.COMMON, **(self.CPMS if cpms else self.BPOR)}
        evidence = {}
        def add(intent, source, match):
            item = {'source': source, 'match': match}
            if item not in evidence.setdefault(intent, []):
                evidence[intent].append(item)
        # Original wording is authoritative. Normalised text is candidate evidence only.
        for source, value in [('original_question', question), ('normalized_question', normalized_question)]:
            if not isinstance(value, str):
                continue
            for intent, pattern in patterns.items():
                for match in re.finditer(pattern, value, re.I):
                    add(intent, source, match.group())
            if not cpms:
                for match in self.SHARED_SAMPLE_SCOPE.finditer(value):
                    for intent in ('uk_sample_size', 'overall_sample_size'):
                        add(intent, source, match.group())
        if 'managing_specialty' in evidence:
            add('specialty_filter', 'derived_intent', 'managing_specialty')
        if 'aggregate_count' in evidence and 'record_list' in evidence:
            add('record_list_with_total', 'derived_intent', 'aggregate_count + record_list')
        # Do not interpret arbitrary canonical concept objects or protected entities
        # as confirmed intent. Preserve them for downstream review.
        if not cpms:
            for match in bpor_terminology_matches or []:
                if isinstance(match, dict) and match.get('protected') is False and match.get('semantic_type') in ('clinical_condition', 'clinical_category'):
                    add('clinical_discovery', 'terminology_candidate', str(match.get('canonical_term', match.get('term', 'clinical terminology'))))
        return {'database': database, 'candidate_intents': sorted(evidence),
                'intent_evidence': evidence, 'intent_context_complete': False,
                'canonical_concepts': canonical_concepts or [],
                'selection_method': 'deterministic_candidate_matching'}


class QuestionIntentIdentifier(_CandidateIntentIdentifier):
    """Conservative, pattern-based polarity classification; not a semantic proof."""
    NEGATIVE = {
        'managing_specialty': r'\b(?:not\s+(?:the\s+|a\s+)?|non[- ]|excluding\s+(?:the\s+)?)managing special(?:ty|ity)\b',
        'approved_activity': r'\b(?:not\s+(?:just\s+|only\s+)?|un)approved\b|\bapproved and rejected\b|\bincluding unapproved\b',
        'portfolio_membership': r'\b(?:outside|not (?:included in|in|on)|excluded from)\s+(?:the\s+)?(?:nihr\s+)?portfolio\b',
        'recruitment_status': r'\bnot recruiting\b',
    }

    def identify(self, question, database, normalized_question='', canonical_concepts=None, bpor_terminology_matches=None):
        result = super().identify(question, database, normalized_question, canonical_concepts, bpor_terminology_matches)
        original = super().identify(question, database, '', canonical_concepts, bpor_terminology_matches)
        normalized = super().identify(normalized_question, database)
        evidence = result['intent_evidence']
        candidates = set(evidence)
        negated, ambiguous, conflicting = set(), set(), set()
        cpms = database.strip().casefold().startswith('cpms')
        allowed = self.CPMS if cpms else self.BPOR
        def add(intent, source, match):
            candidates.add(intent)
            item = {'source': source, 'match': match}
            if item not in evidence.setdefault(intent, []):
                evidence[intent].append(item)
        for intent, pattern in self.NEGATIVE.items():
            if intent not in allowed:
                continue
            match = re.search(pattern, question, re.I)
            nm = re.search(pattern, normalized_question or '', re.I)
            if match:
                add(intent, 'original_polarity', match.group())
                negated.add(intent)
                if intent in normalized['candidate_intents'] and not nm:
                    conflicting.add(intent)
            elif nm:
                add(intent, 'normalized_polarity', nm.group())
                ambiguous.add(intent)
                if intent in original['candidate_intents']:
                    conflicting.add(intent)
        if not cpms:
            match = re.search(r'\b(?:sample sizes?|recruitment targets?|target sample sizes?)\b', question, re.I)
            if match and not ({'uk_sample_size','overall_sample_size'} & set(original['candidate_intents'])):
                add('sample_size_scope', 'original_question', match.group())
                ambiguous.add('sample_size_scope')
                ambiguous.update(candidates & {'uk_sample_size','overall_sample_size'})
            match = re.search(r'\b(?:find|list|show) studies (?:about|related to)\b', question, re.I)
            if match:
                add('clinical_discovery', 'original_question', match.group())
                ambiguous.add('clinical_discovery')
        if re.search(r'\bMS\b', question):
            add('ambiguous_abbreviation', 'original_question', 'MS')
            ambiguous.add('ambiguous_abbreviation')
        # Conservative review of sample-scope polarity. Do not infer the
        # scope of negation or alternatives from a keyword match alone.
        if not cpms:
            sample_candidates = candidates & {'uk_sample_size', 'overall_sample_size'}
            if sample_candidates and re.search(
                r'\b(?:not|no|without|excluding|except|or|unless|rather than|instead of)\b|["“”]',
                question, re.I,
            ):
                ambiguous.update(sample_candidates)
        # Normalisation-only matches remain candidates, not rule activators.
        ambiguous.update(candidates - set(original['candidate_intents']) - negated)
        # Explicitly inclusive or negative approval language is not a positive filter.
        confirmed = candidates - negated - ambiguous - conflicting
        # Additional caution for conditional positive filters: only recognise simple
        # affirmative wording; mixed, conditional or quoted wording needs review.
        for intent in confirmed & {'managing_specialty','approved_activity'}:
            if re.search(r'\b(?:or|except|without|whether|versus|compare|excluding|regardless|unless|both|not|no)\b|["“”]', question, re.I):
                ambiguous.add(intent)
        confirmed -= ambiguous
        result.update(candidate_intents=sorted(candidates), confirmed_intents=sorted(confirmed),
                      negated_intents=sorted(negated), ambiguous_intents=sorted(ambiguous),
                      conflicting_intents=sorted(conflicting), intent_context_complete=False,
                      selection_method='deterministic_candidate_and_polarity_matching')
        return result
