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
        'specialty_filter': r'\b(special(?:ty|ity)|subspecial(?:ty|ity))\b',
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


class _PolarityIntentIdentifier(_CandidateIntentIdentifier):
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


class QuestionIntentIdentifier(_PolarityIntentIdentifier):
    """V4: additive CPMS grain recognition; original wording controls confirmation."""
    GRAINS = {
        'activity_record_count', 'unique_study_count_with_activity',
        'unique_site_count_with_activity', 'historical_status_record_count',
        'historical_unique_study_count', 'historical_recruiting_study_count',
        'current_study_status',
    }

    @staticmethod
    def _grain_matches(question):
        q = (question or '').lower()
        found = set()
        count = r'\b(?:how many|number of|count(?: of)?|total(?: number of)?)\s+'
        activity = r'\b(?:activity records|participant activit(?:y|ies)|recruitment activity|recruitment records|approved activity|activities)\b'
        history = r'\b(?:historical (?:study )?status|status history|previously|ever suspended)\b'
        studies = bool(re.search(count + r'(?:distinct |unique )?studies\b', q))
        sites = bool(re.search(count + r'(?:distinct |unique )?sites\b', q))
        if re.search(count + r'(?:distinct |unique )?(?:sites and studies|studies and sites)\b', q):
            studies = sites = True
        if re.search(activity, q):
            if studies: found.add('unique_study_count_with_activity')
            if sites: found.add('unique_site_count_with_activity')
        if re.search(count + r'(?:approved |rejected |unapproved |participant |total )*activity records\b', q) or re.search(r'\b(?:and total activity records|and activity records|total recruitment|number of participants recruited)\b', q):
            found.add('activity_record_count')
        if re.search(count + r'(?:historical (?:study )?status|status history) records\b', q):
            found.add('historical_status_record_count')
        if studies and re.search(history, q):
            found.add('historical_unique_study_count')
        if studies and re.search(r'\b(?:were recruiting|were open (?:to|for) recruitment|historically recruiting)\b', q):
            found.update(('historical_unique_study_count','historical_recruiting_study_count'))
        if re.search(r'\b(?:currently recruiting|currently suspended|current (?:study )?status|currently open to recruitment)\b', q):
            found.add('current_study_status')
        return found

    def identify(self, question, database, normalized_question='', canonical_concepts=None, bpor_terminology_matches=None):
        result = super().identify(question, database, normalized_question, canonical_concepts, bpor_terminology_matches)
        if not database.strip().casefold().startswith('cpms'):
            return result
        original = self._grain_matches(question)
        normalized = self._grain_matches(normalized_question)
        candidates = original | normalized
        ambiguous = normalized - original
        conflicting = set()
        # A changed, nonempty grain set is evidence of a possible rewrite conflict.
        if normalized_question and original and normalized and original != normalized:
            conflicting = original ^ normalized
        if re.search(r'\b(?:or|rather than|instead of|not count|do not count)\b', question, re.I):
            ambiguous |= candidates
        for intent in candidates:
            items = result['intent_evidence'].setdefault(intent, [])
            for source, matches, wording in [('original_question', original, question), ('normalized_question', normalized, normalized_question)]:
                if intent in matches:
                    items.append({'source': source, 'match': wording})
        for key, values in [('candidate_intents', candidates), ('confirmed_intents', original - ambiguous - conflicting), ('ambiguous_intents', ambiguous), ('conflicting_intents', conflicting)]:
            result[key] = sorted(set(result[key]) | values)
        return result


class QuestionIntentIdentifier(QuestionIntentIdentifier):
    """V5: scoped, conservative activity-grain resolution."""
    ACTIVITY_GRAINS = {"activity_record_count", "unique_study_count_with_activity",
                       "unique_site_count_with_activity"}

    def identify(self, question, database, normalized_question='', canonical_concepts=None, bpor_terminology_matches=None):
        result = super().identify(question, database, normalized_question, canonical_concepts, bpor_terminology_matches)
        if not database.strip().casefold().startswith('cpms'):
            return result
        requested = set(result['confirmed_intents']) & self.ACTIVITY_GRAINS
        uncertain = set(result['ambiguous_intents'] + result['conflicting_intents']) & self.GRAINS
        # Only close the activity scope for recognised, simple count wording.
        # Unknown additional requests or rewrite conflicts leave it open.
        simple = bool(re.match(r'^\s*(?:how many|what was the total recruitment|number of|count of)\b', question, re.I))
        risky = bool(re.search(r'\b(?:or|rather than|instead of|not|without|except|compare|versus|average|percentage|ratio|plus|as well as|also|along with)\b|[;"“”]', question, re.I))
        # Coordinated requests are closed only for the recognised patterns.
        coordinated = re.search(r'\band\b', question, re.I)
        known_coordination = bool(re.search(r'\b(?:sites and studies|studies and sites|and total activity records|and activity records)\b', question, re.I))
        resolved = bool(requested and simple and not risky and not uncertain
                        and (not coordinated or known_coordination)
                        and not (set(result['candidate_intents']) & (self.GRAINS - self.ACTIVITY_GRAINS)))
        result['aggregation_grain_context'] = {
            'resolved': resolved,
            'requested_grains': sorted(requested),
            'excluded_grains': sorted(self.ACTIVITY_GRAINS - requested) if resolved else [],
        }
        return result


class QuestionIntentIdentifier(QuestionIntentIdentifier):
    """V7: terminology-driven specialty assignment scope; no global closure of intents."""
    # Narrow recognition of simple specialty questions. Other wording is deferred.
    _SPECIALTY = r'(?:specialt(?:y|ies)|specialit(?:y|ies)|subspecialt(?:y|ies)|subspecialit(?:y|ies))'
    _ASSIGNMENT = r'managing special(?:ty|ity)'

    @classmethod
    def _assignment_scope(cls, question, has_clinical_evidence=False):
        q = (question or '').casefold().strip()
        if not q:
            return 'unresolved'
        if re.search(r'\bms\b|[;"“”]', q):
            return 'unresolved'
        if re.search(r'\b(?:regardless of|irrespective of)\s+(?:the\s+)?(?:managing special(?:ty|ity)|specialty assignment type)\b', q) or re.search(r'\bboth\s+managing\s+and\s+non[- ]managing special(?:ty|ity|ties)\b', q):
            if not re.search(r'\b(?:only|except|unless|excluding|versus|compare|or)\b', q):
                return 'unrestricted'
        non = r'\bnon[- ]' + cls._ASSIGNMENT + r'\b'
        has_non = bool(re.search(non, q))
        remainder = re.sub(non, '', q)
        has_managing = bool(re.search(r'\b' + cls._ASSIGNMENT + r'\b', remainder))
        if re.search(r'\b(?:not|without|except|unless|excluding|or|versus|compare|whether|regardless|irrespective|both)\b', q):
            return 'unresolved'
        if has_non and has_managing:
            return 'unresolved'
        if has_non or has_managing:
            # Multiple specialty clauses may have different assignment scopes.
            if re.search(r'\band\b', q):
                return 'unresolved'
            return 'non_managing_only' if has_non else 'managing_only'
        if re.search(r'\b(?:managing|non[- ]managing|primary|secondary|supporting|lead)\b', q):
            return 'unresolved'
        if (has_clinical_evidence or re.search(r'\b' + cls._SPECIALTY + r'\b', q)) and re.match(r'^(?:how many|what was the total recruitment|total recruitment|number of|count of|list|show)\b', q):
            return 'unrestricted'
        return 'unresolved'

    def identify(self, question, database, normalized_question='', canonical_concepts=None,
                 bpor_terminology_matches=None, cpms_terminology_matches=None):
        result = super().identify(question, database, normalized_question, canonical_concepts, bpor_terminology_matches)
        if not database.strip().casefold().startswith('cpms'):
            return result
        # Only original-question evidence with valid offsets is eligible.
        matches = []
        for item in cpms_terminology_matches or []:
            if not isinstance(item, dict) or item.get('source') != 'CPMS':
                continue
            if item.get('semantic_type') not in ('specialty', 'subspecialty'):
                continue
            if item.get('protected') is not False or item.get('negated') is not False:
                continue
            start, end = item.get('start'), item.get('end')
            if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(question):
                continue
            if question[start:end] != item.get('original'):
                continue
            matches.append(item)
        if matches:
            evidence = result['intent_evidence'].setdefault('specialty_filter', [])
            for item in matches:
                entry = {'source': 'cpms_terminology_candidate', 'match': item['original'],
                         'reference_id': item.get('reference_id'), 'semantic_type': item['semantic_type']}
                if entry not in evidence:
                    evidence.append(entry)
            result['candidate_intents'] = sorted(set(result['candidate_intents']) | {'specialty_filter'})
            # A reference mention is not proof of a requested SQL predicate.
            if 'specialty_filter' not in result['confirmed_intents']:
                result['ambiguous_intents'] = sorted(set(result['ambiguous_intents']) | {'specialty_filter'})
        original = self._assignment_scope(question, bool(matches))
        # Normalised text may preserve evidence, but never create original evidence.
        normalized = None
        if normalized_question:
            preserved = bool(matches) and all(m['original'].casefold() in normalized_question.casefold() for m in matches)
            normalized = self._assignment_scope(normalized_question, preserved)
        scope = original if normalized is None or normalized == original else 'unresolved'
        if 'managing_specialty' in result['conflicting_intents']:
            scope = 'unresolved'
        value = {'managing_only': 1, 'non_managing_only': 0}.get(scope)
        result['specialty_assignment_context'] = {
            'resolved': scope != 'unresolved', 'scope': scope,
            'required_filter': None if value is None else {'table': 'StudySpecialty', 'column': 'IsManagingSpecialty', 'operator': '=', 'value': value},
            'prohibit_assignment_filter': True if scope == 'unrestricted' else (None if scope == 'unresolved' else False),
            'original_scope': original, 'normalized_scope': normalized,
        }
        return result
