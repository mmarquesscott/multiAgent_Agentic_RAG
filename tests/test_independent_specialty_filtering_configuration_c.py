"""Baseline B: terminology-integrated specialty-filter validation. Run from project root.
No database execution or LLM calls. Expected outcomes are business-rule oracles.
"""
import json
from pathlib import Path
from src.terminology.cpms_terminology import CPMSTerminology
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.utils.semantic_context_selector import SemanticContextSelector
from src.utils.sql_semantic_validator import SQLSemanticValidator


def studies(specialty, flag=None):
    sql = f"SELECT COUNT(DISTINCT StudyId) FROM StudySpecialty WHERE Specialty = '{specialty}'"
    return sql if flag is None else sql + f" AND IsManagingSpecialty = {flag}"


def activity(specialty, flag=None, aggregate='COUNT(*)', approved=False):
    sql = f"SELECT {aggregate} FROM StudyParticipantActivity a WHERE EXISTS (SELECT 1 FROM StudySpecialty s WHERE s.StudyId = a.StudyId AND s.Specialty = '{specialty}'"
    if flag is not None:
        sql += f" AND s.IsManagingSpecialty = {flag}"
    return sql + ')' + (" AND a.ActivityUploadStatus = 'Approved'" if approved else '')


CASES = [
    ('SF01', 'How many Cancer studies?', '', studies('Cancer'), 'PASS'),
    ('SF02', 'How many Cancer studies?', '', studies('Cancer', 1), 'FAIL'),
    ('SF03', 'How many Cancer studies?', '', studies('Cancer', 0), 'FAIL'),
    ('SF04', 'How many Diabetes studies?', '', studies('Diabetes'), 'PASS'),
    ('SF05', 'How many Diabetes studies?', '', studies('Diabetes', 1), 'FAIL'),
    ('SF06', 'How many Diabetes studies?', '', studies('Diabetes', 0), 'FAIL'),
    ('SF07', 'How many Cancer Managing Specialty studies?', '', studies('Cancer', 1), 'PASS'),
    ('SF08', 'How many Cancer Managing Specialty studies?', '', studies('Cancer'), 'FAIL'),
    ('SF09', 'How many Cancer non-managing specialty studies?', '', studies('Cancer', 0), 'PASS'),
    ('SF10', 'How many Cancer non-managing specialty studies?', '', studies('Cancer', 1), 'FAIL'),
    ('SF11', 'What was the total recruitment for Cancer?', '', activity('Cancer'), 'PASS'),
    ('SF12', 'What was the total recruitment for Cancer?', '', activity('Cancer', 1), 'FAIL'),
    ('SF13', 'What was the total recruitment for Diabetes?', '', activity('Diabetes'), 'PASS'),
    ('SF14', 'Total recruitment for Cancer MS.', '', activity('Cancer', 1), 'UNKNOWN'),
    ('SF15', 'How many Cancer studies regardless of managing specialty?', '', studies('Cancer'), 'PASS'),
    ('SF16', 'How many distinct studies recorded recruitment activity for Cancer Managing Specialty?', '', activity('Cancer', 1, 'COUNT(DISTINCT a.StudyId)'), 'PASS'),
    ('SF17', 'How many sites recorded recruitment activity for Cancer Managing Specialty?', '', activity('Cancer', 1, 'COUNT(DISTINCT a.SiteName)') + " AND a.SiteName IS NOT NULL AND TRIM(a.SiteName) <> ''", 'PASS'),
    ('SF18', 'How many approved activity records for Cancer Managing Specialty?', '', activity('Cancer', 1, approved=True), 'PASS'),
    ('SF19', 'How many Cancer non-managing specialty studies?', 'How many Cancer Managing Specialty studies?', studies('Cancer', 1), 'UNKNOWN'),
    ('SF20', 'How many Diabetes Managing Specialty studies?', '', studies('Diabetes', 0), 'FAIL'),
    ('SF21', 'How many Cancer non-managing specialty studies?', '', studies('Cancer'), 'FAIL'),
    ('SF22', 'How many Cancer studies regardless of managing specialty?', '', studies('Cancer', 1), 'FAIL'),
]


def specialty_rule(rule):
    # Include the relocated rule and future rules explicitly targeting this column.
    return (rule.get('rule_id') == 'RECRUITMENT_SPECIALTY_001' or
            str(rule.get('column', '')).split('.')[-1].casefold() == 'ismanagingspecialty')


def run_tests():
    selector = SemanticContextSelector(Path('data/semantic_layers/cpms_semantic_layer.json'))
    identifier = QuestionIntentIdentifier()
    validator = SQLSemanticValidator()
    terminology = CPMSTerminology()
    report = []
    for cid, question, normalized, sql, expected in CASES:
        matches = terminology.identify_terms(question)
        intents = identifier.identify(
            question, 'CPMS', normalized_question=normalized,
            cpms_terminology_matches=matches)
        pre = selector.get_context(
            question, intent_context=intents, cpms_terminology_matches=matches)
        post = selector.get_context(
            question, sql_query=sql, intent_context=intents,
            cpms_terminology_matches=matches)
        rules = {r['rule_id']: r for r in validator.extract_validation_rules(post) if specialty_rule(r)}
        result = validator.validate(sql, post, question_intents=intents, rule_context_complete=False)
        checks = [r for r in result['all_rule_checks'] if r['rule_id'] in rules]
        statuses = {r['status'] for r in checks}
        # Do not count absence of enforcement as verified compliance.
        actual = ('UNPARSED' if not result['sql_parsed'] else
                  'FAIL' if 'FAIL' in statuses else
                  'UNKNOWN' if 'UNKNOWN' in statuses else
                  'PASS' if 'PASS' in statuses else 'NOT_CHECKED')
        ok = actual == expected
        print(f'{cid}: {"PASSED" if ok else "GAP"} | {question}')
        print(f'  Expected={expected} Actual={actual}')
        for check in checks:
            print(f"  {check['rule_id']}: {check['status']} | {check.get('evidence', '')}")
        report.append(dict(id=cid, question=question, normalized_question=normalized,
                           sql=sql, expected=expected, actual=actual, passed=ok,
                           intents=intents, cpms_terminology_matches=matches,
                           pre_rule_ids=[r['rule_id'] for r in validator.extract_validation_rules(pre) if specialty_rule(r)],
                           post_rules=list(rules.values()), checks=checks))
    passed = sum(r['passed'] for r in report)
    path = Path('data/independent_specialty_filtering_configuration_c.json')
    path.write_text(json.dumps(dict(configuration="configuration_c_specialty_scope", total=len(report), passed=passed, gaps=len(report)-passed, cases=report), indent=2), encoding='utf-8')
    print(f'Total tests: {len(report)}\nPassed: {passed}\nGaps: {len(report)-passed}\nReport: {path.resolve()}')
    return passed == len(report)


if __name__ == '__main__':
    raise SystemExit(0 if run_tests() else 1)
