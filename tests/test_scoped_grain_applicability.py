from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.utils.sql_semantic_validator import SQLSemanticValidator
from src.utils.semantic_context_selector import SemanticContextSelector

A='activity_record_count'; S='unique_study_count_with_activity'; T='unique_site_count_with_activity'; P='approved_activity'

def main():
    identifier=QuestionIntentIdentifier()
    cases=[
        ('How many activity records were recorded?', '', A, True),
        ('How many activity records were recorded?', '', S, False),
        ('How many studies recorded recruitment activity?', '', A, False),
        ('How many sites recorded recruitment activity?', '', S, False),
        ('How many sites and studies recorded recruitment activity?', '', A, False),
        ('How many sites and studies recorded recruitment activity?', '', S, True),
        ('How many distinct studies with activity and total activity records were recorded?', '', T, False),
        ('How much activity was recorded?', '', A, None),
        ('How many studies recorded recruitment activity?', 'How many activity records were recorded?', A, None),
        ('How many studies or sites recorded recruitment activity?', '', A, None),
        ('How many distinct studies have approved activity records?', '', [A,P], False),
        ('How many approved activity records were recorded?', '', [A,P], True),
        ('How many distinct studies have approved activity records?', '', P, True),
        ('How many activity records were recorded?', '', P, None),
        ('How many studies are currently recruiting?', '', A, None),
        ('How many historical status records exist?', '', A, None),
        ('How many activity records and participants were recorded?', '', S, None),
        ('How many activity records were recorded?', '', 'managing_specialty', None),
    ]
    passed=0
    for i,(q,n,intent,expected) in enumerate(cases,1):
        ctx=identifier.identify(q,'CPMS_RAG',normalized_question=n)
        rule={'applies_when': {'all_intents':intent} if isinstance(intent,list) else {'intent':intent}}
        actual=SQLSemanticValidator.is_applicable(rule,ctx)
        other=SemanticContextSelector.is_applicable(rule,ctx)
        ok=actual is expected and other is expected and ctx['intent_context_complete'] is False
        passed+=ok
        print(f'SG{i:02}: {"PASSED" if ok else "GAP"} | expected={expected} validator={actual} selector={other}')
    print(f'Total tests: {len(cases)}\nPassed: {passed}\nFailed: {len(cases)-passed}')
    return passed==len(cases)
if __name__=='__main__':
    raise SystemExit(0 if main() else 1)
