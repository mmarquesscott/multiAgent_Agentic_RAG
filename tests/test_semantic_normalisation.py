
import json

from data.terminology.domain_terminology import (
    DOMAIN_TERMINOLOGY
)

from src.retrieval.semantic_query_expander import (
    SemanticQueryExpander
)


normalizer = SemanticQueryExpander(
    terminology=DOMAIN_TERMINOLOGY,
    enable_bpor_terminology=False
)

questions = [
    "What does the HRA do?",
    "What support can I get for API?",
    "What support can I get for non-commercial research?",
    "What research support does NHS England provide?",
    'Find information about "commercial research" and GCP.',
    "How can I take part in research?"
]

for question in questions:

    result = normalizer.expand(question)

    print("\n" + "=" * 70)
    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        default=str
    ))
