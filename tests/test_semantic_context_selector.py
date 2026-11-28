from src.utils.semantic_context_selector import (
    SemanticContextSelector
)

selector = SemanticContextSelector(
    "data/semantic_layers/cpms_semantic_layer.json"
)

question = (
    "For each specialty, what is the average number "
    "of days between the set-up clock starting and "
    "the first participant being recruited?"
)

sql_query = """
SELECT ss.Specialty,
       AVG(julianday(spa.FirstNetworkParticipantFirstVisitActualDate)
       - julianday(spa.FirstNetworkSiteSetupDate))
FROM StudySpecialty ss
JOIN Study s ON ss.StudyId = s.Id
JOIN StudyParticipantActivity spa ON s.Id = spa.StudyId
GROUP BY ss.Specialty;
"""

#context = selector.get_context(
#    question=question,
#    sql_query=sql_query,
#)

context = selector.get_context(
    question="How many sites are recruiting for study 59280?",
    sql_query=""
)

print(context)