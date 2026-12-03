from src.utils.sql_semantic_validator import SQLSemanticValidator

validator = SQLSemanticValidator(dialect='sqlite')
activity = 'StudyParticipantActivity'
specialty = 'StudySpecialty'
approved = dict(rule_id='APPROVED_ACTIVITY_002', validation_type='required_filter', table=activity, column='ActivityUploadStatus', operator='=', value='Approved', mandatory=True)
managing = dict(rule_id='RECRUITMENT_SPECIALTY_001', validation_type='required_filter', table=specialty, column='IsManagingSpecialty', operator='=', value=1, mandatory=True, applies_when={'intent':'managing_specialty'})
null = dict(rule_id='SITE_COUNT_002', validation_type='exclude_null', table=activity, column='SiteName', mandatory=True)
blank = dict(rule_id='SITE_COUNT_003', validation_type='exclude_blank', table=activity, column='SiteName', mandatory=True)
a = 'SELECT COUNT(*) FROM StudyParticipantActivity'
s = 'SELECT COUNT(*) FROM StudySpecialty s'
c = 'SELECT COUNT(DISTINCT SiteName) FROM StudyParticipantActivity'
e = a + ' a WHERE EXISTS (SELECT 1 FROM StudySpecialty s WHERE s.StudyId = a.StudyId AND s.IsManagingSpecialty = 1)'
tests = [
 ('RF01', approved, a+" WHERE ActivityUploadStatus = 'Approved'", 'PASS'),
 ('RF02', approved, a+" WHERE ActivityUploadStatus = 'Rejected'", 'FAIL'),
 ('RF03', approved, a, 'FAIL'),
 ('RF04', approved, a+" WHERE ActivityUploadStatus = 'Approved' OR 1 = 1", 'UNKNOWN'),
 ('RF05', managing, s+' WHERE s.IsManagingSpecialty = 1', 'PASS'),
 ('RF06', managing, s+' WHERE s.IsManagingSpecialty = 0', 'FAIL'),
 ('RF07', managing, e, 'PASS'),
 ('RF08', managing, a+' a WHERE EXISTS (SELECT 1 FROM StudySpecialty s WHERE s.IsManagingSpecialty = 1)', 'UNKNOWN'),
 ('RF09', managing, a+' a JOIN StudySpecialty s ON s.StudyId = a.StudyId WHERE s.IsManagingSpecialty = 1', 'UNKNOWN'),
 ('RF10', managing, s+' WHERE s.IsManagingSpecialty = 1 OR s.Specialty = \'Cancer\'', 'UNKNOWN'),
 ('NL01', null, c+' WHERE SiteName IS NOT NULL', 'PASS'),
 ('NL02', null, c, 'PASS'),
 ('NL03', null, a+' WHERE SiteName IS NULL', 'UNKNOWN'),
 ('BL01', blank, c+" WHERE TRIM(SiteName) <> ''", 'PASS'),
 ('BL02', blank, c+" WHERE TRIM(SiteName) != ''", 'PASS'),
 ('BL03', blank, c+" WHERE SiteName <> ''", 'FAIL'),
 ('BL04', blank, c, 'FAIL'),
 ('BL05', blank, c+" WHERE LENGTH(TRIM(SiteName)) > 0", 'UNKNOWN'),
]
failed = 0
for test_id, rule, sql, expected in tests:
    parsed = validator.parse_sql(sql)
    result = validator.validate_rule(parsed_query=parsed, rule=rule, question_intents=['aggregate_count','managing_specialty'])
    actual = result['status']
    expected_method = 'llm_required' if expected == 'UNKNOWN' else 'deterministic'
    ok = parsed is not None and actual == expected and result['validation_method'] == expected_method
    failed += not ok
    print(f"\n{test_id}: {'PASSED' if ok else 'FAILED'}")
    print('SQL:', sql)
    print('Expected:', expected, expected_method)
    print('Actual:', actual, result['validation_method'])
    print('Evidence:', result['evidence'])
print('\n=== FINAL TEST RESULTS ===')
print('Total tests:', len(tests))
print('Passed:', len(tests)-failed)
print('Failed:', failed)
assert failed == 0, 'Validation tests failed.'
