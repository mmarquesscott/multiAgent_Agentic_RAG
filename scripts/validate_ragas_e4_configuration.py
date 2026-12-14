"""Read-only E3 input validation; writes a new E4 validation report only."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
 'data/evaluation_questions.json': 'c8ed30672f5550df01522cfb2fd7888d2b33f56dbb8ae1612a458c1e46263429',
 'data/website_chunks.json': '24c37c4e19bc396846c5bdef441417300d24aeaaf62e6273d94976bede8f7eb0',
 'data/Evaluation/semantic_retrieval_questions.json': '9bda2ea49fbaba2cc478ce2e4a709691a909193b5d5faab7f78aac0e92b72edb',
 'data/terminology/domain_terminology.py': 'ee679173f471c8d6ecf986e5e07d150b56bad294a00bbb8ba853247235dad7d0',
 'data/Evaluation/semantic_retrieval/e3a_baseline_rankings.json': 'a2656bc0059158f23f521cddd2a513ceb180a56fbcf91568521d5b230decbc0c',
 'data/Evaluation/semantic_retrieval/e3a_normalised_rankings.json': '4d3a20848ab97616d1949b4604f7d0a116ab155e0aa3a195b860b94a86d80de2',
 'data/Evaluation/semantic_retrieval_e3b/e3b_baseline_rankings.json': 'bcc97d37b7e96e1eeb70adbf1382315c54d733b5bfa568bcd2d0e64ad3b68f06',
 'data/Evaluation/semantic_retrieval_e3b/e3b_normalised_rankings.json': 'd55d30f20cc83e8e1ea0d8d8619d196e2b9399dd34c69b8101ddebb88f32b8b9',
}
AGENTS = ['src/agents/'+n+'.py' for n in ['answer_agent','reflection_agent','website_rag_agent','supervisor_graph']] + ['src/retrieval/semantic_query_expander.py','src/terminology/bpor_terminology.py','src/terminology/cpms_terminology.py','scripts/run_ragas_evaluation_updated.py','scripts/run_answer_evaluation_updated.py']

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(root, name):
    return json.loads((root/name).read_text(encoding='utf-8-sig'))

def indexed(rows):
    result = {r['question_id']: r for r in rows}
    require(len(result)==len(rows), 'Duplicate question IDs')
    return result

def validate(root, report, offline=False):
    for name, expected in FROZEN.items():
        actual = digest(root/name)
        report['hashes'][name] = actual
        require(actual==expected, f'Frozen hash mismatch: {name}')
    corpus = {}
    for row in load(root,'data/website_chunks.json'):
        cid, content = row['chunk_id'], row['content']
        require(cid not in corpus or corpus[cid]==content, f'Conflicting chunk: {cid}')
        corpus[cid]=content
    require(len(corpus)==5321,'Unexpected corpus size')
    report['unique_chunks']=len(corpus)
    normalizer = None
    if not offline:
        for name in AGENTS:
            report['hashes'][name]=digest(root/name)
        report['ragas_version']=importlib.metadata.version('ragas')
        require(report['ragas_version']=='0.4.3','Unexpected RAGAS version')
        sys.path.insert(0,str(root))
        from src.retrieval.semantic_query_expander import SemanticQueryExpander
        from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY
        normalizer=SemanticQueryExpander(terminology=DOMAIN_TERMINOLOGY)
    for dataset, count, qfile, folder in [
        ('e3a',59,'data/evaluation_questions.json','semantic_retrieval'),
        ('e3b',60,'data/Evaluation/semantic_retrieval_questions.json','semantic_retrieval_e3b')]:
        qs=indexed(load(root,qfile))
        a,b=[indexed(load(root,f'data/Evaluation/{folder}/{dataset}_{mode}_rankings.json')) for mode in ['baseline','normalised']]
        require(len(qs)==count and qs.keys()==a.keys()==b.keys(),f'{dataset}: question IDs mismatch')
        stats={'questions':count,'verified_references':0,'identical_ordered_contexts':0,'changed_queries':0,'top3_positions':0,'expansion_mismatches':[]}
        report['datasets'][dataset]=stats
        for qid,q in qs.items():
            original=q['question']
            ref=q.get('reference' if dataset=='e3a' else 'expected_answer')
            verified=(q.get('reference_source') or {}).get('verified') is True if dataset=='e3a' else q.get('manually_validated') is True and q.get('technical_validation_status')=='complete'
            require(verified and isinstance(ref,str) and ref.strip(),f'{qid}: unverified or empty reference')
            stats['verified_references']+=1
            require(a[qid]['query']==original,f'{qid}: baseline query mismatch')
            stats['changed_queries']+=b[qid]['query']!=original
            contexts=[]
            for row in [a[qid],b[qid]]:
                require(row['original_question']==original,f'{qid}: original question mismatch')
                top=row['top_candidates']; candidates=row['all_candidates']
                ids=[c['chunk_id'] for c in top]
                require(len(ids)==len(set(ids))==3,f'{qid}: invalid top 3')
                require(ids==[c['chunk_id'] for c in candidates[:3]],f'{qid}: top3 mismatch')
                for c in candidates:
                    require(c['chunk_id'] in corpus,f'{qid}: missing chunk')
                    require(math.isclose(c['fusion_score'],.6*c['vector_score']+.4*c['bm25_score'],rel_tol=0,abs_tol=1e-9),f'{qid}: fusion mismatch')
                contexts.append([corpus[cid] for cid in ids])
                stats['top3_positions']+=3
            stats['identical_ordered_contexts']+=contexts[0]==contexts[1]
            if normalizer is not None:
                current=normalizer.expand(original)['expanded_query']
                if current!=b[qid]['query']:
                    stats['expansion_mismatches'].append({'question_id':qid,'saved':b[qid]['query'],'current':current})
        stats['unique_answer_inputs']=2*count-stats['identical_ordered_contexts']
    require(not any(s['expansion_mismatches'] for s in report['datasets'].values()),'Current expanded queries differ from frozen E3')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--frozen-only',action='store_true',help='Validate historical files only; not full E4 approval')
    args=p.parse_args(); root=args.root.resolve()
    report={'status':'FAIL','hashes':{},'datasets':{},'dense_weight':.6,'bm25_weight':.4,'top_k':3,'frozen_only':args.frozen_only}
    try:
        validate(root,report,args.frozen_only)
        report['status']='FROZEN_ONLY_PASS' if args.frozen_only else 'PASS'
    except Exception as exc:
        report['error']=f'{type(exc).__name__}: {exc}'
    out=root/'data/Evaluation/ragas_semantic_normalisation/configuration/validation_report.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8'); tmp.replace(out)
    print(json.dumps({k:v for k,v in report.items() if k!='hashes'},indent=2,ensure_ascii=False))
    print(f'Report: {out}')
    return int(report['status']=='FAIL')

if __name__=='__main__':
    sys.exit(main())
