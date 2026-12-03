"""Stage existing experiment artifacts; no training, downloads or deletion."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


def main(source, dest):
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if source == dest:
        raise ValueError('Source and destination must differ')
    paths = ['data/final', 'data/processed', 'data/final_metadata.csv',
             'data/final_metadata.json', 'data/annotated/final_coco_annotations.json',
             'data/manual_review.csv', 'data/annotated/manual_annotation_decisions.csv',
             'data/annotated/replacement_integration.csv',
             'data/annotated/consolidated_license_review.csv',
             'data/annotated/direct_replacement_images.csv',
             'models/training_history.csv', 'models/evaluation_metrics.json',
             'models/evaluation_metrics.csv', 'models/training_loss_curve.png',
             'models/test_prediction_visualization.png', 'models/custom_cnn/best_custom_cnn.pth',
             'models/custom_cnn/training_history.csv', 'models/custom_cnn/evaluation_metrics.json',
             'models/custom_cnn/evaluation_metrics.csv', 'models/custom_cnn/training_loss_curve.png',
             'models/custom_cnn/test_predictions.png', 'models/custom_cnn/test_predictions.json',
             'rag/documents.json', 'rag/faiss_index.bin', 'rag/agentic_rag_demo_results.json',
             'rag/final_model_audit.json', 'rag/model_comparison.csv', 'runs/custom_cnn',
             'runs/robotic_arm_detection']
    missing = []
    for rel in paths:
        a, b = source/rel, dest/rel
        if not a.exists():
            missing.append(rel); continue
        b.parent.mkdir(parents=True, exist_ok=True)
        if a.is_dir(): shutil.copytree(a,b,dirs_exist_ok=True)
        else: shutil.copy2(a,b)
    report = {'missing_artifacts':missing, 'license_visual_review':'PENDING; not automatically approved'}
    try:
        coco=json.loads((dest/'data/annotated/final_coco_annotations.json').read_text())
        names={i['file_name'] for i in coco['images']}
        actual={i.name for i in (dest/'data/final').glob('*.jpg')}
        report.update(images=len(actual), annotations=len(coco['annotations']), coco_file_match=names==actual)
        report['duplicate_sha256_count']=len(actual)-len({hashlib.sha256((dest/'data/final'/x).read_bytes()).hexdigest() for x in actual})
        splits={}
        for s in ['train','val','test']:
            c=json.loads((dest/f'data/processed/{s}/annotations.json').read_text())
            splits[s]={i['file_name'] for i in c['images']}
        report['split_counts']={k:len(v) for k,v in splits.items()}
        report['split_disjoint_and_complete']=sum(map(len,splits.values()))==len(set.union(*splits.values())) and set.union(*splits.values())==actual
        with (dest/'data/final_metadata.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        report['metadata_rows']=len(rows)
        report['metadata_file_match']={r.get('file_name') for r in rows}==actual
        report['metadata_missing_source_or_license']=[r.get('file_name') for r in rows if not r.get('source_page') or not r.get('license')]
        report['metadata_missing_author']=[r.get('file_name') for r in rows if not r.get('author')]
        report['metadata_review_required']=[r.get('file_name') for r in rows if 'review' in str(r.get('attribution_status','')).lower()]
    except Exception as exc:
        report['verification_error']=str(exc)
    (dest/'results').mkdir(parents=True,exist_ok=True)
    (dest/'results/staging_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    print('Staging finished. Review missing files and licensing before sharing.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--dest',type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args();main(a.source,a.dest)
