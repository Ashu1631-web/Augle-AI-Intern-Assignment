"""FAISS retrieval and LLM-selected Python tools for the COCO dataset."""
import argparse
import json
import re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

def retrieve_documents(query, top_k=5):

    query_embedding = embedding_model.encode(
        [query],
        normalize_embeddings=True
    )

    scores, indices = index.search(
        np.asarray(query_embedding, dtype="float32"),
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        results.append({
            "source": documents[idx]["source"],
            "text": documents[idx]["text"],
            "similarity": float(score)
        })

    return results

def audit_small_boxes(threshold=0.01):

    image_map = {
        img["id"]: img
        for img in coco_data["images"]
    }

    suspicious = []

    for ann in coco_data["annotations"]:

        img = image_map[ann["image_id"]]

        x, y, w, h = ann["bbox"]

        box_area = w * h
        image_area = img["width"] * img["height"]

        ratio = box_area / max(image_area, 1)

        if ratio < threshold:

            suspicious.append({
                "annotation_id": ann["id"],
                "image_id": ann["image_id"],
                "file_name": img["file_name"],
                "bbox": ann["bbox"],
                "area_pixels": round(box_area, 2),
                "area_ratio": round(ratio, 6)
            })

    return {
        "tool": "audit_small_boxes",
        "threshold": threshold,
        "total_annotations": len(
            coco_data["annotations"]
        ),
        "suspicious_count": len(suspicious),
        "suspicious_boxes": suspicious
    }


# Tool 2: Class distribution audit
def audit_class_distribution():

    counts = Counter(
        ann["category_id"]
        for ann in coco_data["annotations"]
    )

    distribution = {
        cat["name"]: counts.get(cat["id"], 0)
        for cat in coco_data["categories"]
    }

    image_counts = Counter(
        ann["image_id"]
        for ann in coco_data["annotations"]
    )

    return {
        "tool": "audit_class_distribution",
        "total_images": len(coco_data["images"]),
        "total_annotations": len(
            coco_data["annotations"]
        ),
        "number_of_classes": len(distribution),
        "class_distribution": distribution,
        "images_without_annotations": sum(
            img["id"] not in image_counts
            for img in coco_data["images"]
        ),
        "imbalance_status": (
            "Not applicable: single-class dataset"
            if len(distribution) == 1
            else "Review class distribution"
        )
    }


# Available tools
TOOLS = {
    "audit_small_boxes": audit_small_boxes,
    "audit_class_distribution": audit_class_distribution
}


# LLM response generator
def generate_llm_response(messages, max_tokens=650):

    prompt = llm_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = llm_tokenizer(
        prompt,
        return_tensors="pt"
    ).to(LLM_DEVICE)

    with torch.inference_mode():

        output = llm_model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=llm_tokenizer.eos_token_id
        )

    generated = output[
        0, inputs["input_ids"].shape[1]:
    ]

    return llm_tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()


# Agentic RAG workflow
def rag_auditor(question):

    retrieved = retrieve_documents(
        question,
        top_k=4
    )

    # Ask LLM to select a tool
    routing_prompt = """
You are a dataset auditing agent.

Select one tool based on the user question.

Available tools:

audit_small_boxes:
Computes bounding box areas and identifies
boxes smaller than 1 percent of image area.

audit_class_distribution:
Computes class counts and annotation coverage.

none:
Use when no calculation tool is needed.

Return only a JSON object:
{"tool": "selected_tool_name"}
"""

    raw_selection = generate_llm_response(
        [
            {
                "role": "system",
                "content": routing_prompt
            },
            {
                "role": "user",
                "content": question
            }
        ],
        max_tokens=80
    )

    try:

        match = re.search(
            r"\{.*?\}",
            raw_selection,
            re.DOTALL
        )

        selected_tool = json.loads(
            match.group()
        )["tool"]

        if selected_tool not in [*TOOLS, "none"]:
            raise ValueError("Unknown tool")

    except Exception as error:

        raise RuntimeError(
            f"Invalid LLM tool selection: {raw_selection}"
        ) from error

    # Execute selected Python tool
    tool_result = None

    if selected_tool in TOOLS:

        tool_result = TOOLS[selected_tool]()

    # Build grounded context
    context = "\n\n".join(
        f"Source: {doc['source']}\n{doc['text']}"
        for doc in retrieved
    )

    if selected_tool == 'none':
        context += "\n\nSource: Model Metrics\n" + json.dumps(model_metrics)
    else:
        context += "\n\nSource: COCO Dataset Summary\n" + documents[0]['text']

    answer_prompt = f"""
Answer the user's question using only the supplied
dataset evidence and Python tool results.

Do not invent statistics. Tool output is authoritative. If a single class exists, between-class imbalance is not applicable. Annotations are automatic and not fully verified. Do not infer overfitting from false positives alone.
Cite source names in your answer.
Mention limitations when relevant.

Retrieved context:
{context}

Python tool result:
{json.dumps(tool_result)}

Question:
{question}
"""

    answer = generate_llm_response(
        [
            {
                "role": "system",
                "content": "You are an AI dataset auditor."
            },
            {
                "role": "user",
                "content": answer_prompt
            }
        ]
    )

    return {
        "question": question,
        "selected_tool": selected_tool,
        "raw_tool_selection": raw_selection,
        "tool_result": tool_result,
        "retrieved_sources": [
            doc["source"] for doc in retrieved
        ],
        "answer": answer
    }



def main(project, question=None):
    global coco_data, documents, embedding_model, index, llm_tokenizer, llm_model, LLM_DEVICE, model_metrics
    project=Path(project); rag_dir=project/'rag'; rag_dir.mkdir(parents=True,exist_ok=True)
    coco_data=json.loads((project/'data/annotated/final_coco_annotations.json').read_text())
    documents=[{'source':'COCO Dataset Summary','text':f"Total images: {len(coco_data['images'])}. Total annotations: {len(coco_data['annotations'])}. Categories: {coco_data['categories']}. Annotations are automatic and not fully verified."}]
    grouped={}
    for a in coco_data['annotations']: grouped.setdefault(a['image_id'],[]).append(a)
    for i in coco_data['images']:
        documents.append({'source':f"COCO Image {i['id']}",'text':json.dumps({'image':i,'annotations':grouped.get(i['id'],[])})})
    model_metrics={}
    for name,folder in [('Baseline Faster R-CNN',project/'models'),('Custom CNN',project/'models/custom_cnn')]:
        history=folder/'training_history.csv'; metrics=folder/'evaluation_metrics.json'
        if not history.exists() or not metrics.exists():
            if name=='Custom CNN': raise FileNotFoundError(f'Missing custom training logs: {folder}')
            continue
        for row in pd.read_csv(history).to_dict('records'):
            documents.append({'source':f"{name} Epoch {int(row['epoch'])}",'text':f'{name} training metrics: '+json.dumps(row)})
        model_metrics[name]=json.loads(metrics.read_text())
        documents.append({'source':f'{name} Evaluation','text':name+' evaluation metrics: '+json.dumps(model_metrics[name])})
    if len(model_metrics)==2:
        documents.append({'source':'Final Model Comparison','text':json.dumps(model_metrics)})
    embedding_model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')
    vectors=np.asarray(embedding_model.encode([d['text'] for d in documents],normalize_embeddings=True,show_progress_bar=True),dtype=np.float32)
    index=faiss.IndexFlatIP(vectors.shape[1]);index.add(vectors)
    # Separate rebuilt files from the original reported experiment evidence.
    faiss.write_index(index,str(rag_dir/'rebuilt_faiss_index.bin'))
    (rag_dir/'rebuilt_documents.json').write_text(json.dumps(documents,indent=2))
    LLM_DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
    name='Qwen/Qwen2.5-1.5B-Instruct'
    llm_tokenizer=AutoTokenizer.from_pretrained(name)
    llm_model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float16 if LLM_DEVICE=='cuda' else torch.float32).to(LLM_DEVICE).eval()
    queries=[question] if question else ['Identify suspiciously small bounding boxes below one percent of image area.','Analyze the dataset class distribution and check for class imbalance.']
    results=[rag_auditor(q) for q in queries]
    for result in results: print(json.dumps(result,indent=2,ensure_ascii=False))
    (rag_dir/'standalone_demo_results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
    if not question:
        expected=['audit_small_boxes','audit_class_distribution']
        if [r['selected_tool'] for r in results]!=expected or any(r['tool_result'] is None for r in results):
            raise RuntimeError('LLM did not select the expected tools; inspect the saved demo results.')
    print('RAG demonstration complete. Generated narrative requires fact checking.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--question')
    args=parser.parse_args()
    main(args.project,args.question)
