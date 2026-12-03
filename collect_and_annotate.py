"""Collect licensed candidates with Playwright and create zero-shot COCO labels.
Existing curated images and annotations are not overwritten by default.
"""
import argparse

import asyncio
import hashlib
import json

from pathlib import Path
from io import BytesIO
from urllib.parse import urlparse
from PIL import Image, ImageOps
from playwright.async_api import async_playwright

PROJECT_PATH = Path(__file__).resolve().parent
IMAGE_DIR = PROJECT_PATH / "data/raw"
METADATA_PATH = PROJECT_PATH / "data/image_metadata.json"



TARGET_IMAGES = 300
MIN_WIDTH = 640
MIN_HEIGHT = 640

API_URL = "https://api.openverse.org/v1/images/"

SEARCH_QUERIES = [
    "KUKA industrial robotic arm",
    "ABB industrial robot arm",
    "FANUC industrial robotic arm",
    "Yaskawa Motoman robot arm",
    "industrial welding robotic arm",
    "six axis industrial robot",
    "industrial articulated robot arm",
    "industrial robot manipulator",
    "robotic arm assembly line",
    "industrial pick and place robot"
]

ALLOWED_LICENSES = {
    "by", "by-sa", "cc0", "pdm"
}


def load_metadata():

    if METADATA_PATH.exists():
        return json.loads(
            METADATA_PATH.read_text(encoding="utf-8")
        )

    return []


def save_metadata(records):

    temp = METADATA_PATH.with_suffix(".tmp")

    temp.write_text(
        json.dumps(records, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    temp.replace(METADATA_PATH)


async def scrape_openverse():

    records = [
        r for r in load_metadata()
        if (IMAGE_DIR / r["file_name"]).exists()
    ]

    seen_hashes = {
        r["sha256"] for r in records
    }

    seen_urls = {
        r["image_url"] for r in records
    }

    blocked_hosts = set()

    print("Existing images:", len(records))

    async with async_playwright() as p:

        browser = await p.chromium.launch(
            headless=True,
            args=["--no-sandbox"]
        )

        context = await browser.new_context(
            user_agent="AugleAssignmentResearch/1.0"
        )

        try:

            for query in SEARCH_QUERIES:

                if len(records) >= TARGET_IMAGES:
                    break

                print(f"\nSearching: {query}")

                for page_number in range(1, 6):

                    if len(records) >= TARGET_IMAGES:
                        break

                    await asyncio.sleep(5)

                    response = await context.request.get(
                        API_URL,
                        params={
                            "q": query,
                            "page": page_number,
                            "page_size": 20,
                            "license": "by,by-sa,cc0,pdm"
                        },
                        timeout=60000
                    )

                    if response.status in (429, 503):

                        print("Openverse rate limit reached.")
                        print("Retry-After:",
                              response.headers.get("retry-after"))
                        return

                    if not response.ok:
                        print("API Error:", response.status)
                        break

                    data = await response.json()
                    results = data.get("results", [])

                    await response.dispose()

                    if not results:
                        break

                    for item in results:

                        if len(records) >= TARGET_IMAGES:
                            break

                        url = item.get("url")
                        license_name = item.get("license")

                        if not url or url in seen_urls:
                            continue

                        if license_name not in ALLOWED_LICENSES:
                            continue

                        host = urlparse(url).hostname or ""

                        # Avoid Wikimedia while rate limited
                        if host.endswith("wikimedia.org"):
                            continue

                        if host in blocked_hosts:
                            continue

                        # Skip 3D model previews
                        if host.endswith("sketchfab.com"):
                            continue

                        title = (item.get("title") or "").lower()

                        if any(word in title for word in [
                            "illustration",
                            "typographic",
                            "midjourney",
                            "ai generated",
                            "3d render"
                        ]):
                            continue

                        try:

                            await asyncio.sleep(5)

                            image_response = (
                                await context.request.get(
                                    url,
                                    timeout=30000
                                )
                            )

                            if image_response.status in (429, 503):

                                blocked_hosts.add(host)

                                print("Source unavailable:", host)
                                print("Retry-After:",
                                      image_response.headers.get(
                                          "retry-after"
                                      ))

                                await image_response.dispose()
                                continue

                            if not image_response.ok:
                                await image_response.dispose()
                                continue

                            raw = await image_response.body()
                            await image_response.dispose()

                            if len(raw) > 20_000_000:
                                continue

                            image_hash = hashlib.sha256(
                                raw
                            ).hexdigest()

                            if image_hash in seen_hashes:
                                continue

                            with Image.open(BytesIO(raw)) as img:
                                img.verify()

                            with Image.open(BytesIO(raw)) as img:

                                img = ImageOps.exif_transpose(img)
                                img = img.convert("RGB")

                                width, height = img.size

                                if (
                                    width < MIN_WIDTH
                                    or height < MIN_HEIGHT
                                ):
                                    continue

                                file_name = (
                                    f"robot_{image_hash[:16]}.jpg"
                                )

                                img.save(
                                    IMAGE_DIR / file_name,
                                    format="JPEG",
                                    quality=95
                                )

                            record = {
                                "id": len(records) + 1,
                                "file_name": file_name,
                                "category": "industrial_robotic_arm",
                                "search_query": query,
                                "title": item.get("title"),
                                "width": width,
                                "height": height,
                                "image_url": url,
                                "source_page": item.get(
                                    "foreign_landing_url"
                                ),
                                "license": license_name,
                                "license_url": item.get(
                                    "license_url"
                                ),
                                "author": item.get("creator"),
                                "sha256": image_hash,
                                "provider": "Openverse"
                            }

                            records.append(record)

                            seen_hashes.add(image_hash)
                            seen_urls.add(url)

                            save_metadata(records)

                            print(
                                f"[{len(records)}/{TARGET_IMAGES}] "
                                f"{file_name} | {width}x{height}"
                            )

                        except Exception as e:

                            print(
                                "Skipped image:",
                                str(e)[:100]
                            )

        finally:

            await browser.close()

            save_metadata(records)

            print("\n" + "=" * 50)
            print("Image Collection Finished")
            print("Total Images:", len(records))
            print("Image Directory:", IMAGE_DIR)

            if len(records) >= 150:
                print("Minimum Image Requirement: PASSED")
            else:
                print("More Images Required:",
                      150 - len(records))



def annotate(project, image_folder='final', output='generated_coco_annotations.json'):
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    from tqdm.auto import tqdm
    from dataset import validate_coco
    root=Path(project)/'data'; images_dir=root/image_folder
    dest=root/'annotated'/output
    if dest.exists(): raise FileExistsError(dest)
    paths=sorted(images_dir.glob('*.jpg'))
    if not paths: raise ValueError('No JPG images. Curate raw candidates into data/final first.')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model_id='IDEA-Research/grounding-dino-tiny'
    processor=AutoProcessor.from_pretrained(model_id)
    model=AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    coco={'info':{'description':'Automatically generated robotic arm annotations'},'licenses':[], 'images':[], 'annotations':[], 'categories':[{'id':1,'name':'robotic_arm','supercategory':'industrial_robot'}]}
    missing=[]
    for i,path in enumerate(tqdm(paths),1):
        with Image.open(path) as im: image=im.convert('RGB')
        w,h=image.size
        coco['images'].append({'id':i,'file_name':path.name,'width':w,'height':h})
        count=0
        # Initial detection, then lower-threshold fallback for missed images.
        for prompt,threshold,text_threshold in [('industrial robotic arm.',.4,.3),('robotic arm. industrial robot. robot manipulator. mechanical robotic arm.',.25,.2)]:
            inputs=processor(images=image,text=prompt,return_tensors='pt').to(device)
            with torch.inference_mode(): outputs=model(**inputs)
            kwargs={'text_threshold':text_threshold,'target_sizes':[(h,w)]}
            try: result=processor.post_process_grounded_object_detection(outputs,inputs.input_ids,threshold=threshold,**kwargs)[0]
            except TypeError: result=processor.post_process_grounded_object_detection(outputs,inputs.input_ids,box_threshold=threshold,**kwargs)[0]
            for box,score in zip(result['boxes'],result['scores']):
                x1,y1,x2,y2=box.cpu().tolist(); x1=max(0,min(w,x1)); x2=max(0,min(w,x2)); y1=max(0,min(h,y1)); y2=max(0,min(h,y2))
                if x2<=x1 or y2<=y1: continue
                bw,bh=x2-x1,y2-y1
                coco['annotations'].append({'id':len(coco['annotations'])+1,'image_id':i,'category_id':1,'bbox':[x1,y1,bw,bh],'area':bw*bh,'iscrowd':0,'confidence':float(score.cpu())})
                count+=1
            if count: break
        if not count: missing.append(path.name)
    validate_coco(coco,images_dir)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(coco,indent=2))
    print('Images:',len(paths),'Boxes:',len(coco['annotations']),'Missing:',missing)
    print('Review generated boxes before replacing final_coco_annotations.json:',dest)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['collect','annotate'])
    parser.add_argument('--project',type=Path,default=PROJECT_PATH)
    parser.add_argument('--target',type=int,default=300)
    parser.add_argument('--image-folder',default='final')
    parser.add_argument('--output',default='generated_coco_annotations.json')
    args=parser.parse_args()
    PROJECT_PATH=args.project.resolve(); IMAGE_DIR=PROJECT_PATH/'data/raw'; METADATA_PATH=PROJECT_PATH/'data/image_metadata.json'; TARGET_IMAGES=args.target
    if args.action=='collect':
        IMAGE_DIR.mkdir(parents=True,exist_ok=True)
        asyncio.run(scrape_openverse())
    else:
        annotate(PROJECT_PATH,args.image_folder,args.output)
