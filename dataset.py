"""COCO dataset, affine preprocessing and deterministic split preparation."""
import cv2
import json
import torch
import random
import numpy as np

from pathlib import Path
from collections import defaultdict
from torch import nn
from torch.utils.data import Dataset, DataLoader

import argparse
import math
from PIL import Image

IMAGE_SIZE = 224
GRID_SIZE = 14
BATCH_SIZE = 8
PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"


def validate_coco(coco, image_dir):
    """Validate detection-specific COCO fields, geometry and actual image sizes."""
    for key in ("images", "annotations", "categories"):
        if not isinstance(coco.get(key), list):
            raise ValueError(f"Missing or invalid COCO key: {key}")
    imgs = {i['id']: i for i in coco['images']}
    cats = {c['id']: c for c in coco['categories']}
    if len(imgs) != len(coco['images']) or len(cats) != len(coco['categories']):
        raise ValueError('Duplicate image/category IDs')
    if set(cats) != {1} or cats[1]['name'] != 'robotic_arm':
        raise ValueError('Expected one robotic_arm category with ID 1')
    names = set()
    for i in imgs.values():
        name = i['file_name']
        if Path(name).name != name or name in names:
            raise ValueError(f'Unsafe or duplicate filename: {name}')
        names.add(name)
        with Image.open(Path(image_dir)/name) as im:
            if im.size != (i['width'], i['height']):
                raise ValueError(f'Image dimension mismatch: {name}')
            im.verify()
    ids = set()
    for a in coco['annotations']:
        if a['id'] in ids or a['image_id'] not in imgs or a['category_id'] not in cats:
            raise ValueError(f'Invalid annotation ID/reference: {a}')
        ids.add(a['id'])
        x,y,w,h = a['bbox']
        i = imgs[a['image_id']]
        if not all(math.isfinite(v) for v in (x,y,w,h)) or min(x,y)<-1e-5 or min(w,h)<=0 or x+w>i['width']+1e-4 or y+h>i['height']+1e-4:
            raise ValueError(f'Invalid box: {a}')
        if not math.isclose(a['area'], w*h, rel_tol=1e-5, abs_tol=1e-4) or a['iscrowd'] not in (0,1):
            raise ValueError(f'Invalid area/iscrowd: {a}')
    return len(imgs),len(ids)

class CustomRobotDataset(Dataset):

    def __init__(self, split, augment=False, root=None):

        self.root = Path(root or PROCESSED_DIR) / split
        self.augment = augment

        with open(self.root / "annotations.json") as f:
            self.coco = json.load(f)

        self.images = self.coco["images"]
        self.annotations = defaultdict(list)

        for ann in self.coco["annotations"]:

            self.annotations[
                ann["image_id"]
            ].append(ann["bbox"])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        info = self.images[idx]

        image = cv2.imread(
            str(self.root / "images" / info["file_name"])
        )

        if image is None:
            raise ValueError(info["file_name"])

        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        h, w = image.shape[:2]

        boxes = np.asarray(
            self.annotations[info["id"]],
            dtype=np.float32
        ).reshape(-1, 4)

        # COCO XYWH to XYXY
        boxes[:, 2:] += boxes[:, :2]

        # Resize image and bounding boxes
        image = cv2.resize(
            image, (IMAGE_SIZE, IMAGE_SIZE)
        )

        boxes[:, [0, 2]] *= IMAGE_SIZE / w
        boxes[:, [1, 3]] *= IMAGE_SIZE / h

        # Affine augmentation
        if self.augment:

            angle = random.uniform(-10, 10)
            scale = random.uniform(0.90, 1.10)

            matrix = cv2.getRotationMatrix2D(
                (IMAGE_SIZE / 2, IMAGE_SIZE / 2),
                angle,
                scale
            )

            matrix[0, 2] += random.uniform(-8, 8)
            matrix[1, 2] += random.uniform(-8, 8)

            image = cv2.warpAffine(
                image,
                matrix,
                (IMAGE_SIZE, IMAGE_SIZE),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(114, 114, 114)
            )

            transformed_boxes = []

            for x1, y1, x2, y2 in boxes:

                corners = np.array([
                    [x1, y1],
                    [x2, y1],
                    [x2, y2],
                    [x1, y2]
                ], dtype=np.float32)

                corners = cv2.transform(
                    corners[None], matrix
                )[0]

                transformed_boxes.append([
                    corners[:, 0].min(),
                    corners[:, 1].min(),
                    corners[:, 0].max(),
                    corners[:, 1].max()
                ])

            boxes = np.asarray(
                transformed_boxes,
                dtype=np.float32
            ).reshape(-1, 4)

            # Horizontal flip
            if random.random() < 0.5:

                image = cv2.flip(image, 1)

                old_x1 = boxes[:, 0].copy()
                old_x2 = boxes[:, 2].copy()

                boxes[:, 0] = IMAGE_SIZE - old_x2
                boxes[:, 2] = IMAGE_SIZE - old_x1

        # Clip boxes to image boundaries
        boxes = np.clip(
            boxes, 0, IMAGE_SIZE
        )

        valid = (
            (boxes[:, 2] - boxes[:, 0] > 2)
            & (boxes[:, 3] - boxes[:, 1] > 2)
        )

        boxes = boxes[valid]

        # Normalize image
        image = image.astype(np.float32) / 255.0

        image = torch.from_numpy(
            image.transpose(2, 0, 1).copy()
        )

        # Grid target: objectness, cx, cy, width, height
        target = torch.zeros(
            (5, GRID_SIZE, GRID_SIZE),
            dtype=torch.float32
        )

        # Prioritize larger boxes in shared grid cells
        boxes = sorted(
            boxes,
            key=lambda b: (
                (b[2] - b[0]) * (b[3] - b[1])
            ),
            reverse=True
        )

        for x1, y1, x2, y2 in boxes:

            cx = (x1 + x2) / (2 * IMAGE_SIZE)
            cy = (y1 + y2) / (2 * IMAGE_SIZE)

            bw = (x2 - x1) / IMAGE_SIZE
            bh = (y2 - y1) / IMAGE_SIZE

            gx = min(
                int(cx * GRID_SIZE),
                GRID_SIZE - 1
            )

            gy = min(
                int(cy * GRID_SIZE),
                GRID_SIZE - 1
            )

            if target[0, gy, gx] == 1:
                continue

            target[:, gy, gx] = torch.tensor([
                1.0,
                cx * GRID_SIZE - gx,
                cy * GRID_SIZE - gy,
                bw,
                bh
            ])

        return image, target



def prepare_splits(project, seed=42):
    """New split only; preserve original experiment splits if already available."""
    import csv
    project = Path(project)
    raw = project/'data/final'
    out = project/'data/processed'
    coco = json.loads((project/'data/annotated/final_coco_annotations.json').read_text())
    validate_coco(coco, raw)
    if any((out/s/'annotations.json').exists() for s in ('train','val','test')):
        raise FileExistsError('Existing split detected; use it for the reported experiment.')
    imgs = sorted(coco['images'], key=lambda x:x['file_name'])
    random.Random(seed).shuffle(imgs)
    n=len(imgs); a=int(.70*n); b=a+int(.15*n)
    rows=[]
    for split, group in [('train',imgs[:a]),('val',imgs[a:b]),('test',imgs[b:])]:
        dest=out/split; (dest/'images').mkdir(parents=True,exist_ok=True)
        image_map={i['id']:i for i in group}
        resized=[]; anns=[]
        for i in group:
            im=cv2.imread(str(raw/i['file_name']))
            if im is None: raise ValueError(i['file_name'])
            if not cv2.imwrite(str(dest/'images'/i['file_name']),cv2.resize(im,(IMAGE_SIZE,IMAGE_SIZE))):
                raise IOError(i['file_name'])
            resized.append(dict(i,width=IMAGE_SIZE,height=IMAGE_SIZE))
            rows.append(dict(file_name=i['file_name'],image_id=i['id'],split=split,width=IMAGE_SIZE,height=IMAGE_SIZE))
        for ann in coco['annotations']:
            if ann['image_id'] not in image_map: continue
            i=image_map[ann['image_id']]; x,y,w,h=ann['bbox']; sx=IMAGE_SIZE/i['width']; sy=IMAGE_SIZE/i['height']
            box=[x*sx,y*sy,w*sx,h*sy]
            anns.append(dict(ann,bbox=box,area=box[2]*box[3]))
        part=dict(coco,images=resized,annotations=anns)
        validate_coco(part,dest/'images')
        (dest/'annotations.json').write_text(json.dumps(part,indent=2))
        print(split,len(resized),len(anns))
    with (out/'dataset_split.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['file_name','image_id','split','width','height']);writer.writeheader();writer.writerows(rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=PROJECT_DIR)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        prepare_splits(args.project)
    else:
        for split in ('train','val','test'):
            ds=CustomRobotDataset(split,root=args.project/'data/processed')
            print(split,validate_coco(ds.coco,ds.root/'images'))
