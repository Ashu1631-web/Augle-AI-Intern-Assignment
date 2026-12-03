"""Capture exact installed direct dependencies and full environment freeze."""
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import subprocess
import sys
root=Path(__file__).resolve().parent
names=['torch','torchvision','numpy','pandas','Pillow','pycocotools','playwright','transformers','sentence-transformers','faiss-cpu','tensorboard','matplotlib','tqdm']
for name in ['opencv-python-headless','opencv-python','opencv-contrib-python']:
    try: version(name); names.append(name); break
    except PackageNotFoundError: pass
else: raise RuntimeError('OpenCV not installed')
lines=[f'{name}=={version(name)}' for name in names]
(root/'requirements.observed.txt').write_text('\n'.join(lines)+'\n')
(root/'environment.freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
print('Captured exact direct dependency versions; inspect full freeze for private URLs before sharing.')
