"""Refresh the self-contained notebook from the importable training modules."""

from pathlib import Path
import nbformat as nb

root = Path(__file__).resolve().parents[1]
book = nb.v4.new_notebook(
    metadata={
        "kernelspec": dict(name="python3", display_name="Python 3", language="python")
    }
)


def m(x):
    book.cells.append(nb.v4.new_markdown_cell(x))


def c(x):
    book.cells.append(nb.v4.new_code_cell(x))


m(
    """# VeritasAI · Image origin research
Attach a permitted dataset with camera/ and generated/ folders plus optional edited/, or a veritas_manifest.csv. Use trustworthy source labels. Set aside external generators before training. Enable GPU and internet for the first ImageNet download. No repository clone or tokens required.

The model sees the full frame and up to four frontal faces. Frequency, residual and spatial summaries are additional learned signals. Scores are conditional on the training domains. They cannot prove origin."""
)
c("""from pathlib import Path
import json, sys, torch, torchvision, cv2, sklearn, numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image as Preview
print(sys.version,torch.__version__,torchvision.__version__,cv2.__version__,sklearn.__version__)
print(torch.cuda.get_device_name(),torch.cuda.mem_get_info() if torch.cuda.is_available() else '') if torch.cuda.is_available() else print('CPU')
print('Haar face support:',hasattr(cv2,'CascadeClassifier'))""")
m(
    """## Configuration
Smoke caps each class at 32, balanced at 1,500, full uses all inputs and refits leave-one-branch-out stacks. Use 0 epochs for frozen features or 2+ for head warmup and final block tuning. Lower the batch if tuning runs out of memory. Cached features and epoch checkpoints resume under the same configuration in a retained working directory."""
)
c("""INPUT_ROOT = Path('/kaggle/input')
WORK_ROOT = Path('/kaggle/working')
CACHE_ROOT = WORK_ROOT/'cache'
OUTPUT_ROOT = WORK_ROOT/'veritasai_outputs'
TRAINING_MODE = 'balanced'
BATCH_SIZE = 16
EPOCHS = 3 if TRAINING_MODE=='balanced' else (15 if TRAINING_MODE=='full' else 0)
PATIENCE = 4
USE_AMP = torch.cuda.is_available()
import os
CLIP_WEIGHTS = None  # Optional path to the official OpenAI ViT-B-32.pt
if CLIP_WEIGHTS: os.environ["VERITAS_CLIP_WEIGHTS"] = str(CLIP_WEIGHTS)
else: os.environ.pop("VERITAS_CLIP_WEIGHTS", None)
USE_CLIP = True  # Set False for B0-only baseline
HOLDOUT = []  # Exact manifest dataset or generator names
SEED = 42
CUSTOM_IMAGE = None
STAGE = "all" # prepare, tune and features stop early. Change back to all to resume.
FACE_MARGIN = 1.25
OFFLINE_WEIGHTS = None # Set to a Path for the official B0 .pth in an attached input.
if OFFLINE_WEIGHTS:
    import hashlib, shutil
    source=Path(OFFLINE_WEIGHTS)
    if hashlib.sha256(source.read_bytes()).hexdigest() != "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934":
        raise ValueError("Unexpected ImageNet B0 weights")
    target=Path(torch.hub.get_dir())/"checkpoints"/"efficientnet_b0_rwightman-7f5810bc.pth"
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve()!=target.resolve(): shutil.copyfile(source,target)
cv2.setNumThreads(1)
WORK_ROOT.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(min(4,torch.get_num_threads()))""")
m(
    """## Shared training source
The following cell writes a private Python package under the working directory. It contains the same feature code as the Django adapter. Inspect it before running on private data."""
)
code = """if USE_CLIP:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch==2.32.0"])
package = WORK_ROOT/'veritas_lab'
package.mkdir(exist_ok=True)
(package/'__init__.py').write_text('')
"""
for n in ["v3_data", "v3", "v3_eval", "v3_train"]:
    code += (
        f"(package/'{n}.py').write_text("
        + repr((root / "ml" / f"{n}.py").read_text())
        + ")\n"
    )
c(code + """sys.path.insert(0,str(WORK_ROOT))
for key in list(sys.modules):
    if key.startswith('veritas_lab.'): del sys.modules[key]
from veritas_lab.v3_train import train
from veritas_lab.v3_data import discover,rgb
from veritas_lab.v3 import signal,views,features,decide,load_bundle,tensors""")
book.cells[-1].metadata = {"jupyter": {"source_hidden": True}}
m(
    """## Inspect source balance and potential shortcuts
Filename labels are never supplied to the classifier. Check for class-specific codecs, borders, watermarks and repeated people. Supply identity, pair and source IDs in the manifest. A perceptual hash cannot recognise every repeat."""
)
c("""print([p.name for p in sorted(INPUT_ROOT.iterdir())[:25]])
rows=list(discover(INPUT_ROOT))
if not rows: raise ValueError('Attach camera/ and generated/ folders or a veritas_manifest.csv under INPUT_ROOT.')
df=pd.DataFrame(rows).fillna('')
df['codec']=df.path.map(lambda p: Path(p).suffix.lower())
for column in ['dataset','codec','generator']:
    if column in df:
        print(pd.crosstab(df[column],df.label).head(30))
df.label.value_counts().plot.bar(title='Candidate images before grouping',rot=0)
plt.show()
example=rgb(rows[0]['path'])
gray=cv2.cvtColor(example,cv2.COLOR_RGB2GRAY)
_,_,spec,residual=signal(gray)
fig,axes=plt.subplots(1,3,figsize=(11,3))
for ax,x,title in zip(axes,[example,spec,residual],['Source','Log FFT','Residual']):
    ax.imshow(x,cmap='magma')
    ax.set_title(title)
    ax.axis('off')
plt.show()""")
m(
    """## Grouping, training, calibration and export
Training fits component heads. The separate fusion set fits logistic stacking. Calibration fits temperature and a confidence cutoff. Tests are scored only after fitting. Review training-source permissions and the split inventory before sharing outputs. A smoke archive is rejected by the installer."""
)
c("""try:
    out=train(INPUT_ROOT,WORK_ROOT,TRAINING_MODE,BATCH_SIZE,SEED,HOLDOUT,USE_AMP,EPOCHS,PATIENCE,face_margin=FACE_MARGIN,stage=STAGE,clip=USE_CLIP)
except torch.cuda.OutOfMemoryError:
    torch.cuda.empty_cache()
    raise RuntimeError("Reduce BATCH_SIZE to 4 or 1 and rerun. The interrupted run is incomplete.") from None
split=pd.read_json(out/'splits.json',dtype={'sha':str,'group':str})
assert split.groupby('group').split.nunique().max()==1
print(pd.crosstab(split.split,split.label))
print('Kept after sampling and deduplication:',len(split))
split.boxplot(column='width',by='label')
plt.show()""")
m(
    """## Evaluation
The comparison table includes each component, mean probabilities, fusion and altered test inputs. Coverage counts cases with an automated decision. Check the confusion matrix and test size before comparing scores. Research fixtures have no scientific accuracy interpretation."""
)
c("""if STAGE=="all":\n    display(pd.read_csv(out/'comparison.csv'))
    display(Preview(filename=str(out/'evaluation.png')))
    display(Preview(filename=str(out/'risk.png')))
    report=json.loads((out/'metrics.json').read_text())['fusion']
    print('Coverage',report['coverage'],'Decided accuracy',report['selective_accuracy'])
    print('Confusion matrix, true labels on rows')
    print(np.array(report['confusion']))
    manifest,heads,net=load_bundle(out,testing=True)
    print(manifest['labels'], 'Deployment eligible:',manifest['eligible'])""")
m(
    """## Custom image and attribution
The activation map explains the whole-image linear head only. Tiles show high-pass residual variation. Neither is a manipulation mask. Keep private input photographs out of public notebook outputs."""
)
c("""def predict_image(image_path):
    x=rgb(image_path)
    values,info=features(net,[x],face_head=heads["branches"].get("face"),face_margin=FACE_MARGIN)[0]
    result=decide(manifest,heads,values,info)
    print(result)
    crops=views(x,FACE_MARGIN)[0]
    with torch.no_grad():
        fmap=net.features(tensors(crops[:1],'cpu'))[0].numpy()
    h=heads['branches']['whole']
    idx=manifest['labels'].index(result['votes']['whole'])
    weights=np.array(h['weights'])/np.array(h['scale'])
    weight=weights[idx] if len(weights)>1 else weights[0]*(1 if idx else -1)
    cam=np.maximum(0,np.tensordot(weight,fmap,axes=1))
    fig,axes=plt.subplots(1,3,figsize=(11,3))
    for ax,img,title in zip(axes,[x,cam,np.reshape(info['patch_residual'],(3,3))],['Image','Whole-image CAM','Residual SD']):
        ax.imshow(img,cmap='inferno')
        ax.set_title(title)
        ax.axis('off')
    plt.show()
    return result
if CUSTOM_IMAGE and STAGE=="all": predict_image(CUSTOM_IMAGE)
else: print('Set CUSTOM_IMAGE or call predict_image(path) for a private sample.')""")
m(
    """## Download
Save veritasai_outputs and the printed ZIP from Kaggle Output. Keep the printed SHA-256 separately. A failed calibration gate leaves research files only. The installer accepts eligible trusted bundles only. Preserve the cache privately if resuming across sessions."""
)
c("""if STAGE=="all":
    import hashlib
    for f in [out/'status.json',out/'metrics.json',out/'comparison.csv',WORK_ROOT/('Smoke_ONLY.zip' if TRAINING_MODE=='smoke' else 'VeritasAI_Trained_Models.zip')]:
        if f.is_file(): print(f,f.stat().st_size,'bytes',hashlib.sha256(f.read_bytes()).hexdigest())
        else: print('No eligible archive. Inspect calibration and class counts.')
else: print('Stopped after stage', STAGE)""")
for i, cell in enumerate(book.cells):
    cell.id = f"veritas-{i:02d}"
    if cell.cell_type == "code":
        compile(cell.source, "notebook", "exec")
nb.validate(book)
nb.write(book, root / "notebooks/VeritasAI_Complete_Training_Kaggle.ipynb")
