import nbformat as nbf, re
from pathlib import Path
nb=nbf.v4.new_notebook(); C=nb.cells
md=lambda s:C.append(nbf.v4.new_markdown_cell(s)); code=lambda s:C.append(nbf.v4.new_code_cell(s.strip()+'\n'))
def src(f):
    s=Path('src/'+f).read_text()
    s=s.replace('ROOT=Path(__file__).resolve().parents[1]','ROOT=PROJECT').replace('from core import *\n','').replace('from core import *;','')
    return re.sub(r'^""".*?"""\n','',s,flags=re.S)
md("# 41B: Persistence and emergence in Indian district MSME registrations\nGenerated from `src/` by `make_notebook.py`; run from the repository root. Seed 42. Raw files are in `data/raw/` (see `src/00_download.py`).")
code("import time, subprocess, sys\nfrom pathlib import Path\nfrom IPython.display import display, Image\nPROJECT=Path.cwd(); START=time.time()\nassert (PROJECT/'data/raw/RSQ_2479_10082026.pdf').exists()\nfor p in ['data/derived','outputs/tables','outputs/figures']: (PROJECT/p).mkdir(parents=True,exist_ok=True)")
for title,f in [('Parse the annexure and run integrity checks','01_parse.py'),('Crosswalk to Census-2011 districts and build the panel','02_build.py'),('Labels, features, models and validation (inner tuning is GroupKFold by state: see `fit`)','core.py'),('Main analysis, sensitivities, diagnostics','03_analyse.py'),('Post hoc diagnostics (added after seeing the transfer failure)','04_extra.py'),]:
    md('## '+title); code(src(f))
md('## Revision analyses (repeated splits, intervals, permutation, power, sensitivities)')
code("import os\ndef script(f):\n    r=subprocess.run([sys.executable,'src/'+f],cwd=PROJECT,env={**os.environ,'PYTHONPATH':str(PROJECT/'src'),'PYTHONWARNINGS':'ignore'},capture_output=True,text=True); print(r.stdout[-30000:]); print(r.stderr[-3000:]); assert r.returncode==0")
code("script('06_robust.py')")
md('## Crosswalk checks and multi-parent sensitivity')
code("script('07_crosswalk.py')")
md('## Concentration forecast (post hoc)')
code("script('08_volume.py')")
code("script('09_circularity.py')")
md('## Figures')
code("script('05_figures.py')")
code("for f in sorted((PROJECT/'outputs/figures').glob('*.png')): print(f.name); display(Image(filename=str(f),width=520))")
md('## Leakage unit tests')
code("r=subprocess.run([sys.executable,'-m','pytest','-q','tests','-p','no:cacheprovider'],cwd=PROJECT,capture_output=True,text=True); print(r.stdout[-1500:]); assert r.returncode==0")
code("print(f'Total runtime: {time.time()-START:.0f} s')")
nbf.write(nb,'41B_pipeline.ipynb')
