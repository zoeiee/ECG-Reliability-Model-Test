import nbformat as nb

n = nb.v4.new_notebook(
    metadata={
        "kernelspec": {
            "name": "python3",
            "language": "python",
            "display_name": "Python 3",
        }
    }
)


def code(s):
    n.cells.append(nb.v4.new_code_cell(s))


def md(s):
    n.cells.append(nb.v4.new_markdown_cell(s))


md(
    "# PTB-XL • data audit and training examples\nUse aggregate metadata to verify coverage. Restrict visual and preprocessing experiments to eligible training rows. No patient-level exports."
)
code("""from pathlib import Path
import os
if Path.cwd().name=='notebooks':os.chdir('..')
import matplotlib.pyplot as plt
import seaborn as sns
from src.data.audit import table, FLAGS, LABELS, pd, np
from src.signal_processing.ecg import LEADS, normalize, filtered
sns.set_theme(style='whitegrid',palette='crest')
d=table()
a=d.query("eligible and split=='train'")
x=np.load('data/processed/x.npy',mmap_mode='r')
print(x.shape, 'records x samples x leads')
print(pd.read_csv('data/metadata/waveforms.csv').groupby(['hz','samples','units']).size())
display(pd.read_csv('outputs/fields.csv',index_col=0),d.groupby('patient_id').size().value_counts().sort_index(),a.device.value_counts(),a.sex.value_counts())""")
code("""fig,ax=plt.subplots(2,2,figsize=(11,7))
a[LABELS].sum().plot.bar(ax=ax[0,0],title='Statements by superclass')
sns.heatmap(a[LABELS].T@a[LABELS],annot=True,fmt='d',ax=ax[0,1],cmap='crest')
a[FLAGS].sum().plot.barh(ax=ax[1,0],title='Artifacts documented')
a.age[a.age<300].plot.hist(ax=ax[1,1],bins=20,title='Age excluding privacy sentinel')
plt.tight_layout()
print('Age masked',a.age.eq(300).sum())""")
md(
    "### Lead distributions and preprocessing\nCompare record-wise and train-wise scaling. The former forces every varying lead to unit SD, eliminating cross-record differences in scale. Filtering may change waveform edges."
)
code("""b=x[a.index]
sd=b.std(1)
display(pd.DataFrame({'min mV':b.min((0,1)),'max mV':b.max((0,1)),'median SD':np.median(sd,0)},index=LEADS))
stats=np.load('checkpoints/stats.npy')
print('Between-record SD of lead II SD, train scaling vs record scaling',np.std(sd[:,1]/stats[1,1]),np.std(sd[:,1]/np.maximum(sd[:,1],1e-7)))
t=np.arange(1000)/100
fig,ax=plt.subplots(6,2,sharex=True,figsize=(13,9))
for k,axis in enumerate(ax.flat):
    axis.plot(t,b[0,:,k],lw=.85,label='Original')
    axis.plot(t,filtered(b[0])[:,k],lw=.7,label='Filtered')
    axis.set_ylabel(LEADS[k]+' (mV)')
ax[0,0].legend(ncol=2)
fig.supxlabel('Seconds')
plt.tight_layout()""")
md(
    "### First eligible training example per annotation\nLabels may overlap. A single trace cannot establish a diagnosis or a representative class pattern."
)
code("""fig,axes=plt.subplots(5,1,sharex=True,figsize=(11,7))
for label,ax in zip(LABELS,axes):
    i=a.index[a[label]==1][0]
    ax.plot(t,x[i,:,1],lw=1)
    ax.set_ylabel(label)
fig.supylabel('Lead II (mV)')
fig.supxlabel('Seconds')
plt.tight_layout()""")
nb.write(n, "notebooks/01_ecg_eda.ipynb")

n = nb.v4.new_notebook(
    metadata={
        "kernelspec": {
            "name": "python3",
            "language": "python",
            "display_name": "Python 3",
        }
    }
)
md(
    "# Review budgets on frozen predictions\nExploratory only. Do not adjust the benchmark model or thresholds from this notebook. All results condition on the eligible fold 10 cohort."
)
code("""import json, os
from pathlib import Path
if Path.cwd().name=='notebooks':os.chdir('..')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.uncertainty.policies import curve
from src.data.audit import LABELS
name='Residual'
results=json.loads(Path('outputs/results.json').read_text())[name]
a=np.load(f'outputs/{name}.npz')
display(pd.read_csv('outputs/bootstrap.csv',index_col=0))""")
md(
    "### Calibration and workload\nThe diagonal represents agreement. Each point averages a nonempty score bin. A lower curve on the right means fewer errors per retained label."
)
code("""fig,ax=plt.subplots(1,2,figsize=(13,5))
ax[0].plot([0,1],[0,1],'--',color='grey')
for kind,v in [('Raw',results['raw']),('Calibrated',results['scores']['f1'])]:
    x,y,n=np.array(v['classes'][1]['bins']).T
    ax[0].plot(x,y,'o-',label=kind)
ax[0].set(xlabel='MI probability',ylabel='Observed fraction')
for key in results['review']:
    risk=curve(a['y'],a['pred'],a[key])
    ax[1].plot(np.arange(1,len(risk)+1)/len(risk),risk,label=key)
ax[1].set(xlabel='Coverage',ylabel='Retained Hamming loss')
for axis in ax:axis.legend()
plt.tight_layout()""")
md(
    "### Which positives moved out of the retained cohort?\nEntries overlap across columns. Review has no assumed outcome."
)
code("""p=results['review']['Entropy']['points'][3]
display(pd.DataFrame({k:p[k] for k in ['positive','deferredPositive','fn','fp','recall']},index=LABELS))
print('Deferred ECGs', p['deferred'])""")
nb.write(n, "notebooks/02_reliability.ipynb")
