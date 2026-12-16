# Speech envelope group analysis · version 2

Each section contains one complete file. Keep the supplied binary archive `phones.npz` beside the scripts. Submit only the numbered shell files with `sbatch`. See `README.md` for the order and audit checklist. The optional `make_phones.py` is for rebuilding the archive on the original Mac.

## 01_audit.sh

```bash
#!/bin/bash
#SBATCH --job-name=env_audit
#SBATCH --partition=gpu3node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.err

set -euo pipefail
bash run.sh audit
```

## 02_neural.sh

```bash
#!/bin/bash
#SBATCH --job-name=env_neural
#SBATCH --partition=gpu3node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.err

set -euo pipefail
bash run.sh neural
```

## 03_extract_gpu.sh

```bash
#!/bin/bash
#SBATCH --job-name=env_extract
#SBATCH --partition=gpu3node
#SBATCH --nodelist=gpu05
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.err

set -euo pipefail
bash run.sh extract
```

## 04_models_cpu.sh

```bash
#!/bin/bash
#SBATCH --job-name=env_probe
#SBATCH --partition=gpu3node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.err

set -euo pipefail
bash run.sh probe
```

## 05_recovery.sh

```bash
#!/bin/bash
#SBATCH --job-name=env_recovery
#SBATCH --partition=gpu3node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.err

set -euo pipefail
bash run.sh recovery
```

## 06_redraw.sh

```bash
#!/bin/bash
#SBATCH --job-name=env_redraw
#SBATCH --partition=gpu3node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
#SBATCH --output=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.out
#SBATCH --error=/share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit/%x_%j.err

set -euo pipefail
bash run.sh redraw
```

## run.sh

```bash
#!/bin/bash
# Shared body for the numbered Slurm jobs. Submit the numbered files only.
set -euo pipefail
cd /share/home/mitan/Cuhksz4090/seeg_story_listen_v2/envelope_fit
env_path=/share/home/mitan/.conda/envs/data-proc
export PATH="$env_path/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/results_v2/cache/mpl"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
python="$env_path/bin/python"
out=results_v2
mkdir -p "$MPLCONFIGDIR"
"$python" -c 'import sys; print(sys.executable,sys.version)'
need_stage() {
    if [[ ! -f "$out/$1.status" ]] || ! grep -qx COMPLETE "$out/$1.status"; then
        echo "The $1 job must finish successfully first." >&2
        exit 1
    fi
}
stage="$1"
case "$stage" in
  audit)
    echo RUNNING > "$out/audit.status"
    echo PENDING > "$out/neural.status"
    "$python" design.py
    "$python" preprocess.py audit
    "$python" coverage_plot.py
    ;;
  neural)
    need_stage audit
    echo RUNNING > "$out/neural.status"
    "$python" preprocess.py neural
    "$python" coverage_plot.py
    "$python" encoding.py
    "$python" figures.py
    ;;
  extract)
    need_stage audit
    echo RUNNING > "$out/extract.status"
    echo PENDING > "$out/probe.status"
    "$python" speech.py extract
    ;;
  probe)
    need_stage neural
    need_stage extract
    echo RUNNING > "$out/probe.status"
    "$python" speech.py probe
    "$python" figures.py --models
    ;;
  recovery)
    need_stage neural
    echo RUNNING > "$out/recovery.status"
    "$python" recovery.py
    ;;
  redraw)
    need_stage neural
    echo RUNNING > "$out/redraw.status"
    "$python" coverage_plot.py
    "$python" figures.py
    ;;
  *) echo "Unknown job $stage" >&2; exit 2 ;;
esac
echo COMPLETE > "$out/$stage.status"
echo "COMPLETE $stage"
```

## design.py

```python
"""Stimulus clocks and acoustic designs. Run this once before fitting."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile

ROOT = Path(os.environ.get('STORY_ROOT','/share/workspace3/ieeg/seeg/story_listen_v2'))
BASE = Path(os.environ.get('STORY_BASE','/share/home/mitan/Cuhksz4090/seeg_story_listen_v2'))
HOME = BASE / 'envelope_fit'
OUT = HOME / 'results_v2'
FEAT = BASE / 'envelope_mel_features_decode'
MODELS = Path(os.environ.get('STORY_MODELS','/share/home/mitan/models'))
SUBJECTS = [f'sub{i:03d}' for i in (1,2,4,5,7,8,9,10,11,12,13,14,17,18,19,20,21,23)]
HZ = 50
SEED = 1216
CACHE = OUT / 'cache'
CACHE.mkdir(parents=True, exist_ok=True)


def events():
    a = pd.read_csv(ROOT/'event_stimuli.csv', encoding='utf-8-sig')
    a['order'] = a.trigger_label.astype(str).str.extract(r'(\d+)\s*$')[0].astype(int)
    a['audio'] = [Path(s.strip()).stem for s in a.stimuli_filename]
    a['silence'] = pd.to_numeric(a.silence)  # embedded duration in seconds
    m = pd.read_csv(FEAT/'clips.csv', encoding='utf-8-sig')
    a = a.merge(m, on='audio', how='left', validate='one_to_one').sort_values('order')
    if (len(a)!=14 or a.file.isna().any() or a.order.nunique()!=14
            or not a.silence.between(0,10).all()):
        raise ValueError('Check 14 unique triggers, WAV stems, and silence in seconds')
    return a.reset_index(drop=True)


def audio16(row):
    name = Path(row.stimuli_filename.strip()).name
    sr, w = wavfile.read(ROOT/'stimuli_wav'/(name if name.lower().endswith('.wav') else name+'.wav'))
    if w.ndim != 1 or sr != 44100 or w.dtype != np.int16:
        raise ValueError(f'{row.audio}: expected the original mono 44100 Hz PCM16 WAV')
    return signal.resample_poly(w.astype('f4')/32768, 160, 441)


def acoustic_checks(w, e):
    # Same 64 ms windows as the archived features. Autocorrelation pitch proxy.
    if len(w)//320 != len(e):
        raise ValueError('WAV duration differs from native grid')
    frames = np.lib.stride_tricks.sliding_window_view(w,1024)[(2*np.arange(4,len(e))-7)*160]
    ft = np.fft.rfft(frames*signal.windows.hann(1024,sym=False))
    log_rms = np.log(np.maximum(np.linalg.norm(ft,axis=1)/1024,1e-8))
    if np.max(abs(log_rms-e[4:])) > .002:
        raise ValueError('WAV and E are not synchronized or differ in content')
    u = frames-frames.mean(1,keepdims=True)
    ac = np.fft.irfft(abs(np.fft.rfft(u,n=2048))**2)
    ac = ac[:,32:267]/np.maximum(ac[:,0:1],1e-10)
    voiced = (ac.max(1)>.5) & (log_rms>np.log(1e-5))
    pitch = np.where(voiced,np.log(16000/(32+ac.argmax(1))),0)
    return np.pad(np.c_[pitch,voiced],((4,0),(0,0)))


def build():
    a = events()
    a.to_csv(OUT/'order.csv',index=False)
    stories = a[a.material_role=='natural_story']
    if len(stories)!=12 or stories.family.nunique()!=8:
        raise ValueError('Expected 12 clips, 8 families')
    hist = dict(np.load(FEAT/'analysis_10hz/natural_stories.npz'))
    controls = dict(np.load(HOME/'phones.npz'))
    linked = {k:np.full(len(hist['row']),np.nan) for k in ['G','L','C']}
    preview = []
    for r in stories.itertuples():
        z = dict(np.load(FEAT/r.file))
        t = z['time_s']
        e = z['envelope_log_rms'][:,0].astype(float)
        m = z['mel_log10_power'].astype(float)
        ok = z['acoustic_valid'].astype(bool)
        if (str(z['audio'].item())!=r.audio or str(z['family'].item())!=r.family
            or not np.allclose(t,np.arange(len(e))/HZ) or m.shape!=(len(t),32)
            or not np.array_equal(ok,np.arange(len(e))>=4)):
            raise ValueError(f'Unexpected feature schema for {r.audio}')
        pitch = acoustic_checks(audio16(r),e)
        phone = controls[r.audio]
        amp = 10**(m/2)
        def change(x):
            return x-np.concatenate((x[:2],x[:-2]))
        d = change(amp)
        rises = d.clip(0)
        g = d.sum(1).clip(0)
        l = rises.sum(1)
        c = l-g
        flux = np.linalg.norm(d,axis=1)
        unit = amp/np.linalg.norm(amp,axis=1,keepdims=True)
        extra = np.c_[change(e).clip(0),np.linalg.norm(change(unit),axis=1),pitch,phone[:,2:]]
        ok[:6] = False
        fields = dict(E=e,S=amp.sum(1),P=phone[:,:2],M=m,F=flux,G=g,L=l,C=c,
                      A=amp,D=rises,X=extra)
        for v in fields.values():
            v[~ok] = np.nan
        np.savez(CACHE/f'{r.audio}.npz', **fields, pairs=controls[r.audio+'_pairs'])
        j = np.where(hist['audio']==r.audio)[0]
        ix = hist['stimulus_tick_start'][j,None]+np.arange(5)
        if not np.array_equal(e[ix].mean(1).astype('f4'),hist['envelope_log_rms'][j,0]):
            raise ValueError(f'{r.audio}: 10 Hz row mismatch')
        for key in linked:
            linked[key][j] = fields[key][ix].mean(1)
        preview.append([r.audio,len(e),np.corrcoef(g[ok],l[ok])[0,1],len(controls[r.audio+'_pairs']),
                        r.silence,t[np.flatnonzero(phone[:,0]>0)[0]]])
    if not np.allclose(linked['L']-linked['G'],linked['C']):
        raise ValueError('Unmatched decoding bins')
    np.savez_compressed(OUT/'decoding_10hz.npz',**hist,**linked)
    pd.DataFrame(preview,columns=['audio','frames','r_GL','matches','csv_silence_s','first_phone_s']).to_csv(OUT/'stimuli.csv',index=False)


def basis(bidir=False):
    lags = np.arange(-20 if bidir else 0,21)
    centers = np.arange(-18 if bidir else 2,21,4)
    h = np.exp(-.5*((lags[:,None]-centers)/2)**2)
    return lags,h/h.sum(0)


def design(bidir=False, networks=False):
    """Never filter across clips. E S P M F G L C A D X are feature blocks."""
    lags,h = basis(bidir)
    output = {}
    names = 'ESPMFGLC' if networks else 'ESPMFGLCADX'
    for r in events().query("material_role=='natural_story'").itertuples():
        z = dict(np.load(CACHE/f'{r.audio}.npz'))
        # All primary and sensitivity fits have 1 s trimmed from both ends.
        i = np.arange(50,len(z['E'])-50)
        x = np.column_stack([z[k] for k in names])
        cols = {}
        off = 1
        for k in names:
            w = z[k].reshape(len(z['E']),-1).shape[1]*len(h.T)
            cols[k] = np.arange(off,off+w)
            off += w
        y = np.empty((len(i),x.shape[1],h.shape[1]))
        for j,b in enumerate(h.T):
            y[:,:,j] = signal.lfilter(b,[1.],np.nan_to_num(x),axis=0)[i-lags[0]]
        valid = np.isfinite(x).all(1)
        if not valid[i[:,None]-lags].all():
            raise ValueError(f'Invalid lag history {r.audio}')
        output[r.audio] = (r.family,i,np.c_[np.ones(len(i)),y.reshape(len(i),-1)],z['pairs'])
    return output,cols,h


if __name__=='__main__':
    build()
```

## anatomy.py

```python
"""Exact, case-sensitive anatomy joins. The atlas decision is independent of HFA."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from design import ROOT, HOME

XYZ = ['x','y','z']
SPACE = 'MNI152NLin2009cAsym'
META = ['name','group','tissue','hemisphere','aal3']


def contacts(sub,folder=None):
    folder = Path(folder) if folder else ROOT/sub
    tag = 'sub-'+sub[3:]
    def read(suffix):
        file = folder/f'{tag}{suffix}_electrodes.tsv'
        d = pd.read_csv(file,sep='\t',dtype=str,keep_default_na=False,encoding='utf-8-sig')
        for k in META:
            d[k] = d[k].str.strip()
        for k in XYZ:
            d[k] = pd.to_numeric(d[k],errors='coerce')
        if d.name.duplicated().any() or (d.name=='').any():
            raise ValueError(f'{file}: duplicate or empty name')
        return d.set_index('name').sort_index()
    a,m = read(''),read('_space-'+SPACE)
    if not a.index.equals(m.index) or not a[META[1:]].equals(m[META[1:]]):
        raise ValueError(f'{sub}: native and MNI contact metadata disagree')
    a = a.rename(columns={k:'native_'+k for k in XYZ}).join(m[XYZ].add_prefix('mni_'))
    a = a.reset_index()
    a.insert(0,'subject',sub)
    a['number'] = [int(n[len(g):]) if g and n.startswith(g) and n[len(g):].isdigit()
                   else -1 for n,g in zip(a.name,a.group)]
    if (a.number<0).any() or a.duplicated(['group','number']).any():
        raise ValueError(f'{sub}: check shaft labels and numeric contact suffixes')
    return a.sort_values(['group','number']).reset_index(drop=True)


def channels(seg):
    # Keep duplicate labels for the audit. Never resolve them by position.
    d = pd.DataFrame(dict(name=[s.strip() for s in seg['channel_names'].asstr()[:]],
                          code=seg['channel_codes'][:]))
    d['column'] = d.index
    aux = d.name.str.match(r'^(DC\d|EKG|ECG|EOG|EMG|TRIG|MARK|SPO2|REF|AUX|MIC)',case=False)
    d['eligible_input'] = (d.code>=0)&~d.code.isin([*range(42,74),76,77])&~aux
    return d


def overrides():
    def read(file,cols):
        path = HOME/file
        if not path.exists():
            return pd.DataFrame(columns=cols)
        a = pd.read_csv(path,dtype=str,keep_default_na=False)[cols]
        if a.duplicated(['subject','name']).any():
            raise ValueError(f'Duplicate entry in {file}')
        return a
    return (read('channel_map.csv',['subject','name','code']),
            read('exclude_contacts.csv',['subject','name','reason']))


def match(a,segments,maps,exclusions):
    """Map each anatomical contact to one NK code present in every segment."""
    sub = a.subject.iloc[0]
    def lookup(df,key):
        t = df[df.subject==sub].set_index('name')[key].to_dict()
        if set(t)-set(a.name):
            raise ValueError(f'{sub}: unknown contact in {key} overrides')
        return t
    manual,bad = lookup(maps,'code'),lookup(exclusions,'reason')
    inputs = [v[v.eligible_input] for v in segments]
    rows = []
    for r in a.itertuples():
        codes = [list(v.code[v.name==r.name]) for v in inputs]
        reason = ''
        value = -1
        if r.name in manual:
            value = int(manual[r.name])
        elif any(len(z)>1 for z in codes):
            reason = 'ambiguous_name'
        elif any(len(z)==0 for z in codes):
            reason = 'missing_channel'
        elif len({z[0] for z in codes})>1:
            reason = 'inconsistent_code'
        else:
            value = int(codes[0][0])
        if value>=0 and any((v.code==value).sum()!=1 for v in inputs):
            raise ValueError(f'{sub} {r.name}: NK code {value} is missing or duplicated')
        if r.name in manual and value<0:
            raise ValueError(f'{sub} {r.name}: invalid override')
        reasons = [reason]
        if 'fake' in r.group.lower():
            reasons.append('fake_label')
        if r.name in bad:
            reasons.append('excluded_'+bad[r.name])
        if r.tissue!='gray':
            reasons.append('tissue_'+r.tissue)
        if not r.aal3.endswith(('_L','_R')):
            reasons.append('unassigned_aal3')
        elif r.aal3[-1]!=r.hemisphere:
            reasons.append('hemisphere_conflict')
        if not np.isfinite([getattr(r,k+'_'+axis) for k in ['native','mni'] for axis in XYZ]).all():
            reasons.append('invalid_xyz')
        candidates = '|'.join(map(str,sorted({int(c) for part in codes for c in part})))
        rows.append((value,candidates,r.name in manual,','.join(filter(None,reasons))))
    b = a.copy()
    b[['code','candidates','manual','reason']] = pd.DataFrame(rows,index=b.index)
    if b.loc[b.code>=0,'code'].duplicated().any():
        raise ValueError(f'{sub}: same NK input assigned to multiple contacts')
    return b


def pairs(a):
    """Adjacent contacts, with a single bilateral ROI only when both endpoints agree."""
    out = []
    for _,g in a.groupby('group',sort=False):
        records = list(g.sort_values('number').itertuples())
        for left,right in zip(records,records[1:]):
            if right.number-left.number!=1:
                continue
            same = left.aal3==right.aal3 and left.aal3.endswith(('_L','_R'))
            roi = re.sub('_[LR]$','',left.aal3) if same else 'unassigned'
            reason = [r.reason for r in (left,right) if r.reason]
            if not same:
                reason.append('atlas_boundary_or_missing')
            d = dict(subject=left.subject,first=left.name,second=right.name,include=int(not reason),
                roi=roi,hemisphere=left.hemisphere,code1=left.code,code2=right.code,
                aal3_first=left.aal3,aal3_second=right.aal3,reason='|'.join(reason))
            for prefix in ('native','mni'):
                for axis in XYZ:
                    k = prefix+'_'+axis
                    d[k] = (getattr(left,k)+getattr(right,k))/2
            out.append(d)
    return pd.DataFrame(out)
```

## preprocess.py

```python
"""Audit all 18 recordings or extract bipolar HFA at 50 Hz."""
import argparse
from pathlib import Path
import anatomy
import h5py
import numpy as np
import pandas as pd
from scipy import signal, ndimage
from design import HOME, ROOT, OUT, CACHE, SUBJECTS, HZ, events

LINE = 50
PAD = 2
BAD_MARGIN = .30
LIMIT = 10


def recording(sub):
    """Prefer the subject folder. The converter also supported a writable review root."""
    override = HOME/'recordings.csv'
    if override.exists():
        df = pd.read_csv(override,dtype=str,keep_default_na=False)
        if df.subject.duplicated().any() or not set(df.subject)<=set(SUBJECTS):
            raise ValueError('Check subject IDs in recordings.csv')
        if sub in set(df.subject):
            return Path(df.set_index('subject').loc[sub,'h5_path'])
    standard = ROOT/sub/'nk_story.h5'
    review = Path('/share/home/mitan/story_listen_v2_review')/sub/'nk_story.h5'
    return review if not standard.exists() and review.is_file() else standard


def segments(h):
    segs = [s for rec in h.values() for name,s in rec.items() if name.startswith('segment_')]
    expected = 12 if h.attrs['subject']=='sub011' else 14
    count = sum(len(s['story_blocks']) for s in segs)
    if not h.attrs['trigger_qc_pass'] or count!=expected:
        raise ValueError(f'Failed DC05 QC in {h.filename}: expected {expected} blocks, found {count}')
    if expected==12 and 'missing_story_blocks' in h.attrs:
        if not np.array_equal(h.attrs['missing_story_blocks'],[13,14]):
            raise ValueError('sub011: only story positions 13 and 14 should be missing')
    stamps = [s.attrs['nk_start_stamp'] for s in segs]
    if len(set(stamps))!=len(stamps) or len({len(s) for s in stamps})>1:
        raise ValueError(f'Ambiguous segment chronology in {h.filename}')
    return sorted(segs,key=lambda s:s.attrs['nk_start_stamp'])


def blocks(h,table):
    segs = segments(h)
    blocks = [(s,b) for s in segs for b in s['story_blocks'][:]]
    # sub011 heard the first 12 positions in trigger order, including any controls.
    for (s,b),r in zip(blocks,table.iloc[:len(blocks)].itertuples(),strict=True):
        fs = int(s.attrs['sampling_rate_hz'])
        start,end = int(b['onset_sample']),int(b['offset_sample'])
        if fs<400 or not 0<=start<end<=len(s['words']):
            raise ValueError(f'{s.name}: invalid samples or rate')
        yield s,fs,start,end,r


def audit(table):
    log,listing,matched,pairs = [],[],[],[]
    maps,excluded = anatomy.overrides()
    for sub in SUBJECTS:
        with h5py.File(recording(sub),'r') as h:
            if h.attrs['subject']!=sub:
                raise ValueError(f'Subject mismatch in {sub}')
            inputs = []
            for seg in segments(h):
                ch = anatomy.channels(seg)
                inputs.append(ch)
                listing.append(ch.assign(subject=sub,segment=seg.name))
            folder = Path(h.filename).parent
            if not (folder/('sub-'+sub[3:]+'_electrodes.tsv')).is_file():
                folder = ROOT/sub
            c = anatomy.match(anatomy.contacts(sub,folder),inputs,maps,excluded)
            matched.append(c)
            pairs.append(anatomy.pairs(c))
            last = {}
            for seg,fs,on,off,r in blocks(h,table):
                wav = on/fs-r.silence
                stop = wav+r.duration_s
                ok = (wav>=max(0,last.get(seg.name,0)-.001) and stop<=len(seg['words'])/fs+.001
                      and -.5<=stop-off/fs<=5)
                last[seg.name] = stop
                log.append(dict(subject=sub,h5=h.filename,anatomy=str(folder),segment=seg.name,order=r.order,audio=r.audio,
                    fs=fs,on=on,off=off,voice_s=on/fs,silence_s=r.silence,wav_s=wav,
                    wav_duration_s=r.duration_s,wav_end_minus_last_fall_s=stop-off/fs,ok=ok))
    contacts = pd.concat(matched,ignore_index=True)
    pairs = pd.concat(pairs,ignore_index=True)
    log = pd.DataFrame(log)
    pd.concat(listing,ignore_index=True).to_csv(OUT/'channels.csv',index=False)
    contacts.to_csv(OUT/'contacts.csv',index=False)
    contacts[contacts.code<0].to_csv(OUT/'channel_issues.csv',index=False)
    log.to_csv(OUT/'alignment_audit.csv',index=False)
    pairs.to_csv(OUT/'pairs.csv',index=False)
    keep = pairs[pairs.include==1].copy()
    keep['pair'] = keep.groupby('subject').cumcount()
    keep.to_csv(OUT/'pairs_used.csv',index=False)
    report = pd.DataFrame(index=pd.Index(SUBJECTS,name='subject'))
    report['contacts'] = contacts.groupby('subject').size()
    report['unresolved'] = contacts[contacts.code<0].groupby('subject').size()
    report['eligible_pairs'] = keep.groupby('subject').size()
    report['alignment_flags'] = (~log.ok).groupby(log.subject).sum()
    report = report.fillna(0).astype(int)
    report.to_csv(OUT/'audit_summary.csv')
    print(report.to_string(),flush=True)
    if not log.ok.all():
        raise ValueError('Review flagged alignment_audit.csv rows before fitting')
    if keep.empty or (report.unresolved==report.contacts).any():
        raise ValueError('Check channel_issues.csv and contact names')
    if (report.eligible_pairs==0).any():
        print('Warning: participants with zero eligible pairs cannot contribute to this analysis.')
    return keep


def robust(x):
    d = x-np.median(x,axis=0)
    return abs(d)/np.maximum(1.4826*np.median(abs(d),axis=0),1e-8)


def hfa(w,fs,idx):
    """w is native offset-binary data [time, pair, 2]. Filter with continuous padding."""
    raw = w.astype(float)-32768
    x = raw[:,:,0]-raw[:,:,1]
    rails = (abs(raw)>=32766).any(2)
    flat = ndimage.maximum_filter1d(raw,fs//4,axis=0)==ndimage.minimum_filter1d(raw,fs//4,axis=0)
    bad = rails | flat.any(2) | (robust(x)>LIMIT) | (robust(np.diff(x,axis=0,prepend=x[:1]))>LIMIT)
    for j in range(x.shape[1]):
        good = np.flatnonzero(~bad[:,j])
        if len(good)<fs:
            bad[:,j] = True
            x[:,j] = 0
        else:
            a = np.flatnonzero(bad[:,j])
            x[a,j] = np.interp(a,good,x[good,j])
    x = signal.sosfiltfilt(signal.butter(3,1,'high',fs=fs,output='sos'),x,axis=0)
    for f in range(LINE,161,LINE):
        b,a = signal.iirnotch(f,30,fs=fs)
        x = signal.filtfilt(b,a,x,axis=0)
    total = np.zeros_like(x)
    for lo in range(70,150,10):
        sos = signal.butter(3,[lo,lo+10],fs=fs,btype='bandpass',output='sos')
        subband = signal.sosfiltfilt(sos,x,axis=0)
        total += np.log(np.maximum(abs(signal.hilbert(subband,axis=0)),1e-8))/8
    y = signal.sosfiltfilt(signal.butter(6,15,fs=fs,output='sos'),total,axis=0)
    bad |= robust(y)>LIMIT
    bad = ndimage.maximum_filter1d(bad,2*round(fs*BAD_MARGIN)+1,axis=0)
    out = y[idx].copy()
    out[bad[idx]] = np.nan
    return out


def run(table,pairs):
    log = []
    for sub in SUBJECTS:
        tab = pairs[pairs.subject==sub]
        if tab.empty:
            continue
        keys = tab[['first','second']].to_numpy(dtype=str)
        with h5py.File(recording(sub),'r') as h:
            for seg,fs,on,off,r in blocks(h,table):
                if r.material_role!='natural_story':
                    continue
                # First DC05 rise = first voice. Native acoustic ticks start at WAV onset.
                wav = on/fs-r.silence
                stop = wav+r.duration_s
                ch = anatomy.channels(seg)
                lookup = dict(zip(ch.code[ch.eligible_input],ch.column[ch.eligible_input]))
                cols = np.array([[lookup[a],lookup[b]] for a,b in zip(tab.code1,tab.code2)])
                start = max(0,round((wav-PAD)*fs))
                end = min(len(seg['words']),round((stop+PAD)*fs))
                idx = np.rint((wav+np.arange(r.native_frames)/HZ)*fs).astype(int)-start
                words = seg['words'][start:end]
                if idx[0]<0 or idx[-1]>=len(words):
                    raise ValueError(f'{sub} {r.audio}: incomplete neural coverage')
                z = np.column_stack([hfa(words[:,c],fs,idx) for c in np.array_split(cols,(len(cols)+7)//8)])
                z[:,np.isfinite(z).mean(0)<.8] = np.nan
                np.savez(CACHE/f'{sub}_{r.audio}.npz',y=z.astype('f4'),pairs=np.asarray(keys))
                log.extend([sub,r.audio,wav,on/fs,*key,v]
                           for key,v in zip(keys,np.isfinite(z).mean(0)))
                print(sub,r.audio,'usable pairs',np.sum(np.isfinite(z).any(0)),flush=True)
    pd.DataFrame(log,columns=['subject','audio','wav_s','voice_s','first','second',
                  'fraction_valid']).to_csv(OUT/'preprocess_qc.csv',index=False)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['audit','neural'])
    stage = p.parse_args().stage
    table = events()
    pairs = audit(table)
    if stage=='neural':
        run(table,pairs)
```

## coverage_plot.py

```python
"""Anatomical inventory. Does not use any neural response or statistical result."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from design import OUT
from group import MIN_REGION_N

INK,BLUE,TEAL,MUTED = '#213849','#365F83','#307D7A','#637785'


def inventory(contacts,pairs):
    valid = contacts[contacts.aal3.str.endswith(('_L','_R'))].copy()
    valid['roi'] = valid.aal3.str[:-2]
    a = valid.groupby('roi').size().rename('contacts').to_frame()
    a['gray_contacts'] = valid[valid.tissue=='gray'].groupby('roi').size()
    a['pairs'] = pairs.groupby('roi').size()
    for h in ['L','R']:
        a['pairs_'+h] = pairs[pairs.hemisphere==h].groupby('roi').size()
    a['listeners'] = pairs.groupby('roi').subject.nunique()
    return a.fillna(0).astype(int).reset_index().sort_values(
        ['listeners','pairs','roi'],ascending=[False,False,True])


def plot(contacts,pairs,dest,preview=False):
    table = inventory(contacts,pairs)
    table.to_csv(dest.with_suffix('.csv'),index=False)
    top = table[table.listeners>=MIN_REGION_N]
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.55,
        'axes.spines.top':False,'axes.spines.right':False,'text.color':INK,
        'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':INK,'axes.edgecolor':MUTED,
        'pdf.fonttype':42,'xtick.major.size':2.5,'ytick.major.size':2.5}):
        fig = plt.figure(figsize=(8.25,max(6.6,.23*len(top)+2.3)))
        heading = 'Anatomical coverage before channel matching' if preview else 'Anatomical coverage after channel matching'
        fig.text(.055,.942,heading,fontsize=14,weight='bold')
        fig.text(.055,.895,f'{contacts.subject.nunique()} listeners     /     {len(contacts):,} contacts     /     {len(pairs):,} candidate pairs     /     {(table.pairs>0).sum()} AAL3 regions',color=MUTED,fontsize=9)
        for j,(x,y,title) in enumerate([('x','y','a    Axial projection'),('y','z','b    Sagittal projection')]):
            ax = fig.add_axes([.11,.565-.365*j,.31,.24])
            ax.axvline(0,color='#dde6ec',lw=.6)
            ax.axhline(0,color='#dde6ec',lw=.6)
            for h,col in [('L',BLUE),('R',TEAL)]:
                v = pairs[pairs.hemisphere==h]
                ax.scatter(v['mni_'+x],v['mni_'+y],s=6,c=col,lw=0,alpha=.44,label=h)
            ax.set_aspect('equal',adjustable='datalim')
            ax.set_title(title,loc='left',weight='bold',fontsize=9,pad=8)
            ax.set(xlabel=f'MNI {x} (mm)',ylabel=f'MNI {y} (mm)')
            if not j:
                ax.legend(loc='upper right',frameon=False,handletextpad=.1,borderaxespad=.1,
                          markerscale=1.5,fontsize=7)
        ax = fig.add_axes([.65,.20,.29,.605])
        ax.set_title(f'c    Regions with ≥{MIN_REGION_N} listeners',loc='left',weight='bold',fontsize=9,pad=8)
        if len(top):
            y = np.arange(len(top))
            ax.set_axisbelow(True)
            ax.grid(axis='x',color='#e4ebee',lw=.6)
            ax.barh(y,top.listeners,height=.57,color=BLUE,alpha=.83)
            for i,n in enumerate(top.listeners):
                ax.text(n+.22,i,str(n),va='center',fontsize=7)
            ax.set(yticks=y,yticklabels=[k.replace('_',' ') for k in top.roi],
                   xlabel='Listeners with an eligible pair',xlim=(0,max(top.listeners)+1.7))
            ax.tick_params(axis='y',length=0,pad=5,labelsize=7.7)
            ax.invert_yaxis()
        else:
            ax.axis('off')
            ax.text(.2,.55,'No region reaches the threshold.',ha='center')
        fig.text(.055,.090,'Each point marks one bipolar midpoint in MNI152NLin2009cAsym. Both contacts must be gray matter in the same AAL3 parcel.',fontsize=7)
        fig.text(.055,.062,'Counts precede neural quality checks and envelope screening. Each listener counts once per region across both hemispheres.',fontsize=7)
        fig.savefig(dest.with_suffix('.png'),dpi=180 if preview else 600,bbox_inches='tight',pad_inches=.12)
        if not preview:
            fig.savefig(dest.with_suffix('.pdf'),bbox_inches='tight',pad_inches=.12)
        plt.close(fig)


if __name__=='__main__':
    plot(pd.read_csv(OUT/'contacts.csv',keep_default_na=False),
         pd.read_csv(OUT/'pairs_used.csv'),OUT/'anatomical_coverage')
```

## encoding.py

```python
"""Cross-fitted screening, nested grouped ridge and paired held-out comparisons."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import linalg, stats
from design import OUT, CACHE, SEED, SUBJECTS, design

ALPHAS = (.0001,.001,.01,.1,1.,10.)
N_SHIFT = 9999
B = 'ESPMF'
CORE = {'B':B,'G':B+'G','L':B+'L','GC':B+'GC'}
MODELS = dict(CORE,M1='E',pool='S',M2='G',M3='A',M4='D',M5='AD',
              rich='EAD',free=B+'D',Gx=B+'XG',Lx=B+'XL',GCx=B+'XGC')


def screen(data,ys,families):
    """Max absolute lag correlation, null from independent circular shifts per clip."""
    rng = np.random.default_rng(SEED)
    q = np.ones((len(families),next(iter(ys.values())).shape[1]))
    shifts = {a:np.r_[0,rng.integers(100,len(i)-100,N_SHIFT)] for a,(_,i,_,_) in data.items()}
    for j in range(q.shape[1]):
        by = {}
        for a,(f,i,_,_) in data.items():
            y = ys[a][i,j].astype(float)
            good = np.isfinite(y)
            if good.mean()<.8 or np.std(y[good])<1e-8:
                continue
            good[:20] = False  # uninterrupted histories for the observed 0–400 ms lag scan
            e = np.load(CACHE/f'{a}.npz')['E'][i]
            y = np.where(good,y-np.mean(y[good]),0)
            # corr[k] compares y[t] with E[t-k]. Keep the neural mask fixed.
            def cross(u,v):
                return np.fft.irfft(np.fft.rfft(u)*np.conj(np.fft.rfft(v)),n=len(y))
            ss = cross(good,e**2)-cross(good,e)**2/good.sum()
            r = cross(y,e)/np.sqrt(np.maximum(ss,1e-16)*(y@y))
            values = r[(shifts[a][:,None]+np.arange(21))%len(y)]
            by.setdefault(f,[]).append(values)
        by = {f:np.mean(v,axis=0) for f,v in by.items()}
        for k,f in enumerate(families):
            train = [v for g,v in by.items() if g!=f]
            if len(train)>=5:
                z = abs(np.mean(train,axis=0)).max(1)
                q[k,j] = np.mean(z>=z[0])
    return stats.false_discovery_control(q,axis=1,method='bh')


def moments(x,y):
    return x.T@x,x.T@y,float(np.sum(y*y))


def combine(parts):
    return tuple(sum(v) for v in zip(*parts))


def sst(s):
    gram,cross,yy = s
    return yy-cross[0]@cross[0]/gram[0,0]


def fit(train,alpha):
    """Unpenalized intercept. Equivalent to training-only column standardization."""
    gram,xy,_ = train
    scale = np.diag(gram)-gram[0]**2/gram[0,0]
    scale = np.maximum(scale,1e-10)
    scale[0] = 0.
    return linalg.solve(gram+np.diag(alpha*scale),xy,assume_a='pos',check_finite=False)


def loss(s,w):
    gram,xy,yy = s
    return yy+np.sum(w*(gram@w-2*xy))


def nested(parts,columns,wanted,models):
    """Reuse training fits when swapping inner-validation and outer-test families."""
    scores = {f:{} for f in sorted(wanted)}
    for name,spec in models.items():
        idx = np.concatenate(([0],*[columns[k] for k in spec]))
        local = {f:(v[0][np.ix_(idx,idx)],v[1][idx],v[2]) for f,v in parts.items()}
        errors = {f:np.zeros(len(ALPHAS)) for f in wanted}
        for a,b in combinations(local,2):
            if a not in errors and b not in errors:
                continue
            train = combine(v for f,v in local.items() if f not in (a,b))
            for k,alpha in enumerate(ALPHAS):
                w = fit(train,alpha)
                if a in errors:
                    errors[a][k] += loss(local[b],w)/sst(local[b])
                if b in errors:
                    errors[b][k] += loss(local[a],w)/sst(local[a])
        for f,err in errors.items():
            train = combine(v for g,v in local.items() if g!=f)
            alpha = ALPHAS[np.argmin(err)]
            w = fit(train,alpha)
            score = 1-loss(local[f],w)/sst(local[f])
            scores[f][name] = (score,alpha,idx,w)
    return scores


def event_effect(test,models,var):
    # Pilot pairs are later feature frames. Look 40–200 ms after that timestamp.
    gains = []
    for x,y,pairs in test:
        for pair in pairs:
            j = pair[:,None]+np.arange(2,11)
            if j.min()<0 or j.max()>=len(y) or not np.isfinite(y[j]).all():
                continue
            def mse(key):
                _,_,idx,w = models[key]
                return ((y[j]-x[j][:,:,idx]@w)**2).mean((1,2))
            gains.append((mse('G')-mse('L'))/var)
    return np.mean(gains,axis=0) if gains else (np.nan,np.nan),len(gains)


def heard_design(sub,data):
    """Restrict sub011 to audited presentations, even if old cache files exist."""
    if sub!='sub011':
        return data
    audit = pd.read_csv(OUT/'alignment_audit.csv',usecols=['subject','audio'])
    heard = set(audit.loc[audit.subject==sub,'audio'])
    if len(heard)!=12:
        raise ValueError('Expected 12 audited clips for sub011. Rerun 01_audit.sh and 02_neural.sh.')
    return {a:v for a,v in data.items() if a in heard}


def person(sub,tab,data,cols,h):
    keys = list(zip(tab['first'],tab.second))
    if not keys:
        return [],[],[]
    data = heard_design(sub,data)
    ys = {}
    for a in data:
        z = dict(np.load(CACHE/f'{sub}_{a}.npz'))
        if not np.array_equal(keys,z['pairs']):
            raise ValueError(f'{sub}: stale pair order')
        ys[a] = z['y']
    fam = sorted(set(v[0] for v in data.values()))
    q = screen(data,ys,fam)
    checks,rows,trfs = [],[],[]
    for j,p in enumerate(tab.itertuples()):
        eligible = {f for k,f in enumerate(fam) if q[k,j]<.05}
        for k,f in enumerate(fam):
            checks.append([sub,j,p.roi,f,q[k,j],f in eligible])
        if not eligible:
            continue
        clips = {}
        for a,(f,i,x,pairs) in data.items():
            y = ys[a][i,j:j+1].astype(float)
            if np.isfinite(y).mean()>=.8 and np.nanstd(y)>1e-8:
                clips.setdefault(f,[]).append((x,y,pairs-i[0]))
        parts = {}
        for f,items in clips.items():
            parts[f] = combine(moments(x[ok],y[ok]) for x,y,_ in items
                               for ok in [np.isfinite(y[:,0])])
        if len(parts)<6:
            continue
        if not eligible.intersection(parts):
            continue
        results = nested(parts,cols,eligible.intersection(parts),MODELS)
        for f,mods in results.items():
            train = combine(s for key,s in parts.items() if key!=f)
            sd = np.sqrt(sst(train)/train[0][0,0])
            var = sst(parts[f])/parts[f][0][0,0]
            (high,low),count = event_effect(clips[f],mods,var)
            meta = dict(subject=sub,pair=j,roi=p.roi,family=f)
            row = dict(meta,frames=int(parts[f][0][0,0]),high=high,low=low,n_pairs=count)
            row.update({k:v[0] for k,v in mods.items()})
            row.update({'alpha_'+k:v[1] for k,v in mods.items()})
            rows.append(row)
            # Slopes returned by fit are already in original acoustic units.
            for model,keys2 in [('G','G'),('L','L'),('GC','GC'),('M1','E')]:
                _,_,idx,w = mods[model]
                for key in keys2:
                    trf = (h@w[np.isin(idx,cols[key])])[:,0]/sd
                    feature = 'G_joint' if (model,key)==('GC','G') else key
                    trfs.append(dict(meta,feature=feature,**{str(k*20):v for k,v in enumerate(trf)}))
    return rows,trfs,checks


def main():
    data,cols,h = design()
    pairs = pd.read_csv(OUT/'pairs_used.csv',keep_default_na=False)
    rows,trfs,qc = [],[],[]
    for sub in SUBJECTS:
        print('Fitting',sub,flush=True)
        a,b,c = person(sub,pairs[pairs.subject==sub],data,cols,h)
        print(f'{sub}: {len(a)} valid pair/family scores',flush=True)
        rows.extend(a)
        trfs.extend(b)
        qc.extend(c)
    pd.DataFrame(qc,columns=['subject','pair','roi','family','q','selected']).to_csv(OUT/'screen_qc.csv',index=False)
    if not rows:
        raise RuntimeError('No usable responsive pair. Check signal and alignment, do not lower the threshold post hoc.')
    pd.DataFrame(rows).to_csv(CACHE/'cv.csv',index=False)
    pd.DataFrame(trfs).to_csv(CACHE/'trf.csv',index=False)


if __name__=='__main__':
    main()
```

## group.py

```python
"""Inference units are listeners for sEEG and held-out families for fixed encoders."""
from itertools import combinations
from functools import lru_cache
from scipy.stats import false_discovery_control
import numpy as np
import pandas as pd
from design import SEED, OUT, CACHE, SUBJECTS

MIN_FAMILIES = 4
MIN_REGION_N = 6
LAGS = [str(k) for k in range(0,401,20)]
REGIONAL = ['M1','L-G','C gain']


@lru_cache(maxsize=18)
def signs(n):
    # A sign pattern and its negative are identical in a two-sided test.
    a = np.arange(2**(n-1),dtype=np.int32)[:,None]
    return 1.-2.*((a >> np.arange(n)) & 1)


def summary(x,minimum=2):
    x = np.asarray(x,float)
    x = x[np.isfinite(x)]
    n = len(x)
    result = dict(n=n,mean=x.mean() if n else np.nan,lo=np.nan,hi=np.nan,p=np.nan)
    if n>=2:
        boot = np.random.default_rng(SEED).choice(x,(10000,n)).mean(1)
        result['lo'],result['hi'] = np.percentile(boot,[2.5,97.5])
    if n>=minimum:
        result['p'] = np.mean(abs(signs(n)@x)>=abs(x.sum())-1e-12)
    return result


def holm(table):
    order = table.p.dropna().sort_values().index
    table['p_adj'] = np.nan
    p = table.loc[order,'p'].to_numpy()
    table.loc[order,'p_adj'] = np.minimum(1,np.maximum.accumulate(p*np.arange(len(p),0,-1)))
    return table


def max_test(x):
    """One sign per independent unit across all columns, max over planned effects."""
    x = np.asarray(x,float)
    n = len(x)
    if n<2:
        return np.full(x.shape[1],np.nan)
    z = x/np.maximum(np.linalg.norm(x,axis=0),1e-15)
    null = abs(signs(n)@z).max(1)
    return (null[:,None]>=abs(z.sum(0))-1e-12).mean(0)


def effects(df):
    d = df.copy()
    d['L-G'] = d.L-d.G
    d['C gain'] = d.GC-d.G
    d['G-B'] = d.G-d.B
    d['L-B'] = d.L-d.B
    d['free-L'] = d.free-d.L
    d['unique E'] = d.rich-d.M5
    d['beyond E'] = d.rich-d.M1
    d['L-G extra'] = d.Lx-d.Gx
    d['C extra'] = d.GCx-d.Gx
    for k in ['M2','M3','M4','M5','pool']:
        d[k+'-M1'] = d[k]-d.M1
    d['event'] = d.high-d.low
    return d


def aggregate(d):
    # Average eligible pairs inside each listener and family, then families equally.
    family = d.groupby(['subject','family']).mean(numeric_only=True)
    n = family.groupby(level=0).size()
    return family.loc[family.index.get_level_values(0).isin(n[n>=MIN_FAMILIES].index)]


def curves_for(trf,subjects):
    t = trf[trf.subject.isin(subjects)]
    m = t.groupby(['subject','feature','family'])[LAGS].mean().groupby(level=[0,1]).mean()
    waves = {k:m.xs(k,level=1).loc[subjects].to_numpy() for k in ['E','G','L','C','G_joint']}
    waves['C-G_joint'] = waves['C']-waves['G_joint']
    del waves['G_joint']
    x = np.hstack(list(waves.values()))
    pmax = max_test(x)
    # Average bootstrap samples in batches to limit memory.
    rng = np.random.default_rng(SEED)
    boot = np.vstack([rng.choice(x,(250,len(x)),axis=0).mean(1) for _ in range(20)])
    lo,hi = np.percentile(boot,[2.5,97.5],axis=0)
    return pd.DataFrame(dict(feature=np.repeat(list(waves),21),ms=np.tile(np.arange(0,401,20),len(waves)),
                          n=len(x),mean=x.mean(0),lo=lo,hi=hi,p_max=pmax))


def fdr(df):
    df['q'] = np.nan
    ok = df.p.notna()
    if ok.any():
        df.loc[ok,'q'] = false_discovery_control(df.loc[ok,'p'].to_numpy(),method='bh')
    return df


def regions(rows,trf,pairs):
    # All planned areas appear, including those with zero usable responders.
    within,between,curves,series,representation = [],[],[],{},[]
    for roi in sorted(pairs.roi.unique()):
        candidate = pairs[pairs.roi==roi]
        data = rows[rows.roi==roi]
        fam = aggregate(data)
        people = fam.groupby(level=0).mean()
        for k in REGIONAL:
            within.append(dict(roi=roi,effect=k,anatomical_n=candidate.subject.nunique(),
                pairs=len(candidate),**summary(people[k],MIN_REGION_N)))
        for k in ['M1','M2','M3','M4','M5','G','L','GC','B']:
            s = summary(people[k],minimum=100)
            representation.append(dict(roi=roi,model=k,**{a:s[a] for a in ['n','mean','lo','hi']}))
        if len(people)>=MIN_REGION_N:
            series[roi] = fam[REGIONAL]
            curves.append(curves_for(trf[trf.roi==roi],people.index).assign(roi=roi))
    for first,second in combinations(series,2):
        # Subtract only after matching both listener and held-out family.
        diff = (series[first]-series[second]).dropna()
        n = diff.groupby(level=0).size()
        d = diff.groupby(level=0).mean().reindex(n[n>=MIN_FAMILIES].index)
        for k in REGIONAL:
            between.append(dict(first=first,second=second,effect=k,**summary(d[k],MIN_REGION_N)))
    w = fdr(pd.DataFrame(within))
    b = fdr(pd.DataFrame(between,columns=['first','second','effect','n','mean','lo','hi','p']))
    c = pd.concat(curves,ignore_index=True) if curves else pd.DataFrame(
        columns=['feature','ms','n','mean','lo','hi','p_max','roi'])
    c['p_corrected'] = (c.p_max*len(curves)).clip(upper=1.)
    w.to_csv(OUT/'region_tests.csv',index=False)
    b.to_csv(OUT/'between_regions.csv',index=False)
    c.to_csv(OUT/'region_filters.csv',index=False)
    pd.DataFrame(representation).to_csv(OUT/'region_scores.csv',index=False)
    return w,b,c


def neural():
    rows = effects(pd.read_csv(CACHE/'cv.csv'))
    trf = pd.read_csv(CACHE/'trf.csv')
    pairs = pd.read_csv(OUT/'pairs_used.csv')
    fam = aggregate(rows)
    people = fam.groupby(level=0).mean()
    if len(people)<2:
        raise ValueError('Fewer than two eligible listeners. Inspect alignment, coverage and screen_qc.csv.')
    measures = ['L-G','C gain','G-B','L-B','free-L','L-G extra','C extra','event',
                'M1','pool-M1','M2-M1','M3-M1','M4-M1','M5-M1','unique E','beyond E']
    test = pd.DataFrame({k:summary(people[k]) for k in measures}).T
    test['p_adj'] = holm(test.drop(index='L-G')).p_adj
    test.loc['L-G','p_adj'] = test.loc['L-G','p']
    test.to_csv(OUT/'group_tests.csv',index_label='contrast')
    scores = ['M1','M2','M3','M4','M5','pool','rich','B','G','L','GC','free','high','low']
    pd.DataFrame({k:summary(people[k],minimum=100) for k in scores}).T.drop(columns='p').to_csv(
        OUT/'group_scores.csv',index_label='model')
    fam.reset_index().to_csv(CACHE/'listener_families.csv',index=False)
    sensitivity = []
    for f in fam.index.get_level_values('family').unique():
        sub = fam.drop(f,level=1).groupby(level=0).mean()
        for k in ['L-G','C gain']:
            sensitivity.append(dict(omitted=f,effect=k,**summary(sub[k])))
    pd.DataFrame(sensitivity).to_csv(OUT/'omit_family_scores.csv',index=False)
    fam.groupby(level=1)[measures].agg(['mean','count']).to_csv(OUT/'family_scores.csv')
    q = pd.read_csv(OUT/'screen_qc.csv')
    counts = q.groupby(['subject','family']).selected.agg(['size','sum'])
    actual = rows.groupby(['subject','family']).size().reindex(fam.index)
    counts['used'] = actual.reindex(counts.index,fill_value=0)
    counts.to_csv(OUT/'coverage.csv')
    curves = curves_for(trf,people.index)
    curves.to_csv(OUT/'filters.csv',index=False)
    spatial = pairs.merge(rows[rows.subject.isin(people.index)].groupby(['subject','pair']).size()
                          .rename('folds').reset_index(),on=['subject','pair'],how='left')
    spatial.folds = spatial.folds.fillna(0).astype(int)
    spatial.to_csv(OUT/'pair_coverage.csv',index=False)
    return people,test,counts,curves,spatial,regions(rows,trf,pairs)


def networks():
    d = pd.read_csv(OUT/'layer_scores.csv')
    if (set(d.context)!={'past','symmetric'} or set(d.network)!={'HuBERT','wav2vec2'}
        or set(d.layer)!=set(range(1,13)) or d.family.nunique()!=8 or len(d)!=384 or d.duplicated(['context','network','family','layer']).any()
        or d[['G','L','GC']].isna().any().any()):
        raise ValueError('Incomplete network run')
    d['L-G'] = d.L-d.G
    d['C gain'] = d.GC-d.G
    d['block'] = (d.layer-1)//4
    plots,tests = [],[]
    for (ctx,net,layer),g in d.groupby(['context','network','layer']):
        for k in ['L-G','C gain']:
            s = summary(g[k],minimum=100)
            del s['p']
            plots.append(dict(context=ctx,network=net,layer=layer,effect=k,**s))
    for ctx,t in d.groupby('context'):
        vals,meta = [],[]
        for block,g in t.groupby('block'):
            for k in ['L-G','C gain']:
                a = g.groupby(['family','network'])[k].mean().unstack()
                a['difference'] = a.HuBERT-a.wav2vec2
                for net in a:
                    vals.append(a[net].to_numpy())
                    meta.append(dict(context=ctx,network=net,block=block,effect=k,**summary(a[net])))
        for row,p in zip(meta,max_test(np.array(vals).T)):
            tests.append(dict(row,p_max=p))
    plots,tests = pd.DataFrame(plots),pd.DataFrame(tests)
    plots.to_csv(OUT/'layer_summary.csv',index=False)
    tests.to_csv(OUT/'depth_tests.csv',index=False)
    return plots,tests
```

## speech.py

```python
"""Frozen speech encoders. Input is the waveform. Readout target is all 768 units."""
import argparse
import hashlib
import json
import h5py
import numpy as np
import pandas as pd
from design import CACHE, OUT, MODELS, audio16, events, design
from encoding import CORE, moments, combine, nested

NETWORKS = {'HuBERT':'chinese-hubert-base','wav2vec2':'chinese-wav2vec2-base'}


def sha(path):
    with path.open('rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''):
            digest.update(block)
        return digest.hexdigest()


def extract(name,path,device):
    import torch
    import transformers
    from transformers import AutoModel
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('The GPU job cannot access CUDA. Check the Slurm allocation and data-proc.')
    print(name,device,torch.__version__,transformers.__version__,flush=True)
    net,info = AutoModel.from_pretrained(str(path),local_files_only=True,output_loading_info=True)
    if info.get('error_msgs'):
        raise RuntimeError(info['error_msgs'])
    if info['missing_keys'] or info['mismatched_keys']:
        raise ValueError(f'Incomplete encoder weights: {info}')
    net = net.eval().to(device)
    c = net.config
    if (c.model_type!=('hubert' if name=='HuBERT' else 'wav2vec2') or
        c.num_hidden_layers!=12 or c.hidden_size!=768 or
        list(c.conv_kernel)!=[10,3,3,3,3,2,2] or list(c.conv_stride)!=[5,2,2,2,2,2,2]):
        raise ValueError(f'Check base checkpoint at {path}')
    prep = path/'preprocessor_config.json'
    normalize = name=='HuBERT'
    if prep.exists():
        meta = json.loads(prep.read_text())
        if meta['do_normalize']!=normalize or meta['sampling_rate']!=16000:
            raise ValueError(f'Unexpected waveform processing {prep}')
    hashes = {p.name:sha(p) for p in path.iterdir() if p.suffix in ('.json','.safetensors','.bin')}
    (OUT/f'{name}_checkpoint.json').write_text(json.dumps(dict(path=str(path),normalized=normalize,
        torch=torch.__version__,transformers=transformers.__version__,sha256=hashes),indent=2))
    temp = CACHE/f'{name}.partial.h5'
    with torch.inference_mode(),h5py.File(temp,'w') as out:
        out.attrs['model'] = name
        for r in events().query("material_role=='natural_story'").itertuples():
            print('Extracting',name,r.audio,flush=True)
            audio = audio16(r)
            if normalize:
                audio = (audio-audio.mean())/np.sqrt(audio.var()+1e-7)
            dst = out.create_dataset(r.audio,(12,r.native_frames,768),dtype='f4',
                                     chunks=(1,256,768),fillvalue=np.nan)
            for start in range(50,r.native_frames-50,800):
                stop = min(start+800,r.native_frames-50)
                left = max(0,start-100)
                w = audio[left*320:(stop+100)*320]
                u = torch.as_tensor(w,device=device)[None]
                states = net(u,output_hidden_states=True,return_dict=True).hidden_states
                if len(states)!=13 or states[-1].shape[-1]!=768:
                    raise ValueError(f'{name}: expected input state and 12 transformer outputs')
                states = states[1:]
                # Stride 320. The first receptive field spans samples 0..399.
                j = np.arange(start,stop)-left-199.5/320
                lo = np.floor(j).astype(int)
                if lo.min()<0 or lo.max()+1>=states[0].shape[1]:
                    raise ValueError(f'{name} {r.audio}: invalid receptive-field support')
                wgt = (j-lo)[:,None].astype('f4')
                for layer,s in enumerate(states):
                    x = s[0].float().cpu().numpy()
                    dst[layer,start:stop] = x[lo]*(1-wgt)+x[lo+1]*wgt


    temp.replace(CACHE/f'{name}.h5')


def probe(name,data,cols,context):
    with h5py.File(CACHE/f'{name}.h5') as activations:
        for layer in range(12):
            chunks = {}
            for clip,(family,i,x,_) in data.items():
                y = activations[clip][layer,i[0]:i[-1]+1].astype(float)
                if not np.isfinite(y).all():
                    raise ValueError((name,layer,clip))
                chunks.setdefault(family,[]).append(moments(x,y))
            parts = {f:combine(items) for f,items in chunks.items()}
            result = nested(parts,cols,sorted(parts),CORE)
            for f,models in result.items():
                yield dict(network=name,layer=layer+1,context=context,family=f,
                           **{k:v[0] for k,v in models.items()},
                           **{'alpha_'+k:v[1] for k,v in models.items()})
            print(name,layer+1,context,flush=True)


def run():
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['extract','probe'])
    args = p.parse_args()
    if args.stage=='extract':
        for name,folder in NETWORKS.items():
            extract(name,MODELS/folder,'cuda')
        return
    rows = []
    for bidir in (False,True):
        data,cols,_ = design(bidir,networks=True)
        for name in NETWORKS:
            rows.extend(probe(name,data,cols,'symmetric' if bidir else 'past'))
    pd.DataFrame(rows).to_csv(OUT/'layer_scores.csv',index=False)


if __name__=='__main__':
    run()
```

## figures.py

```python
"""Group figures, editable PDF and 600 dpi PNG. No fabricated decoding values."""
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from design import CACHE, OUT, SEED, SUBJECTS, events
from group import neural, networks, summary, MIN_REGION_N

INK,BLUE,TEAL,VIOLET,GRAY = '#203448','#375E86','#30827C','#76659A','#9CACBA'
colors = [BLUE,TEAL,VIOLET]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.titlesize':8,
    'axes.titleweight':'bold','axes.titlepad':8,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.65,'axes.edgecolor':INK,'text.color':INK,'axes.labelcolor':INK,
    'xtick.color':INK,'ytick.color':INK,'xtick.major.width':.6,'ytick.major.width':.6,
    'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,'legend.fontsize':6.3,
    'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.3,'savefig.facecolor':'white'})


def panel(fig,cell,letter,title):
    a = fig.add_subplot(cell)
    a.set_title(title,loc='left')
    a.text(-.16,1.06,letter,fontsize=10,weight='bold',transform=a.transAxes,va='bottom')
    a.yaxis.set_major_locator(MaxNLocator(5))
    return a


def save(fig,name,note):
    fig.text(.055,.014,note,fontsize=6.2,color=INK)
    for ext in ['pdf','png']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.055)
    plt.close(fig)


def stars(p):
    return '–' if not np.isfinite(p) else '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'


def empty(a,text):
    a.set(xticks=[],yticks=[])
    for s in a.spines.values():
        s.set_visible(True)
        s.set_color(GRAY)
        s.set_linestyle((0,(4,4)))
    a.text(.5,.5,text,ha='center',va='center',transform=a.transAxes,fontsize=7,linespacing=1.6)


def dots(a,x,i,color,scale=1,paired_plot=False):
    v = np.asarray(x.dropna())*scale
    if not len(v):
        return
    s = summary(v,minimum=100)
    jitter = np.zeros(len(v)) if paired_plot else np.linspace(-.12,.12,len(v))
    a.scatter(i+jitter,v,s=11,color=color,alpha=.38,lw=0)
    a.plot([i,i],[s['lo'],s['hi']],lw=1.5,c=INK)
    a.scatter(i,s['mean'],s=16,marker='D',color=color,edgecolors='white',lw=.4,zorder=4)


def paired(a,data,labels,p,ylabel,scale=1):
    v = data.dropna()*scale
    if len(v)<2:
        empty(a,'Insufficient paired coverage')
        return
    a.plot([0,1],v.to_numpy().T,c=GRAY,alpha=.5,lw=.7)
    for i,k in enumerate(v):
        dots(a,v[k],i,colors[i],paired_plot=True)
    a.set(xticks=[0,1],xticklabels=labels,xlim=(-.45,1.45),ylabel=ylabel)
    lo,hi = a.get_ylim()
    a.set_ylim(lo,hi+(hi-lo)*.28)
    a.plot([0,0,1,1],[.78,.82,.82,.78],transform=a.get_xaxis_transform(),color=INK,lw=.7)
    a.text(.5,.85,f'{stars(p)}   P = {p:.3g}' if np.isfinite(p) else 'Descriptive only',
           transform=a.transAxes,ha='center')


def wave(a,curves,features):
    a.axhline(0,c=GRAY,lw=.65)
    for j,key in enumerate(features):
        q = curves[curves.feature==key]
        col = VIOLET if key=='C' else colors[j]
        a.fill_between(q.ms,q.lo,q.hi,color=col,alpha=.18,lw=0)
        a.plot(q.ms,q['mean'],c=col,label=key)
        sig = q.ms[q.p_max<.05]
        a.scatter(sig,[.04+j*.05]*len(sig),c=col,marker='_',s=25,
                  transform=a.get_xaxis_transform(),clip_on=False)
    a.margins(y=.23)
    a.set(xlabel='Lag from feature timestamp (ms)',ylabel='HFA (SD per unit)',xlim=(0,400))
    a.legend(ncol=2,loc='upper right')


def fig1(p,test,counts,curves):
    fig = plt.figure(figsize=(7.2,6.7))
    grid = fig.add_gridspec(3,6,left=.09,right=.985,bottom=.1,top=.94,hspace=.68,wspace=1.5)
    a = panel(fig,grid[0,:2],'a','Two méi–yǒu tokens')
    b = panel(fig,grid[0,2:4],'b','Band changes')
    z = dict(np.load(CACHE/'szdt3.npz'))
    for j,(i,t) in enumerate([(628,12.51),(3700,73.95)]):
        u = np.arange(-3,3)
        a.plot(20*u,z['E'][i+u],c=colors[j],marker='o',ms=2.7,label=f'{t:.2f} s')
        b.bar(np.arange(1,33)+.38*j-.19,z['A'][i]-z['A'][i-2],.38,color=colors[j],alpha=.85)
    a.axvspan(-40,0,color=GRAY,alpha=.13)
    a.set(xticks=[-60,-40,-20,0,20,40],xlabel='From later frame (ms)',ylabel='Log RMS')
    a.legend()
    b.axhline(0,color=GRAY,lw=.6)
    b.set(xticks=[1,10,20,32],xlabel='Mel band',ylabel='Amplitude change')
    c = panel(fig,grid[0,4:],'c','Decoding E')
    empty(c,'Envelope reconstruction\nNeural-only test R²\nvs shifted null\nPending decoding results')
    d = panel(fig,grid[1,:3],'d','Bipolar coverage')
    d.set_ylabel('Pairs per listener')
    for j,k in enumerate(['size','sum','used']):
        dots(d,counts.groupby(level=0)[k].mean().reindex(SUBJECTS,fill_value=0),j,colors[j])
    d.set(xticks=range(3),xticklabels=['Screened','Responsive','Analyzed'],xlim=(-.5,2.5),ylim=(0,None))
    e = panel(fig,grid[1,3:],'e','Envelope response')
    wave(e,curves,['E'])
    f = panel(fig,grid[2,:3],'f','Held-out encoding')
    f.axhline(0,color=GRAY,lw=.65)
    for j,k in enumerate(['M1','M2','M3','M4','M5']):
        dots(f,p[k],j,colors[j%3])
        key = k if j==0 else k+'-M1'
        f.text(j,.92,stars(test.loc[key,'p_adj']),transform=f.get_xaxis_transform(),ha='center')
    f.set(xticks=range(5),xticklabels=['M1\nE','M2\nG','M3\nBands','M4\nRises','M5\nBoth'],ylabel='Test R²')
    f.margins(x=.1,y=.21)
    g = panel(fig,grid[2,3:],'g','Incremental prediction')
    g.axhline(0,color=GRAY,lw=.65)
    for j,k in enumerate(['unique E','beyond E']):
        dots(g,p[k],j,colors[j],100)
        g.text(j,.92,stars(test.loc[k,'p_adj']),transform=g.get_xaxis_transform(),ha='center')
    g.set(xticks=[0,1],xticklabels=['E added to M5','M5 added to E'],xlim=(-.55,1.55),ylabel='ΔR² (percentage points)')
    g.margins(y=.23)
    save(fig,'Fig1_encoding',f'{len(p)} listeners. Diamonds and bands show means and 95% bootstrap intervals. Coverage is averaged across folds.\n'
         'M1 vs zero, M2–M5 vs M1. Holm correction. * P < .05, ** P < .01, *** P < .001. Filter marks use a joint maximum test.')


def gains(ax,test,keys,labels):
    ax.axvline(0,c=GRAY,lw=.65)
    for j,k in enumerate(keys):
        s = test.loc[k]
        col = VIOLET if k.startswith('C') else BLUE
        ax.plot([100*s.lo,100*s.hi],[j,j],color=col,lw=1.6)
        ax.scatter(100*s['mean'],j,c=col,s=17)
        ax.text(1.02,j,stars(s.p_adj),transform=ax.get_yaxis_transform(),va='center')
    ax.set(yticks=np.arange(len(labels)),yticklabels=labels,
           xlabel='ΔR² (percentage points)',ylim=(len(keys)-.45,-.55))


def network_panels(fig,grid,letters,models,key):
    a = panel(fig,grid[2,0],letters[0],'Speech encoders')
    b = panel(fig,grid[2,1],letters[1],'Depth comparisons')
    if models is None:
        empty(a,'Awaiting layer scores')
        empty(b,'Awaiting depth tests')
        return
    plots,tests = models
    a.axhline(0,lw=.65,c=GRAY)
    for k,net in enumerate(['HuBERT','wav2vec2']):
        q = plots[(plots.context=='past')&(plots.effect==key)&(plots.network==net)]
        a.plot(q.layer,100*q['mean'],c=colors[k],marker='o',ms=2.7,label=net)
        a.fill_between(q.layer,100*q.lo,100*q.hi,color=colors[k],alpha=.16,lw=0)
    a.set(xticks=[1,4,8,12],xlim=(.7,12.3),xlabel='Transformer layer',ylabel='ΔR² (percentage points)')
    a.yaxis.get_major_formatter().set_useOffset(False)
    a.legend(ncol=2,loc='upper center')
    lo,hi = a.get_ylim()
    a.set_ylim(lo,hi+.26*(hi-lo))
    b.axis('off')
    b.set(xlim=(0,1),ylim=(0,1))
    for k,label in enumerate(['HuBERT','wav2vec2','Paired Δ']):
        b.text(.01,.64-.21*k,label,color=colors[k],fontsize=7)
    for block in range(3):
        x = .375+.245*block
        b.text(x,.86,['1–4','5–8','9–12'][block],ha='center',weight='bold')
        for k,net in enumerate(['HuBERT','wav2vec2','difference']):
            r = tests[(tests.context=='past')&(tests.effect==key)&(tests.block==block)&(tests.network==net)].iloc[0]
            b.text(x,.64-.21*k,f"{100*r['mean']:+.2g} {stars(r.p_max)}",ha='center',color=colors[k],fontsize=6.4)
    b.axhline(.795,lw=.55,c=GRAY)
    b.text(.01,.02,'Paired Δ = HuBERT − wav2vec2',fontsize=6.5)


DEPTH_NOTE = ('Network intervals use eight story families. Exploratory depth tests use max correction over 18 contrasts.\n'
              'Intervals show 95% bootstrap limits. * P < .05, ** P < .01, *** P < .001. ns, non-significant.')


def fig2(p,test,curves,models):
    fig = plt.figure(figsize=(7.2,7.25))
    grid = fig.add_gridspec(3,2,left=.115,right=.96,bottom=.146,top=.945,hspace=.68,wspace=.5)
    a = panel(fig,grid[0,0],'a','Which operation comes first?')
    a.axis('off')
    for j,(label,s,v) in enumerate([('G','Pool changes, then keep a rise','[+4 − 3]₊ = 1'),
                                   ('L','Keep rises, then pool','[+4]₊ + [−3]₊ = 4')]):
        a.text(.015,.78-.46*j,label,color=colors[j],weight='bold',fontsize=13)
        a.text(.14,.81-.46*j,s,fontsize=7.6)
        a.text(.14,.625-.46*j,v,color=colors[j],fontsize=9)
    b = panel(fig,grid[0,1],'b','Two constrained models')
    paired(b,p[['G','L']],['B + G','B + L'],test.loc['L-G','p_adj'],'Test R²')
    c = panel(fig,grid[1,0],'c','Prediction gains')
    gains(c,test,['L-G','L-G extra','G-B','L-B','free-L'],['R²(L) − R²(G)','Extended','G vs B','L vs B','Free − L'])
    d = panel(fig,grid[1,1],'d','Separate temporal filters')
    wave(d,curves,['G','L'])
    network_panels(fig,grid,'ef',models,'L-G')
    save(fig,'Fig2_G_vs_L',f'{len(p)} listeners. Positive ΔR² favors within-band rises. B denotes shared controls. Free uses 32 rise filters.\n'
         'R²(B + L) − R²(B + G) is primary. Other scalar contrasts use Holm correction. Lag marks use a maximum test across filters.\n'
         'Network ΔR² is in percentage points. '+DEPTH_NOTE)


def fig3(p,test,curves,models):
    fig = plt.figure(figsize=(7.2,8.9))
    grid = fig.add_gridspec(4,2,left=.115,right=.96,bottom=.123,top=.953,hspace=.72,wspace=.5,
                           height_ratios=[1,1,1,.7])
    a = panel(fig,grid[0,0],'a','Rises hidden by pooling')
    a.axis('off')
    a.text(.015,.81,'C = L − G',fontsize=11,weight='bold',color=VIOLET)
    a.text(.015,.6,'A rise in one band can coincide with a fall\nin another. C measures the offset portion.',fontsize=7.2)
    z = np.load(CACHE/'szdt3.npz')
    a.text(.015,.33,'Two méi–yǒu transitions in szdt3',fontsize=7.2,weight='bold')
    for j,(i,t) in enumerate([(628,12.51),(3700,73.95)]):
        a.text(.015+j*.5,.066,f"{t:.2f} s\nC = {z['C'][i]:.3f}",fontsize=7.4,color=VIOLET)
    b = panel(fig,grid[0,1],'b','Does adding C improve prediction?')
    gains(b,test,['C gain','C extra'],['C | G','C | G⁺'])
    c = panel(fig,grid[1,0],'c','Response to C in the joint fit')
    wave(c,curves,['C'])
    d = panel(fig,grid[1,1],'d','Matched phone transitions')
    paired(d,p[['low','high']],['Low C','High C'],test.loc['event','p_adj'],'Error gain (×100)',100)
    network_panels(fig,grid,'ef',models,'C gain')
    for j,(title,caption) in enumerate([('Decoding C','Neural-only reconstruction of C\nTest R² vs shifted null'),
                            ('Conditional decoding','Acoustics + neural data vs acoustics alone\nIncremental test R² for C')]):
        ax = panel(fig,grid[3,j],'gh'[j],title)
        empty(ax,caption+'\nPending decoding results')
    save(fig,'Fig3_C_followup',f'{len(p)} listeners. C | G is the gain from adding C to B + G. ⁺ Extended controls. Neural scalar tests use Holm correction.\n'
         'Lag marks use a maximum test. Error gain is MSE(G) − MSE(L) divided by held-out HFA variance.\n'
         'Network effects show incremental C gain in percentage points. '+DEPTH_NOTE)


def spatial_figure(spatial,within,key,title,filename):
    eligible = within[(within.effect==key)&within.q.notna()].sort_values(['n','roi'],ascending=[False,True])
    fig = plt.figure(figsize=(7.3,max(4.2,1.7+.25*len(eligible))))
    grid = fig.add_gridspec(1,2,left=.095,right=.91,bottom=.24,top=.85,wspace=.78,width_ratios=[1,1.05])
    a = panel(fig,grid[0,0],'a','Bipolar midpoints')
    a.scatter(spatial.mni_x,spatial.mni_y,s=5,c='#B5BEC8',alpha=.45,edgecolors='none',label='Eligible')
    used = spatial[spatial.folds>0]
    a.scatter(used.mni_x,used.mni_y,s=7,c=BLUE,alpha=.6,edgecolors='none',label='Analyzed')
    sig = used[used.roi.isin(eligible.loc[eligible.q<.05,'roi'])]
    a.scatter(sig.mni_x,sig.mni_y,s=17,edgecolors=TEAL,facecolors='none',lw=.85,label='Region q < .05')
    a.set_aspect('equal',adjustable='box')
    a.set(xlabel='MNI x (mm)',ylabel='MNI y (mm)')
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.21),ncol=3,fontsize=5.9,handletextpad=.15,columnspacing=.4)
    b = panel(fig,grid[0,1],'b',title)
    if eligible.empty:
        empty(b,f'No region with ≥{MIN_REGION_N} eligible listeners')
    else:
        b.axvline(0,c=GRAY,lw=.65)
        for i,r in enumerate(eligible.itertuples()):
            color = VIOLET if key=='C gain' else TEAL if r.q<.05 else BLUE
            b.plot([100*r.lo,100*r.hi],[i,i],c=color,alpha=.78)
            b.scatter(100*r.mean,i,s=17,c=color,edgecolors='white',lw=.3,zorder=3)
            b.text(1.035,i,stars(r.q),ha='left',va='center',transform=b.get_yaxis_transform())
        b.set(yticks=range(len(eligible)),yticklabels=[f"{r.roi.replace('_',' ')}  ({r.n})" for r in eligible.itertuples()],
              ylim=(len(eligible)-.4,-.6),xlabel='Test R² (%)' if key=='M1' else 'ΔR² (percentage points)')
        b.tick_params(axis='y',labelsize=6.7,length=0)
    save(fig,filename,'AAL3 regions pool hemispheres. Numbers in parentheses count listeners with at least four usable families.\n'
         '95% bootstrap intervals. * q < .05, ** q < .01, *** q < .001 across regional tests. Rings mark regional significance only.')



def regional_details(within,between,rt,key,title,filename):
    """Show regional time courses and paired tests in separate files by question."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('cool_effect',['#645493','#F8FAFB','#25796F'])
    areas = within[(within.effect==key)&within.q.notna()].sort_values(['n','roi'],ascending=[False,True])
    names = list(areas.roi)
    n = len(names)
    labels = [v.replace('_',' ') for v in names]
    features = {'M1':['E'],'L-G':['G','L'],'C gain':['C']}[key]
    group = between[(between.effect==key)&between.q.notna()]
    height = max(1.15,.17*n)
    fig = plt.figure(figsize=(7.2,len(features)*(height+1.1)+7.0))
    grid = fig.add_gridspec(len(features)+1,1,left=.24,right=.955,bottom=.15,top=.95,
                            hspace=.45,height_ratios=[height]*len(features)+[4.2])
    for j,feature in enumerate(features):
        ax = panel(fig,grid[j,0],'ab'[j],f'{feature} response by region')
        if not n:
            empty(ax,'Insufficient regional coverage')
            continue
        d = rt[rt.feature==feature]
        v = d.pivot(index='roi',columns='ms',values='mean').loc[names].to_numpy()
        q = d.pivot(index='roi',columns='ms',values='p_corrected').loc[names].to_numpy()
        limit = max(np.abs(v).max(),1e-8)
        im = ax.imshow(v,cmap=cmap,vmin=-limit,vmax=limit,aspect='auto')
        y,x = np.where(q<.05)
        ax.scatter(x,y,s=8,facecolor=INK,edgecolor='white',linewidth=.35)
        ax.set(yticks=range(n),yticklabels=labels,xticks=range(0,21,5),
               xticklabels=range(0,401,100),xlabel='Lag (ms)')
        ax.tick_params(axis='y',labelsize=6.4)
        fig.colorbar(im,ax=ax,pad=.03,aspect=15).set_label('HFA SD per unit')
    ax = panel(fig,grid[-1,0],'bc'[len(features)-1],title+'   /   paired regional differences')
    if group.empty:
        empty(ax,'Insufficient shared listener coverage for paired regional tests')
    else:
        m = np.full((n,n),np.nan)
        sig = np.zeros((n,n),bool)
        for r in group.itertuples():
            i,j = names.index(r.first),names.index(r.second)
            m[i,j],m[j,i] = 100*r.mean,-100*r.mean
            sig[i,j]=sig[j,i]=r.q<.05
        ax.set_facecolor('#DFE5EB')
        limit = max(np.nanmax(abs(m)),1e-8)
        im = ax.imshow(m,cmap=cmap,vmin=-limit,vmax=limit,aspect='equal')
        y,x = np.where(sig)
        ax.scatter(x,y,marker='*',s=24,c=INK,edgecolors='white',linewidth=.3)
        ax.set(xticks=range(n),yticks=range(n),xticklabels=labels,yticklabels=labels)
        ax.tick_params(axis='x',labelrotation=90,labelsize=6.3)
        ax.tick_params(axis='y',labelsize=6.3)
        fig.colorbar(im,ax=ax,pad=.045,shrink=.8).set_label('Row − column (percentage points)')
    save(fig,filename,'Dots mark lag effects corrected over filters, lags and regions. Stars mark paired regional differences at q < .05.\n'
         'Gray cells are untested. Each comparison uses the same listeners and shared held-out families across both regions.')


def main():
    p,test,counts,curves,spatial,(within,between,rt) = neural()
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',action='store_true')
    status = OUT/'probe.status'
    ready = status.exists() and status.read_text().strip()=='COMPLETE'
    models = networks() if parser.parse_args().models or ready else None
    fig1(p,test,counts,curves)
    fig2(p,test,curves,models)
    fig3(p,test,curves,models)
    for key,title,name in [('M1','Envelope encoding','FigS1_regions_E'),
                           ('L-G','L versus G','FigS2_regions_G_vs_L'),
                           ('C gain','Additional C information','FigS3_regions_C')]:
        spatial_figure(spatial,within,key,title,name)
        regional_details(within,between,rt,key,title,name+'_details')
    print('Group results:',OUT,flush=True)


if __name__=='__main__':
    main()
```

## recovery.py

```python
"""Optional conditional recovery check with actual masks and shifted HFA noise."""
import numpy as np
import pandas as pd
from design import CACHE, OUT, SEED, design
from encoding import B, combine, fit, heard_design
from group import MIN_FAMILIES

REPS = 200


def simulate(sub,j,cv,data,cols):
    # Shift within each clip, using the same random fractions across this listener's pairs.
    rng = np.random.default_rng(SEED+int(sub[-3:]))
    stats = {}
    for a,(fam,i,x,_) in heard_design(sub,data).items():
        shift = rng.uniform(.10,.90,REPS)
        raw = np.load(CACHE/f'{sub}_{a}.npz')['y'][i,j].astype(float)
        ok = np.isfinite(raw)
        if ok.mean()<.8 or raw[ok].std()<1e-8:
            continue
        y = raw[ok]
        # The null retains local temporal structure within the usable sample sequence.
        noise = ((y-y.mean())/y.std())[(np.arange(len(y))[:,None]+(shift*len(y)).astype(int))%len(y)]
        # Columns at a 120 ms basis center. The mixed generator has equal G and L weights.
        e,g,l,f = [x[ok,cols[k][1]] for k in 'EGLF']
        gen = np.c_[e,g,l,(g+l)/2,f]
        gen = (gen-gen.mean(0))/gen.std(0)
        z = np.c_[gen,noise]
        u = x[ok]
        stats.setdefault(fam,[]).append((u.T@u,u.T@z,z.T@z))
    parts = {f:combine(s) for f,s in stats.items()}
    results = {}
    for row in cv.itertuples():
        f = row.family
        train = combine(s for key,s in parts.items() if key!=f)
        gram,xy,yy = parts[f]
        errors = {}
        for name in ('G','L'):
            idx = np.concatenate(([0],*[cols[k] for k in B+name]))
            w = fit((train[0][np.ix_(idx,idx)],train[1][idx],0),getattr(row,'alpha_'+name))
            cross = xy[idx].T@w
            errors[name] = yy-cross-cross.T+w.T@gram[np.ix_(idx,idx)]@w
        diff = errors['G']-errors['L']
        var = yy-np.outer(xy[0],xy[0])/gram[0,0]
        for truth,k in [('noise',0),('E',0),('G',1),('L',2),('mixed',3),('flux',4)]:
            for ratio in ([0.] if k==0 else [.001,.01,.05]):
                w = np.zeros(5)
                w[0] = .4 if truth!='noise' else 0.
                w[k] += np.sqrt(ratio)
                def quadratic(m):
                    return w@m[:5,:5]@w+2*w@m[:5,5:]+m.diagonal()[5:]
                results[f,truth,ratio] = quadratic(diff)/quadratic(var)
    return results


if __name__=='__main__':
    data,cols,_ = design(networks=True)
    cv = pd.read_csv(CACHE/'cv.csv')
    cv = cv.groupby('subject').filter(lambda x:x.family.nunique()>=MIN_FAMILIES)
    rows = []
    for (sub,j),table in cv.groupby(['subject','pair']):
        print('Conditional recovery',sub,j,flush=True)
        for (fam,truth,strength),v in simulate(sub,j,table,data,cols).items():
            rows.append([sub,fam,truth,strength,*v])
    keys = ['subject','family','truth','variance_ratio']
    d = pd.DataFrame(rows,columns=keys+list(range(REPS)))
    m = d.groupby(keys).mean().groupby(level=[0,2,3]).mean().groupby(level=[1,2]).mean()
    out = []
    for (truth,ratio),v in m.iterrows():
        out.append([truth,ratio,REPS,v.mean(),(v>0).mean(),(v<0).mean()])
    pd.DataFrame(out,columns=['truth','variance_ratio','reps','mean_delta_R2',
                'L_wins_fraction','G_wins_fraction']).to_csv(OUT/'conditional_recovery.csv',index=False)
```

## make_phones.py

```python
"""Optional rebuild on the Mac using the annotations and pilot from the prior plan."""
from pathlib import Path
import re,unicodedata
import numpy as np
import pandas as pd

base = Path.home()/'Documents/skill'
src = base/'Temporal-Decompostion-of-Speech-Models/stimuli'
pairs = pd.read_csv(base/'output/envelope-study/mel-pilot/matched-events.csv')
groups = ['a aj aw e ej i o ow u y ə','p t k ʔ','ts tɕ ʈʂ','f s x ɕ ʂ ʐ z','m n ŋ ɲ','j w ɥ ɻ l ʎ']
out = {}
for clip,table in pairs[pairs['mode']=='class'].groupby('clip'):
    p = src/f'{clip}.TextGrid'
    body = p.read_text(encoding='utf-8-sig').split('name = "phones"')[1].split('item [')[0]
    rows = re.findall(r'xmin = ([.0-9]+)\s+xmax = ([.0-9]+)\s+text = "([^"]*)"',body)
    f = Path.home()/'Downloads/envelope_mel_features_decode/native_50hz'/f'{clip}.npz'
    t = np.load(f)['time_s']
    v = np.zeros((len(t),10))
    prev = None
    for a,b,s in rows:
        a,b = float(a),float(b)
        k = np.searchsorted(t,a)
        if k>=len(t):
            continue
        if s in ('','sil','sp','spn','<unk>'):
            if b-a>=.15:
                v[k,2] = 1
            continue
        v[k,0] += 1
        v[k,3] = np.log1p(a-prev) if prev is not None else 0
        prev = a
        v[(t>=a)&(t<b),1] = 1
        root = ''.join(c for c in s if c not in '˥˦˧˨˩ʲʷʰ' and not unicodedata.combining(c))
        for j,g in enumerate(groups):
            if root in g.split():
                v[k,4+j] = 1
    if len(rows)<100 or abs(float(rows[-1][1])-t[-1])>.1:
        raise ValueError(clip)
    out[clip] = v
    out[clip+'_pairs'] = np.rint(table[['high_time_s','low_time_s']].to_numpy()*50).astype(int)
if len(out)!=24 or sum(len(v) for k,v in out.items() if k.endswith('_pairs'))!=108:
    raise ValueError('Unexpected pilot version')
np.savez_compressed(Path(__file__).with_name('phones.npz'),**out)
```

## requirements.txt

```text
numpy>=1.26
pandas>=2.1
scipy>=1.11
matplotlib>=3.8
h5py>=3.10
```

## requirements-models.txt

```text
-r requirements.txt
torch==2.11.0
transformers==5.16.1
huggingface-hub==1.8.0
tokenizers==0.23.2
safetensors==0.8.0
```
