"""Audit all 18 recordings or extract bipolar HFA at 50 Hz."""
import argparse
from pathlib import Path
import anatomy
import h5py
import numpy as np
import pandas as pd
from scipy import signal, ndimage
from design import HOME, ROOT, OUT, CACHE, SUBJECTS, HZ, events, analysis_mask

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


def wav_bounds(on,fs,r):
    """DC05 anchors content onset. Keep native features on the full WAV clock."""
    start = on/fs-r.leading_silence_s
    return start,start+r.wav_duration_s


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
                wav,stop = wav_bounds(on,fs,r)
                content_end = stop-r.trailing_silence_s
                # The last pulse can end early. It is only a gross timing check.
                ok = (wav>=max(0,last.get(seg.name,0)-.001) and stop<=len(seg['words'])/fs+.001
                      and -.5<=stop-off/fs<=5)
                last[seg.name] = stop
                log.append(dict(subject=sub,h5=h.filename,anatomy=str(folder),segment=seg.name,order=r.order,audio=r.audio,
                    condition=r.condition,include_in_fit=r.material_role=='natural_story',
                    fs=fs,on=on,off=off,voice_s=on/fs if r.audio!='story18' else np.nan,
                    silence_s=r.leading_silence_s,leading_silence_s=r.leading_silence_s,
                    trailing_silence_s=r.trailing_silence_s,wav_s=wav,wav_end_s=stop,
                    wav_duration_s=r.wav_duration_s,content_start_s=on/fs,expected_content_end_s=content_end,
                    content_duration_s=r.content_duration_s,last_fall_s=off/fs,
                    last_fall_minus_expected_end_s=off/fs-content_end,
                    wav_end_minus_last_fall_s=stop-off/fs,ok=ok))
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
    report['blocks'] = log.groupby('subject').size()
    report['natural_clips'] = log.groupby('subject').include_in_fit.sum()
    report['controls'] = report.blocks-report.natural_clips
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
                wav,stop = wav_bounds(on,fs,r)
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
                # Compute the usable fraction only over the frames that enter fitting.
                fraction = np.isfinite(z[analysis_mask(r)]).mean(0)
                z[:,fraction<.8] = np.nan
                np.savez(CACHE/f'{sub}_{r.audio}.npz',y=z.astype('f4'),pairs=np.asarray(keys))
                log.extend([sub,r.audio,wav,on/fs,*key,v]
                           for key,v in zip(keys,fraction))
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
