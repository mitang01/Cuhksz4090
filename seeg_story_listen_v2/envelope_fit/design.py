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
