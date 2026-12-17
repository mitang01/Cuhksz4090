"""Stimulus clocks and acoustic designs. Run this once before fitting."""
from pathlib import Path
import os
import wave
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


CONTROLS = {'story17':'word_combination_control', 'story18':'acoustic_playback_control'}


def wav_path(name):
    return ROOT/'stimuli_wav'/(name if name.lower().endswith('.wav') else name+'.wav')


def wav_duration(name):
    # The archived feature duration is rounded up to the 16 kHz resampling grid.
    with wave.open(str(wav_path(name)), 'rb') as w:
        return w.getnframes()/w.getframerate()


def events():
    """One presentation per row, including controls in their original positions."""
    path = ROOT/'event_stimuli.csv'
    raw = pd.read_csv(path, encoding='utf-8-sig', skipinitialspace=True, dtype=str, keep_default_na=False)
    raw.columns = raw.columns.str.strip().str.lower()
    required = ['trigger_label','stimuli_filename','silence']
    if not raw.columns.is_unique or not set(required)<=set(raw.columns):
        raise ValueError(f'{path}: expected {required}. Headers: {raw.columns.tolist()!r}')
    labels = raw['trigger_label'].str.strip().str.lower()
    onsets = [f'onset_{i}' for i in range(1,15)]
    offsets = [f'offset_{i}' for i in range(1,15)]
    if sorted(labels)!=sorted(onsets+offsets):
        raise ValueError(f'{path}: expected one onset and one offset for each ID 1–14')
    raw['stimuli_filename'] = [Path(s.strip().replace('\\','/')).name for s in raw['stimuli_filename']]
    raw = raw.set_index(labels)
    a = raw.loc[onsets,required].reset_index(drop=True)
    ends = raw.loc[offsets,required].reset_index(drop=True)
    mismatch = a['stimuli_filename']!=ends['stimuli_filename']
    if mismatch.any():
        raise ValueError(f"{path}: mismatched onset and offset filenames for {a.loc[mismatch,'trigger_label'].tolist()}")
    a['order'] = np.arange(1,15)
    a['audio'] = [Path(s).stem for s in a['stimuli_filename']]
    a['silence'] = pd.to_numeric(a['silence'])  # Legacy column for leading silence.
    a['leading_silence_s'] = a['silence']
    a['trailing_silence_s'] = pd.to_numeric(ends['silence'])

    m = pd.read_csv(FEAT/'clips.csv', encoding='utf-8-sig')
    if set(a.audio)!=set(m.audio) or a.audio.duplicated().any():
        raise ValueError(f'{path}: expected every WAV name from clips.csv exactly once per onset')
    a = a.merge(m, on='audio', how='left', validate='one_to_one').sort_values('order')
    a['condition'] = a.audio.map(CONTROLS).fillna('natural_story')
    if not (a.material_role.eq('natural_story')==a.condition.eq('natural_story')).all():
        raise ValueError('Check clips.csv: only story17 and story18 should be controls')
    a['wav_duration_s'] = a.stimuli_filename.map(wav_duration)
    if not np.allclose(a.wav_duration_s,a.duration_s,rtol=0,atol=1/16000+1e-8):
        raise ValueError('WAV duration differs from the feature archive by more than one 16 kHz sample')
    a['content_end_wav_s'] = a.wav_duration_s-a.trailing_silence_s
    a['content_duration_s'] = a.content_end_wav_s-a.leading_silence_s
    valid = (a.leading_silence_s.ge(0) & a.trailing_silence_s.ge(0) & a.content_duration_s.gt(0))
    if not valid.all():
        raise ValueError(f"Invalid leading/trailing silence in seconds: {a.loc[~valid,'audio'].tolist()}")
    return a.reset_index(drop=True)


def analysis_mask(row):
    """Keep natural-story target times inside both the content and the WAV edge guard."""
    tick = np.arange(row.native_frames)
    t = tick/HZ
    return ((row.material_role=='natural_story') & (tick>=HZ) & (tick<row.native_frames-HZ)
            & (t>=row.leading_silence_s) & (t<row.content_end_wav_s))


def audio16(row):
    sr, w = wavfile.read(wav_path(row.stimuli_filename))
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
    a['analysis_frames'] = [analysis_mask(r).sum() for r in a.itertuples()]
    print(a[['order','audio','condition','leading_silence_s','trailing_silence_s','analysis_frames']].to_string(index=False),flush=True)
    order = OUT/'order.csv'
    table = a.to_csv(index=False)
    if not order.exists() or order.read_text()!=table:
        # An earlier readout used different time windows. Keep the full GPU activations.
        for stage in ('probe','recovery'):
            status = OUT/f'{stage}.status'
            if status.exists():
                status.write_text('PENDING\n')
    order.write_text(table)
    stories = a[a.material_role=='natural_story']
    if len(stories)!=12 or stories.family.nunique()!=8:
        raise ValueError('Expected 12 clips, 8 families')
    hist = dict(np.load(FEAT/'analysis_10hz/natural_stories.npz'))
    if set(hist['audio'])!=set(stories.audio):
        raise ValueError('Decoding archive must contain exactly the 12 natural clips')
    use_bin = np.zeros(len(hist['row']),dtype=bool)
    phones = dict(np.load(HOME/'phones.npz'))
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
        phone = phones[r.audio]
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
        np.savez(CACHE/f'{r.audio}.npz', **fields, pairs=phones[r.audio+'_pairs'])
        j = np.where(hist['audio']==r.audio)[0]
        ix = hist['stimulus_tick_start'][j,None]+np.arange(5)
        keep = analysis_mask(r)
        use_bin[j] = keep[ix].all(axis=1)
        if not np.array_equal(e[ix].mean(1).astype('f4'),hist['envelope_log_rms'][j,0]):
            raise ValueError(f'{r.audio}: 10 Hz row mismatch')
        for key in linked:
            linked[key][j] = fields[key][ix].mean(1)
        preview.append([r.audio,len(e),np.corrcoef(g[ok],l[ok])[0,1],len(phones[r.audio+'_pairs']),
                        r.leading_silence_s,t[np.flatnonzero(phone[:,0]>0)[0]],r.trailing_silence_s,
                        r.content_end_wav_s,keep.sum(),use_bin[j].sum()])
    if not np.allclose(linked['L']-linked['G'],linked['C']):
        raise ValueError('Unmatched decoding bins')
    np.savez_compressed(OUT/'decoding_10hz.npz',**hist,**linked,analysis_mask=use_bin)
    cols = ['audio','frames','r_GL','matches','csv_silence_s','first_phone_s','trailing_silence_s',
            'content_end_wav_s','analysis_frames','analysis_bins_10hz']
    pd.DataFrame(preview,columns=cols).to_csv(OUT/'stimuli.csv',index=False)
    print(f'Decoding bins within the analysis window: {use_bin.sum()} / {len(use_bin)}',flush=True)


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
        # Keep the original WAV clock for lag history, HFA and network indexing.
        i = np.flatnonzero(analysis_mask(r))
        if len(i)<=200 or not np.all(np.diff(i)==1):
            raise ValueError(f'{r.audio}: insufficient contiguous analysis time')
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
