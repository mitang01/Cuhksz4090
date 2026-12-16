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
