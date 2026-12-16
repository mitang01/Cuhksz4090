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
