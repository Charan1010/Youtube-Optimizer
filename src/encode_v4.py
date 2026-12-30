"""Offline pretrained MiniLM title/description/tag embeddings. No network at inference.
Place official tokenizer.json and ONNX model in --model-dir; no trust_remote_code.
"""
import argparse,hashlib,json,re
from pathlib import Path
import numpy as np
from validate_augmented import load_source,prepare_sources
MODEL_SHA='b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21'
def texts(df):
    # Remove links; do not send records outside this machine.
    return (df.title.fillna('').astype(str).tolist(),
            df.description.fillna('').astype(str).str.replace(r'https?://\S+',' ',regex=True).tolist(),
            (df.tags.fillna('').astype(str)+' '+df.hashtags.fillna('').astype(str)).tolist())
def encode(text,tokenizer,session,maxlen=128,batch=48):
    tokenizer.enable_truncation(max_length=maxlen);tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
    outs=[]
    names={i.name for i in session.get_inputs()}
    for s in range(0,len(text),batch):
        tokenized=tokenizer.encode_batch(text[s:s+batch])
        mask=np.array([t.attention_mask for t in tokenized],dtype=np.int64)
        inputs={'input_ids':np.array([t.ids for t in tokenized],dtype=np.int64),'attention_mask':mask,
                'token_type_ids':np.array([t.type_ids for t in tokenized],dtype=np.int64)}
        h=session.run(None,{k:v for k,v in inputs.items() if k in names})[0]
        if h.ndim!=3 or h.shape[-1]!=384:raise ValueError(f'Unexpected MiniLM shape {h.shape}')
        pooled=(h*mask[:,:,None]).sum(1)/np.maximum(mask.sum(1,keepdims=True),1)
        pooled/=np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-12)
        outs.append(pooled.astype(np.float32))
        if s%960==0:print('embedded',min(len(text),s+batch),'/',len(text),flush=True)
    return np.concatenate(outs,axis=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('--original',required=True);p.add_argument('--small',required=True);p.add_argument('--model-dir',required=True);p.add_argument('--out',required=True);p.add_argument('--confirm-data-rights',action='store_true',help='Confirm documented authorization for this specific data and analytical use; not a substitute for provider approval.');a=p.parse_args()
    if not a.confirm_data_rights:p.error('Confirm the dataset and analytics use are authorized before processing.')
    from tokenizers import Tokenizer
    import onnxruntime as ort
    model=Path(a.model_dir)/'model.onnx';tokenizer_path=Path(a.model_dir)/'tokenizer.json'
    if hashlib.sha256(model.read_bytes()).hexdigest()!=MODEL_SHA:raise ValueError('Official model SHA256 mismatch')
    tokenizer=Tokenizer.from_file(str(tokenizer_path));opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(model),sess_options=opts,providers=['CPUExecutionProvider'])
    _,_,_,merged=prepare_sources(load_source(a.original),load_source(a.small))
    arrays=[]
    for label,t,maxlen in zip(('title','description','tags'),texts(merged),(96,128,96)):
        print(label,flush=True);arrays.append(encode(t,tokenizer,session,maxlen=maxlen))
    np.savez_compressed(a.out,video_id=merged.video_id.to_numpy(dtype=str),title=arrays[0],description=arrays[1],tags=arrays[2])
    print('Saved private embedding cache',len(merged),[x.shape for x in arrays],flush=True)
if __name__=='__main__':main()
