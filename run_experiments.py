"""Reproduce model selection, held-out evaluation, figures and machine-readable results."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import warnings

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'results/.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from models import Perceptron, text_features


def load_language():
    texts=[]; labels=[]
    for language,label in [('english',0),('dutch',1)]:
        lines=(ROOT/'universal-declaration'/f'{language}.txt').read_text().splitlines()
        #Preserve every nonempty supplied line, including titles/article markers.
        lines=[x.strip() for x in lines if x.strip()]
        texts.extend(lines); labels.extend([label]*len(lines))
    with (ROOT/'data/language_eval.csv').open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    normalize=lambda s:' '.join(s.lower().split())
    normalized_train={normalize(s) for s in texts}
    assert len({normalize(r['text']) for r in rows})==80
    assert not normalized_train.intersection(normalize(r['text']) for r in rows)
    splits={}
    for split in ['dev','test']:
        selected=[r for r in rows if r['split']==split]
        y=np.array([int(r['language']=='dutch') for r in selected])
        assert np.bincount(y).tolist()==[20,20]
        splits[split]=([r['text'] for r in selected], y)
    return (texts,np.array(labels)),splits


def candidates(model,seed):
    if model=='Perceptron':
        for epochs in [10,50,100]:
            for shuffle in [False,True]:
                p=dict(max_iter=epochs,shuffle=shuffle)
                yield p,Perceptron(**p,random_state=seed)
    else:
        for c in [0.01,0.1,1,10]:
            if model=='LinearSVC':
                yield {'C':c},LinearSVC(C=c,dual=False,max_iter=20000,random_state=seed)
            else:
                for penalty in ['l2','l1']:
                    yield dict(C=c,penalty=penalty),LogisticRegression(
                        C=c,penalty=penalty,solver='liblinear',max_iter=5000,random_state=seed)


def metrics(y,pred):
    return dict(accuracy=float(accuracy_score(y,pred)),
                macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),
                confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())


def run(args):
    out=ROOT/args.output; out.mkdir(parents=True,exist_ok=True)
    raw=np.loadtxt(ROOT/'data/spambase/spambase.data',delimiter=',')
    X=raw[:,:-1]; y=raw[:,-1].astype(int)
    idx=np.arange(len(y))
    #Set test aside first, then take one ninth of the rest for dev.
    train_dev,test=train_test_split(idx,test_size=0.1,stratify=y,random_state=args.seed)
    train,dev=train_test_split(train_dev,test_size=1/9,stratify=y[train_dev],random_state=args.seed)
    np.savez(out/'spambase_split.npz',train=train,dev=dev,test=test)
    spam_meta={name:dict(n=len(ids),class_counts=np.bincount(y[ids],minlength=2).tolist())
               for name,ids in [('train',train),('dev',dev),('test',test)]}
    feature_rows={name:{tuple(row) for row in X[ids]} for name,ids in [('train',train),('dev',dev),('test',test)]}
    overlap={f'{a}_{b}':len(feature_rows[a]&feature_rows[b]) for a,b in [('train','dev'),('train','test'),('dev','test')]}
    jobs=[]
    if args.dataset in ['all','spambase']:
        jobs.append(('Spambase','provided',X[train],y[train],X[dev],y[dev],X[test],y[test],None))
    (tr_text,tr_y),lang=load_language()
    for kind in args.features:
        if args.dataset in ['all','language']:
            jobs.append(('Language',kind,text_features(tr_text,kind),tr_y,
                text_features(lang['dev'][0],kind),lang['dev'][1],
                text_features(lang['test'][0],kind),lang['test'][1],lang['test'][0]))
    summary=[]; trials=[]; predictions=[]; histories={}
    for dataset,features,Xtr,ytr,Xd,yd,Xt,yt,texts in jobs:
        #Fit on train only; dev and test should not shape the scaling.
        scaler=StandardScaler().fit(Xtr)
        Xtr=scaler.transform(Xtr); Xd=scaler.transform(Xd); Xt=scaler.transform(Xt)
        for model_name in args.models:
            best=None
            for params,model in candidates(model_name,args.seed):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always',ConvergenceWarning)
                    model.fit(Xtr,ytr)
                warning_messages=[str(w.message) for w in caught]
                score=float(accuracy_score(yd,model.predict(Xd)))
                trial=dict(dataset=dataset,features=features,model=model_name,params=params,
                           dev_accuracy=score,warnings=warning_messages)
                trials.append(trial)
                if isinstance(model,Perceptron):
                    histories[f'{dataset}/{features}/{params}']=model.mistakes_
                #First candidate wins ties: lower iteration count/C, no shuffle, L2 first.
                if best is None or score>best[0]:
                    best=(score,params,model)
            #Use the dev winner as it is, without fitting on dev again.
            score,params,model=best
            pred=model.predict(Xt)
            record=dict(dataset=dataset,features=features,model=model_name,params=params,
                train_n=len(ytr),dev_n=len(yd),test_n=len(yt),dimension=Xtr.shape[1],
                train_accuracy=float(accuracy_score(ytr,model.predict(Xtr))),dev_accuracy=score,
                **{'test_'+k:v for k,v in metrics(yt,pred).items()})
            summary.append(record)
            for i,(actual,p) in enumerate(zip(yt,pred)):
                predictions.append(dict(dataset=dataset,features=features,model=model_name,
                    index=i,true=int(actual),predicted=int(p),text=texts[i] if texts else '',
                    original_row=int(test[i]) if dataset=='Spambase' else None))
            print(f'{dataset:9} {features:16} {model_name:18} dev={score:.4f} test={record["test_accuracy"]:.4f} {params}',flush=True)
    metadata=dict(seed=args.seed,python=platform.python_version(),numpy=np.__version__,
        sklearn=sklearn.__version__,matplotlib=matplotlib.__version__,spambase=spam_meta,
        duplicate_feature_overlap=overlap,language_train_counts=np.bincount(tr_y).tolist(),
        language_eval_sha256=hashlib.sha256((ROOT/'data/language_eval.csv').read_bytes()).hexdigest(),
        selection='Maximum dev accuracy; first enumerated candidate breaks ties; no refit on dev.',
        input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in [ROOT/'data/spambase/spambase.data',
                                ROOT/'universal-declaration/english.txt',
                                ROOT/'universal-declaration/dutch.txt']},
        class_order=dict(Spambase=['not spam','spam'],Language=['English','Dutch']))
    #Save detailed outputs for inspection, but keep them out of the submission zip.
    for filename,obj in [('summary.json',summary),('trials.json',trials),('metadata.json',metadata),
                         ('predictions.json',predictions),('perceptron_histories.json',histories)]:
        (out/filename).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    fig,ax=plt.subplots(figsize=(10,4.5))
    x=np.arange(len(jobs)); width=0.23
    for j,name in enumerate(args.models):
        ax.bar(x+(j-(len(args.models)-1)/2)*width,
            [r['test_accuracy'] for r in summary if r['model']==name],width,label=name)
    ax.set_xticks(x,[f'{job[0]}\n{job[1]}' for job in jobs]); ax.set_ylim(0,1.08)
    ax.set_ylabel('Test accuracy'); ax.legend(loc='lower right'); ax.grid(axis='y',alpha=.2)
    fig.tight_layout(); fig.savefig(out/'accuracy.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(len(jobs),len(args.models),figsize=(10,3*len(jobs)),squeeze=False)
    for ax,r in zip(axes.flat,summary):
        cm=np.array(r['test_confusion_matrix']); ax.imshow(cm,cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='True',
               title=f'{r["dataset"]} / {r["features"]}\n{r["model"]}')
    fig.tight_layout(); fig.savefig(out/'confusion_matrices.png',dpi=150); plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=142)
    parser.add_argument('--dataset',choices=['all','spambase','language'],default='all')
    parser.add_argument('--models',nargs='+',choices=['Perceptron','LinearSVC','LogisticRegression'],
                        default=['Perceptron','LinearSVC','LogisticRegression'])
    parser.add_argument('--features',nargs='+',choices=['letter_counts','letter_frequency','engineered'],
                        default=['letter_counts','letter_frequency','engineered'])
    parser.add_argument('--output',default='results')
    run(parser.parse_args())
