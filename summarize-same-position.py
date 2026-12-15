import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

tf.config.set_visible_devices([], 'GPU')
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(1)
parser=argparse.ArgumentParser()
parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--results',type=Path,required=True)
args=parser.parse_args()
project=args.project
root=args.results
rows=[]
families=[]
for ds,filename,label in [('ton_iot','train_test_network.csv','type'),('edge_iiot','ML-EdgeIIoT-dataset.csv','Attack_type')]:
    raw=pd.read_csv(project/filename,usecols=[label])[label]
    with np.load(project/'prepared_corrected_grouped'/ds/'validation.npz') as data:
        x=data['X'][...,None];y=data['y']
    for seed in (7,42,123,2024):
        run=root/'primary'/f'{ds}_cnn_lstm_seed{seed}'
        tf.keras.backend.clear_session()
        model=tf.keras.models.load_model(str(run/'inference.h5'),compile=False)
        scores=model.predict(x,batch_size=1024,verbose=0)[:,1].astype(np.float64)
        pred=pd.read_csv(run/'predictions.csv')
        np.savez_compressed(run/'validation-scores.npz',y=y,score=scores)
        for budget in (.001,.01,.05):
            benign=np.sort(scores[y==0])[::-1]
            allowed=int(np.floor(budget*len(benign)))
            threshold=np.nextafter(benign[allowed],np.inf)
            assert (scores[y==0]>=threshold).sum()<=allowed
            yy=pred.truth.to_numpy();pp=pred.attack_probability.to_numpy()>=threshold
            tn,fp,fn,tp=confusion_matrix(yy,pp,labels=[0,1]).ravel()
            rows.append(dict(dataset=ds,model='cnn_lstm_same',seed=seed,budget=budget,threshold=threshold,TN=tn,FP=fp,FN=fn,TP=tp,accuracy=accuracy_score(yy,pp),macro_f1=f1_score(yy,pp,average='macro'),recall=tp/(tp+fn),fpr=fp/(fp+tn)))
        family=raw.iloc[pred.source_row.to_numpy()].to_numpy()
        for name in np.unique(family[pred.truth==1]):
            mask=(family==name)&(pred.truth.to_numpy()==1)
            families.append(dict(dataset=ds,seed=seed,family=name,n=int(mask.sum()),recall=float(pred.prediction.to_numpy()[mask].mean())))
        print('Verified validation thresholds and families',ds,seed,flush=True)
pd.DataFrame(rows).to_csv(root/'same-position-validation-thresholds.csv',index=False)
pd.DataFrame(families).to_csv(root/'same-position-attack-families.csv',index=False)
