"""Reproducible weak-signal injection-recovery on public LIGO H1 strain.
Synthetic chirp-like morphologies are NOT general relativity waveform templates. This is
an illustrative method benchmark, not a validated gravitational wave search.
"""
from pathlib import Path
import json,os,time
import numpy as np
import pandas as pd
import h5py
from scipy import signal, ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'data';FIG=ROOT/'figures';OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
SRC=Path(os.environ.get('LIGO_H1',str(ROOT/'data'/'raw'/'H-H1_LOSC_4_V2-1126257414-4096.hdf5')))
SEED=20261122
FS=1024; SEG=2; N=FS*SEG
RNG=np.random.default_rng(SEED)


def synth_chirp(rng,ood=False):
    # Dimensionless, phenomenological chirps; frequency increases over time.
    dur=rng.uniform(.5,.95) if not ood else rng.uniform(.95,1.30)
    f0=rng.uniform(45,80) if not ood else rng.uniform(45,75)
    f1=rng.uniform(210,315) if not ood else rng.uniform(190,295)
    p=rng.uniform(1.1,2.0) if not ood else rng.uniform(3.3,5.0)
    start=rng.uniform(.17,2-dur-.17)
    phase=rng.uniform(0,2*np.pi)
    u=np.arange(int(dur*FS))/FS/dur
    # Analytical integral of f(t) = f0 + (f1-f0) * (t/T)^p
    phi=2*np.pi*dur*(f0*u+(f1-f0)*u**(p+1)/(p+1))+phase
    # Amplitude grows towards merger; smooth taper on both edges.
    env=(.1+.9*u**1.5)*signal.windows.tukey(len(u),alpha=.26)
    s=np.zeros(N,dtype=np.float32)
    start_idx=int(start*FS)
    s[start_idx:start_idx+len(u)]=(env*np.sin(phi)).astype(np.float32)
    return s,{'duration':float(dur),'f0':float(f0),'f1':float(f1),'power':float(p),'onset':float(start)}

def spec_images(x, batch=128):
    # Fixed representation. 32x32 log-power spectrogram; frequencies 32-352 Hz.
    imgs=[]
    for j in range(0,len(x),batch):
        sub=x[j:j+batch].astype(np.float32)
        freqs,tt,z=signal.stft(sub,fs=FS,nperseg=128,noverlap=64,axis=-1,boundary=None,padded=False)
        mask=(freqs>=32)&(freqs<=352)
        power=np.abs(z[:,mask,:])**2
        power=np.log1p(12*power)
        # 41 rows x 31 columns -> 32x32
        ys=np.linspace(0,power.shape[1]-1,32).astype(int)
        xs=np.linspace(0,power.shape[2]-1,32).astype(int)
        imgs.append(power[:,ys,:][:,:,xs].astype(np.float32))
    return np.concatenate(imgs,axis=0)

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                                   nn.Conv2d(12,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                                   nn.Flatten(),nn.Linear(24*8*8,48),nn.ReLU(),nn.Linear(48,1))
    def forward(self,x):return self.network(x)

def matched_bank(weight, global_sd):
    # Fixed bank of phase-quadrature time-domain templates, scanned across each entire window.
    bank=[];descs=[]
    for dur in (.55,.80,1.05):
        for f1 in (225.,300.):
            u=np.arange(int(dur*FS))/FS/dur
            p=1.55;f0=58.
            phase=2*np.pi*dur*(f0*u+(f1-f0)*u**(p+1)/(p+1))
            env=(.1+.9*u**1.5)*signal.windows.tukey(len(u),alpha=.26)
            pair=[]
            for ph in [0,np.pi/2]:
                z=np.zeros(N);z[:len(u)]=env*np.sin(phase+ph)
                w=np.fft.irfft(np.fft.rfft(z)*weight,n=N)/global_sd
                pair.append(np.fft.rfft(w/np.linalg.norm(w)))
            bank.append(pair);descs.append((dur,f1))
    return np.array(bank),descs

def mf_scores(x,bank,batch=48):
    # Full-window phase-maximized circular correlations; same searched range for positives / negatives.
    out=[]
    for j in range(0,len(x),batch):
        f=np.fft.rfft(x[j:j+batch],axis=-1)
        bf=bank.reshape(-1,bank.shape[-1])
        corr=np.fft.irfft(f[:,None,:]*np.conj(bf[None,:,:]),n=N,axis=-1)
        corr=corr.reshape(len(f),len(bank),2,N)
        mag=np.sqrt(np.sum(corr**2,axis=2))
        out.extend(np.max(mag,axis=(1,2)))
    return np.array(out)

def main():
    t0=time.time();torch.manual_seed(SEED);torch.set_num_threads(2)
    with h5py.File(SRC,'r') as f:
        raw=f['strain/Strain'][()].astype('float64')
        gps=int(f['meta/GPSstart'][()]);actual_fs=int(round(1/f['strain/Strain'].attrs['Xspacing']))
        dq=f['quality/simple/DQmask'][:]
    print('Loaded H1:',len(raw),'samples',actual_fs,'Hz',flush=True)
    # Scale strain to order-unity before filtering; this is an arbitrary unit change only.
    raw*=1e21
    x=signal.resample_poly(raw,1,4)
    del raw
    # Fixed 35-350 Hz bandpass; excludes low-frequency seismic contamination.
    sos=signal.butter(5,[35,350],btype='bandpass',fs=FS,output='sos')
    x=signal.sosfiltfilt(sos,x).astype(np.float32)
    windows=x[:len(x)//N*N].reshape(-1,N)
    idx=np.arange(len(windows));secs=idx*SEG
    # GW150914 is within this file near GPS 1126259462.4; exclude +/-45s to avoid known astrophysical signal.
    event_offset=1126259462.4-gps
    good=(np.abs(secs+SEG/2-event_offset)>45) & np.isfinite(windows).all(axis=1)
    good &= np.array([np.all(dq[s:s+SEG]&7==7) for s in secs])
    pool=idx[good]
    # Non-overlapping 8s blocks are kept in one partition; no shared noise snippets across splits.
    group=pool//4; unique_groups=np.unique(group);rng=np.random.default_rng(SEED)
    unique_groups=rng.permutation(unique_groups)
    ngrp=len(unique_groups);a=int(.54*ngrp);b=int(.72*ngrp)
    tr_groups=set(unique_groups[:a]);cal_groups=set(unique_groups[a:b]);te_groups=set(unique_groups[b:])
    trainidx=np.array([j for j in pool if j//4 in tr_groups]);calidx=np.array([j for j in pool if j//4 in cal_groups]);testidx=np.array([j for j in pool if j//4 in te_groups])
    # cap for compute; stable random permutation
    trainidx=np.sort(rng.choice(trainidx,min(900,len(trainidx)),replace=False))
    calidx=np.sort(rng.choice(calidx,min(320,len(calidx)),replace=False))
    testidx=np.sort(rng.choice(testidx,min(460,len(testidx)),replace=False))
    print('Accepted windows:',len(pool),'partition size:',len(trainidx),len(calidx),len(testidx),flush=True)
    # Noise PSD based on training split only. Use median of Welch spectra to limit glitch influence.
    psd_all=[]
    for batch in np.array_split(trainidx,10):
        if len(batch):
            f,pp=signal.welch(windows[batch],fs=FS,window='hann',nperseg=N,axis=-1)
            psd_all.append(pp)
    psd=np.median(np.concatenate(psd_all,axis=0),axis=0)
    # Taper against division by numerical zero and keep a smooth whitening response.
    psd=np.maximum(psd,np.quantile(psd[psd>0],.05)*.1)
    weight=1/np.sqrt(psd)
    freqs=np.fft.rfftfreq(N,1/FS)
    ramp=np.clip((freqs-30)/10,0,1)*np.clip((365-freqs)/15,0,1)
    weight*=ramp
    def whiten(q):return np.fft.irfft(np.fft.rfft(q,axis=-1)*weight,n=N,axis=-1)
    sd=float(np.median(np.std(whiten(windows[trainidx[:220]]),axis=1)))
    def whiten_scaled(q):return (whiten(q)/sd).astype(np.float32)
    bank,bankdesc=matched_bank(weight,sd)
    print('Whitening reference SD',round(sd,4),'templates',len(bank),flush=True)
    def inject_many(ids,rhos,ood=False,seed=0):
        rr=np.random.default_rng(seed)
        noise=windows[ids].copy()
        out=[];rows=[]
        for i in range(len(noise)):
            s,pars=synth_chirp(rr,ood=ood)
            ws=whiten_scaled(s)
            sz=float(np.linalg.norm(ws))
            # SNR target is the L2 norm of injected, whitened waveform with 1-sigma noise scaling.
            z=noise[i]+(rhos[i]/sz)*s
            out.append(z)
            rows.append(pars)
        return whiten_scaled(np.array(out)),rows
    # Train both positive and negative examples on same independent noise windows; no test windows are reused.
    train_noise=whiten_scaled(windows[trainidx]);rho_train=rng.uniform(4,16,size=len(trainidx))
    train_pos,trainpars=inject_many(trainidx,rho_train,seed=SEED+1)
    train_x=np.concatenate([train_noise,train_pos]);train_y=np.r_[np.zeros(len(trainidx)),np.ones(len(trainidx))].astype('int64')
    perm=rng.permutation(len(train_x));train_x=train_x[perm];train_y=train_y[perm]
    print('Building spectrogram features...',flush=True)
    trimg=spec_images(train_x)
    X_flat=trimg.reshape(len(trimg),-1)
    logit=make_pipeline(StandardScaler(),LogisticRegression(max_iter=280,C=.5,random_state=SEED))
    logit.fit(X_flat,train_y)
    print('Logistic trained',round(time.time()-t0,1),flush=True)
    forest=RandomForestClassifier(n_estimators=140,max_features='sqrt',min_samples_leaf=2,n_jobs=-1,random_state=SEED)
    forest.fit(X_flat,train_y)
    print('Random forest trained',round(time.time()-t0,1),flush=True)
    # CNN fixed normalization based only on training data.
    mean=float(trimg.mean());std=float(trimg.std());images=(trimg-mean)/(std+1e-6)
    net=TinyCNN();opt=torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.002)
    crit=nn.BCEWithLogitsLoss()
    ds=TensorDataset(torch.from_numpy(images[:,None]),torch.from_numpy(train_y.astype(np.float32)))
    loader=DataLoader(ds,batch_size=96,shuffle=True,num_workers=0)
    net.train()
    for epoch in range(6):
        losses=[]
        for bx,by in loader:
            opt.zero_grad();out=net(bx).squeeze(-1);loss=crit(out,by);loss.backward();opt.step();losses.append(float(loss.item()))
        print('CNN epoch',epoch+1,'loss',round(np.mean(losses),4),'elapsed',round(time.time()-t0,1),flush=True)
    net.eval()
    def model_scores(q):
        im=spec_images(q);flat=im.reshape(len(q),-1)
        with torch.no_grad():
            inpt=torch.from_numpy(((im-mean)/(std+1e-6))[:,None]);cnn=np.concatenate([torch.sigmoid(net(v)).squeeze().numpy().reshape(-1) for v in inpt.split(128)])
        return {'matched_filter':mf_scores(q,bank),'logistic_regression':logit.predict_proba(flat)[:,1],
                'random_forest':forest.predict_proba(flat)[:,1],'cnn':cnn}
    cal_noise=whiten_scaled(windows[calidx]);test_noise=whiten_scaled(windows[testidx]);
    print('Scoring calibration background...',flush=True)
    calibration=model_scores(cal_noise)
    # Set each model's threshold at nominal 5% calibration false alarm fraction.
    thresholds={name:float(np.quantile(scores,.95)) for name,scores in calibration.items()}
    background=model_scores(test_noise)
    signal_by_snr={}
    score_records=[]
    for name,scores in background.items():
        for score in scores:
            score_records.append({'model':name,'morphology':'noise_only','snr':0.0,'injection':0,'score':float(score)})
    result_rows=[]
    for name,th in thresholds.items():
        result_rows.append({'model':name,'morphology':'noise_only','snr':0.,'n':len(testidx),'recall':np.nan,'false_alarm_fraction':float(np.mean(background[name]>=th)),'threshold':th})
    print('Testing nominal SNR sweeps...',flush=True)
    test_rhos=[4.,6.,8.,10.,12.,16.]
    testpars=[]
    for rho in test_rhos:
        q,params=inject_many(testidx,np.full(len(testidx),rho),seed=SEED+101) # same morphologies across SNR
        scores=model_scores(q)
        signal_by_snr[rho]=scores
        for name,values in scores.items():
            for score in values:
                score_records.append({'model':name,'morphology':'in_distribution','snr':rho,'injection':1,'score':float(score)})
        for name,th in thresholds.items():
            result_rows.append({'model':name,'morphology':'in_distribution','snr':rho,'n':len(testidx),
                                'recall':float(np.mean(scores[name]>=th)),'false_alarm_fraction':np.nan,'threshold':th})
        print('SNR=',rho,'recall=',{name:round(np.mean(sc>=thresholds[name]),3) for name,sc in scores.items()},'elapsed',round(time.time()-t0,1),flush=True)
    for rho in [8.,12.]:
        q,params=inject_many(testidx,np.full(len(testidx),rho),ood=True,seed=SEED+202)
        scores=model_scores(q)
        for name,values in scores.items():
            for score in values:
                score_records.append({'model':name,'morphology':'held_out_steep_long_chirps','snr':rho,'injection':1,'score':float(score)})
        for name,th in thresholds.items():
            result_rows.append({'model':name,'morphology':'held_out_steep_long_chirps','snr':rho,'n':len(testidx),
                                'recall':float(np.mean(scores[name]>=th)),'false_alarm_fraction':np.nan,'threshold':th})
    r=pd.DataFrame(result_rows);r.to_csv(OUT/'ligo_injection_recovery_results.csv',index=False)
    pd.DataFrame(score_records).to_csv(OUT/'ligo_detector_scores.csv.gz',index=False,compression='gzip')
    names=list(thresholds)
    palette={'matched_filter':'#235F91','logistic_regression':'#BA6E2A','random_forest':'#2B7A78','cnn':'#7854B5'}
    plt.rcParams.update({'figure.dpi':140,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(8.5,5.4))
    for name in names:
        z=r[(r.model==name)&(r.morphology=='in_distribution')]
        p=z.recall.to_numpy();n=z.n.to_numpy()
        se=np.sqrt(p*(1-p)/n)
        ax.plot(z.snr,p,lw=2,marker='o',label=name.replace('_',' ').title(),color=palette[name]);ax.fill_between(z.snr,np.maximum(0,p-1.96*se),np.minimum(1,p+1.96*se),color=palette[name],alpha=.11)
    ax.set(xlabel='Nominal injected whitened SNR',ylabel='Recovery fraction',ylim=(0,1.03),title='Real LIGO H1 noise + injected synthetic chirps')
    ax.grid(alpha=.17);ax.legend(frameon=False,fontsize=9);ax.text(.03,.06,'Detection thresholds fixed at 5% calibration-background exceedance',transform=ax.transAxes,fontsize=8,color='#444')
    fig.tight_layout();fig.savefig(FIG/'quiet_detection_efficiency_real_noise.png',dpi=185);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,5))
    xs=np.arange(4);bar_w=.35
    for kk,rho in enumerate([8.,12.]):
        vals=[];ood=[]
        for name in names:
            vals.append(float(r[(r.model==name)&(r.snr==rho)&(r.morphology=='in_distribution')].recall.iloc[0]))
            ood.append(float(r[(r.model==name)&(r.snr==rho)&(r.morphology=='held_out_steep_long_chirps')].recall.iloc[0]))
        # separate panels via index offset
        offs=xs+(kk-0.5)*.44
        ax.bar(offs-.18,vals,.18,alpha=.85,color=['#235F91','#BA6E2A','#2B7A78','#7854B5'],hatch=None,label=f'in distribution SNR {rho}' if kk==0 else None)
        ax.bar(offs,ood,.18,alpha=.45,color=['#235F91','#BA6E2A','#2B7A78','#7854B5'],hatch='//',label=f'held out SNR {rho}' if kk==0 else None)
    ax.set_xticks(xs);ax.set_xticklabels([i.replace('_','\n') for i in names],fontsize=8)
    ax.set(ylabel='Recovery fraction',ylim=(0,1),title='Held-out morphology stress test | solid=standard, hatched=unfamiliar')
    ax.grid(axis='y',alpha=.15);fig.tight_layout();fig.savefig(FIG/'quiet_unfamiliar_waveforms.png',dpi=185);plt.close(fig)
    # Holdout ROC-style threshold tradeoff on nominal SNR=8. Thresholds are swept for visualization only.
    fig,ax=plt.subplots(figsize=(8.5,5.3))
    auc_at8={}
    for name in names:
        labels=np.r_[np.zeros(len(testidx)),np.ones(len(testidx))]
        scores=np.r_[background[name],signal_by_snr[8.][name]]
        fpr,tpr,th=roc_curve(labels,scores)
        auc_at8[name]=float(roc_auc_score(labels,scores))
        ax.plot(fpr,tpr,lw=2,color=palette[name],label=f'{name.replace("_"," ").title()} · AUC {auc_at8[name]:.3f}')
        ax.scatter([np.mean(background[name]>=thresholds[name])],
                   [np.mean(signal_by_snr[8.][name]>=thresholds[name])],
                   s=46,color=palette[name],edgecolor='white',linewidth=1.1,zorder=3)
    ax.plot([0,1],[0,1],ls='--',color='#777',lw=.8)
    ax.set(xlim=(0,.3),ylim=(0,1.02),xlabel='Held-out noise false-alarm fraction per 2-s window',
           ylabel='Injected chirp recovery fraction (nominal SNR 8)',title='Detection tradeoff as decision thresholds vary')
    ax.legend(loc='lower right',frameon=False,fontsize=8);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(FIG/'quiet_threshold_tradeoffs.png',dpi=185);plt.close(fig)
    # Sample strain and waveform: show bandpassed/whitened relative units, not calibrated strain.
    fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True)
    t=np.arange(N)/FS; exampleid=testidx[len(testidx)//2]
    ref=whiten_scaled(windows[[exampleid]])[0]
    inj,_=inject_many([exampleid],np.array([10.]),seed=SEED+101)
    axes[0].plot(t,ref,lw=.65,color='#5B6E87');axes[0].set(ylabel='Whitened amplitude',title='Example real H1 noise window (outside GW150914 event interval)')
    axes[1].plot(t,inj[0],lw=.65,color='#235F91');axes[1].set(xlabel='Time (seconds)',ylabel='Whitened amplitude',title='Same noise + synthetic chirp injection (nominal SNR 10)')
    fig.tight_layout();fig.savefig(FIG/'quiet_real_noise_injection_example.png',dpi=185);plt.close(fig)
    metrics={
      'data':'LIGO H1 strain from GW150914 4096-sec archive; known event +/-45 s excluded',
      'file':str(SRC.name),'GPS_start':gps,'sample_rate_raw':actual_fs,'sample_rate_analysis':FS,'duration_s':4096,
      'valid_2s_windows':int(len(pool)),'training_noise_windows':int(len(trainidx)),
      'calibration_noise_windows':int(len(calidx)),'test_noise_windows':int(len(testidx)),
      'synthetic_waveforms':'Rising-frequency tapered chirp-like sinusoids, not CBC physical waveform templates',
      'nominal_snr_values':test_rhos,'threshold_calibration_false_alarm_target':0.05,
      'observed_heldout_false_alarm_fraction':{n:float(np.mean(background[n]>=thresholds[n])) for n in names},
      'roc_auc_at_nominal_snr8':auc_at8,
      'thresholds':thresholds,'matched_filter_template_bank':bankdesc,
      'stressor':'Longer chirps with stronger frequency curvature (never seen during training)',
      'run_seconds':round(time.time()-t0,1),
      'caveats':['Single-detector real noise, not a coherent H1/L1 search','Synthetic waveforms not validated compact-binary-coalescence waveform models','SNR is defined by whitened synthetic injection norm under fixed training-derived PSD','Calibration false alarm fraction is per 2-second window; not an astrophysical FAR in Hz/yr','CNN/logistic/forest training and thresholds are limited by sample sizes','Noise PSD estimated on training split only; nearby windows assigned in 8s blocks','Event-centered data excluded to avoid classifying GW150914 as noise']}
    (OUT/'quiet_results.json').write_text(json.dumps(metrics,indent=2))
    print('RESULTS',json.dumps(metrics,indent=2),flush=True)
    print('TABLE',r.to_string(index=False),flush=True)

if __name__=='__main__':main()