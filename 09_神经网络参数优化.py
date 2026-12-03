# 09_神经网络参数优化
# 四个网络各比较原结构与12个预定扩展配置，使用验证集早停。
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error

from itertools import product
from copy import deepcopy
import time
import torch
from torch import nn

torch.set_num_threads(2)
SEEDS=[11,29,47]
FOCUS=['MLP','MLP-window','CNN-1D','Transformer']

def load_and_preprocess(file_path):
    df = pd.read_excel(file_path, sheet_name='Sheet1')
    df['TradingDate'] = pd.to_datetime(df['TradingDate'])
    df = df.sort_values('TradingDate').reset_index(drop=True)
    assert df['TradingDate'].is_unique
    assert (df['RV_5min'] > 0).all()
    df['RV'] = np.sqrt(252 * df['RV_5min'])
    for k in [5, 22, 66]:
        df[f'RV{k}'] = df['RV'].rolling(k).mean()
    df = df.rename(columns={
        'Ezm0109': 'M2_YoY', 'Bcidm0302': 'macro_index',
        'Epim0101': 'CPI_Index'})
    feature_cols = ['RV', 'RV5', 'RV22', 'RV66', 'AvgPrice',
        'avg_implied_volatility', 'RN_Skew_mean', 'RN_Skew_std',
        'RN_Skew_max', 'RN_Skew_min', 'RN_Skew_median',
        'TurnoverRate', 'PutToCallVolRatio',
        'M2_YoY', 'macro_index', 'CPI_Index']
    # 在完整交易日历上生成标签，再筛选共同有效样本。
    df['目标日期'] = df['TradingDate'].shift(-1)
    df['实际波动率'] = df['RV'].shift(-1)
    windows, row_indices = [], []
    for i in range(19, len(df) - 1):
        a = df.loc[i-19:i, feature_cols].to_numpy(dtype=float)
        if np.isfinite(a).all():
            windows.append(a)
            row_indices.append(i)
    X = np.array(windows)
    data = df.loc[row_indices].copy().reset_index(drop=True)
    y = data['实际波动率'].to_numpy()
    train_mask = data['目标日期'].between('2015-01-01', '2021-12-31')
    val_mask = data['目标日期'].between('2022-01-01', '2023-12-31')
    test_mask = data['目标日期'].between('2024-01-01', '2025-12-31')
    train_mask, val_mask, test_mask = [v.to_numpy(copy=True) for v in [train_mask, val_mask, test_mask]]
    refit_mask = train_mask | val_mask
    assert X.shape == (2564, 20, 16)
    assert [train_mask.sum(), val_mask.sum(), test_mask.sum()] == [1595, 484, 485]
    return df, data, X, y, train_mask, val_mask, test_mask, feature_cols, np.array(row_indices)

class TunedMLP(nn.Module):
    def __init__(self, features, config, window):
        super().__init__()
        layers=[]
        width=features*(config['lookback'] if window else 1)
        for hidden in config['hidden']:
            layers.extend([nn.Linear(width,hidden), nn.LeakyReLU(.01)])
            if config['dropout']:
                layers.append(nn.Dropout(config['dropout']))
            width=hidden
        layers.append(nn.Linear(width,1))
        self.layers=nn.Sequential(*layers)

    def forward(self,x):
        return nn.functional.softplus(self.layers(x).squeeze(-1))+1e-8


class TunedCNN(nn.Module):
    def __init__(self, features, config):
        super().__init__()
        self.lookback=config['lookback']
        layers=[]
        width=features
        for hidden in config['channels']:
            layers.extend([nn.Conv1d(width,hidden,config['kernel'],padding=config['kernel']//2),nn.GELU()])
            width=hidden
        self.convolutions=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Dropout(config['dropout']),nn.Linear(2*width,1))

    def forward(self,x):
        z=self.convolutions(x[:,-self.lookback:,:].transpose(1,2))
        return self.head(torch.cat([z[:,:,-1],z.mean(-1)],dim=1))


class TunedTransformer(nn.Module):
    def __init__(self, features, config):
        super().__init__()
        self.lookback=config['lookback']
        width=config['width']
        self.project=nn.Linear(features,width)
        self.positions=nn.Parameter(torch.zeros(1,self.lookback,width))
        layer=nn.TransformerEncoderLayer(d_model=width,nhead=config['heads'],
            dim_feedforward=config['ff_multiplier']*width,dropout=config['dropout'],
            activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,num_layers=config['layers'],enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))

    def forward(self,x):
        z=self.encoder(self.project(x[:,-self.lookback:,:])+self.positions)
        return self.head(z[:,-1,:])


def build_network(name,features,config):
    if name in ['MLP','MLP-window']:
        return TunedMLP(features,config,name=='MLP-window')
    return {'CNN-1D':TunedCNN,'Transformer':TunedTransformer}[name](features,config)

def make_model(name,features,config):
    cfg=dict(lookback=1 if name=='MLP' else 20,
        dropout=0 if name.startswith('MLP') else .1,
        channels=[16,24],heads=2,layers=1,ff_multiplier=2)
    cfg.update(config)
    return build_network(name,features,cfg)

def tensor_input(name,x):
    t=torch.as_tensor(x,dtype=torch.float32)
    return t[:,-1,:] if name=='MLP' else t.flatten(1) if name=='MLP-window' else t

def forward(name,model,x):
    value=model(x)
    return value if name in ['MLP','MLP-window'] else nn.functional.softplus(value.squeeze(-1))+1e-8

def forecast_metrics(y,p):
    return {'volatility_r2':r2_score(y,p),
        'volatility_rmse':np.sqrt(np.mean((y-p)**2)),
        'volatility_mae':mean_absolute_error(y,p)}

def candidates(name):
    common=dict(implementation='tuned_v1',lookback=1 if name=='MLP' else 20,
        max_epochs=300,patience=25,min_delta=1e-6)
    pools=[]
    if name in ['MLP','MLP-window']:
        for hidden,dropout,lr,wd,batch in product([(16,8,4),(32,16,8),(64,32,16)],
                [0.,.1,.2],[.0003,.001,.003],[.0001,.001,.01],[64,128]):
            pools.append(dict(common,hidden=list(hidden),dropout=dropout,learning_rate=lr,weight_decay=wd,batch_size=batch))
    elif name=='CNN-1D':
        for channels,kernel,dropout,lr,wd,batch in product([(8,16),(16,24),(32,32)],
                [3,5],[.1,.2],[.0003,.001,.003],[.0001,.001,.01],[64,128]):
            pools.append(dict(common,channels=list(channels),kernel=kernel,dropout=dropout,
                learning_rate=lr,weight_decay=wd,batch_size=batch))
    else:
        for width,heads,layers,dropout,lr,wd,batch in product([16,32,64],[2,4],[1,2],
                [.1,.2],[.0003,.001],[.001,.01],[64,128]):
            pools.append(dict(common,width=width,heads=heads,layers=layers,ff_multiplier=2,
                dropout=dropout,learning_rate=lr,weight_decay=wd,batch_size=batch))
    rng=np.random.default_rng(20261202+FOCUS.index(name))
    return [pools[i] for i in rng.choice(len(pools),12,replace=False)]

def fit(name,cfg,tx,ty,vx=None,vy=None,epochs=None,trial=0):
    tx=tensor_input(name,tx)
    ty=torch.tensor(ty,dtype=torch.float32)
    if epochs is None:
        vx=tensor_input(name,vx);vy=torch.tensor(vy,dtype=torch.float32)
    models=[];fits=[];history=[]
    for i,seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        model=make_model(name,16,cfg)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        best=np.inf;best_epoch=0;state=None
        limit=cfg['max_epochs'] if epochs is None else epochs[i]
        start=time.monotonic()
        for epoch in range(1,limit+1):
            model.train()
            for batch in torch.randperm(len(tx)).split(cfg['batch_size']):
                opt.zero_grad()
                loss=torch.nn.functional.mse_loss(forward(name,model,tx[batch]),ty[batch])
                if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss: {name} {trial} {seed}')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            model.eval()
            if epochs is None:
                with torch.no_grad():
                    valid=float(torch.nn.functional.mse_loss(forward(name,model,vx),vy))
                    training=float(torch.nn.functional.mse_loss(forward(name,model,tx),ty))
                improved=valid<best-cfg['min_delta']
                if improved:best,best_epoch,state=valid,epoch,deepcopy(model.state_dict())
                history.append(dict(model=name,trial=trial,seed=seed,epoch=epoch,training_mse=training,validation_mse=valid,new_checkpoint=improved))
                if epoch-best_epoch>=cfg['patience']:break
        if epochs is None:
            if state is None:raise RuntimeError(f'No selected state: {name} {trial} {seed}')
            model.load_state_dict(state)
        else:best_epoch=limit
        fits.append(dict(seed=seed,best_epoch=best_epoch,epochs_run=epoch,
            stop_reason=('validation_early_stop' if epoch-best_epoch>=cfg['patience'] else 'epoch_cap') if epochs is None else 'fixed_pretest_refit',
            seconds=time.monotonic()-start))
        models.append(model.eval())
    return models,fits,history

def predict(name,models,x,scale):
    x=tensor_input(name,x)
    with torch.no_grad():return np.mean([forward(name,m,x).numpy().astype(float)*scale for m in models],axis=0)

if __name__=='__main__':
    file_path=Path(__file__).with_name('merged4.xlsx')
    output_dir=Path(__file__).parent/'运行结果'/'09_神经网络参数优化'
    output_dir.mkdir(parents=True,exist_ok=True)
    df,data,x,y,tr,va,te,features,rows=load_and_preprocess(file_path)
    scaler=StandardScaler().fit(x[tr,-1,:]);scale=float(y[tr].mean())
    z=(x-scaler.mean_)/scaler.scale_
    base={'MLP':dict(hidden=[16,8,4],learning_rate=.001,weight_decay=.001),
        'MLP-window':dict(hidden=[16,8,4],learning_rate=.001,weight_decay=.01),
        'CNN-1D':dict(kernel=3,learning_rate=.001),
        'Transformer':dict(width=16,learning_rate=.001)}
    records=[];histories=[];selected={}
    for name in FOCUS:
        initial=dict(lookback=1 if name=='MLP' else 20,
            max_epochs=500,patience=9,min_delta=1e-5,
            batch_size=64,weight_decay=.001)
        initial.update(base[name])
        best=np.inf
        for trial,cfg in enumerate([initial]+candidates(name)):
            models,fits,history=fit(name,cfg,z[tr],y[tr]/scale,
                                  z[va],y[va]/scale,trial=trial)
            p=predict(name,models,z[va],scale)
            mse=float(np.mean((p-y[va])**2))
            records.append({'模型':name,'候选序号':trial,
                '原结构':trial==0,'验证MSE':mse,
                **forecast_metrics(y[va],p),**cfg})
            for item in history:item['model']=name
            histories.extend(history)
            if mse<best:
                best=mse
                selected[name]=(cfg,fits,models,trial)
            pd.DataFrame(records).to_csv(output_dir/'全部验证候选.csv',index=False,encoding='utf-8-sig')
            pd.DataFrame(histories).to_csv(output_dir/'训练与验证损失.csv',index=False,encoding='utf-8-sig')
            print(name,'候选',trial+1,'/13 验证R2',r2_score(y[va],p),flush=True)
    # 四个网络全部选定后，再合并重训并计算测试指标。
    merged=tr|va
    final_scaler=StandardScaler().fit(x[merged,-1,:])
    final_scale=float(y[merged].mean())
    final_z=(x-final_scaler.mean_)/final_scaler.scale_
    parameters=[];summary=[]
    predictions=data[['TradingDate','目标日期','实际波动率']].copy()
    for name in FOCUS:
        cfg,fits,models,trial=selected[name]
        epochs=[v['best_epoch'] for v in fits]
        initial_prediction=predict(name,models,z,scale)
        final_models,_,_=fit(name,cfg,final_z[merged],y[merged]/final_scale,epochs=epochs)
        final_prediction=predict(name,final_models,final_z,final_scale)
        p=initial_prediction.copy();p[te]=final_prediction[te]
        predictions[name]=p
        parameters.append({'模型':name,'选定候选序号':trial,
            '种子11轮数':epochs[0],'种子29轮数':epochs[1],
            '种子47轮数':epochs[2],**cfg})
        for phase,mask in [('训练',tr),('验证',va),('测试',te)]:
            summary.append({'模型':name,'阶段':phase,'样本数':int(mask.sum()),**forecast_metrics(y[mask],p[mask])})
    pd.DataFrame(parameters).to_csv(output_dir/'验证选定参数与轮数.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(summary).to_csv(output_dir/'选参后阶段指标.csv',index=False,encoding='utf-8-sig')
    predictions.to_csv(output_dir/'选参后逐日预测.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(summary).to_string(index=False))
