# 06_信息增量检验
# 本文件可单独运行，输入为原始merged4.xlsx。

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor
from scipy.stats import norm, t as student_t

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
torch.set_num_threads(2)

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


# ========= 模型设置（当前论文验证选定参数） =========
# 参数来自验证选择，不在测试集上重新寻优。
def get_model(name, params=None):
    if params is not None:
        constructors = {"OLS": LinearRegression, "SVR": SVR,
            "随机森林": RandomForestRegressor, "XGBoost": XGBRegressor}
        return constructors[name](**params)
    if name == 'OLS':
        return LinearRegression(fit_intercept=True, n_jobs=1)
    if name == 'SVR':
        return SVR(C=0.1, epsilon=0.001, kernel='linear',
                   cache_size=128, max_iter=-1)
    if name == '随机森林':
        return RandomForestRegressor(n_estimators=500,
            max_depth=30, max_features='sqrt',
            min_samples_leaf=3, min_samples_split=2,
            bootstrap=True, random_state=42, n_jobs=1)
    return XGBRegressor(n_estimators=200, max_depth=6,
        learning_rate=0.05, subsample=0.6,
        colsample_bytree=1.0, reg_alpha=1, reg_lambda=1,
        objective='reg:squarederror', tree_method='hist',
        random_state=42, n_jobs=1)

class MLP(nn.Module):
    def __init__(self, window=False, n_features=16):
        super().__init__()
        hidden_sizes = [32, 16, 8] if window else [16, 8, 4]
        width = 20*n_features if window else n_features
        layers = []
        for h in hidden_sizes:
            layers += [nn.Linear(width, h), nn.LeakyReLU(0.01)]
            if window:
                layers += [nn.Dropout(0.2)]
            width = h
        self.layers = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x):
        return nn.functional.softplus(
            self.layers(x).squeeze(-1)) + 1e-8

class CNN(nn.Module):
    def __init__(self, n_features=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, 32, 3, padding=1), nn.GELU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(0.2),
                                  nn.Linear(64, 1))

    def forward(self, x):
        z = self.conv(x.transpose(1, 2))
        z = torch.cat([z[:, :, -1], z.mean(-1)], dim=1)
        return self.head(z).squeeze(-1)

class Transformer(nn.Module):
    def __init__(self, n_features=16):
        super().__init__()
        self.project = nn.Linear(n_features, 16)
        self.positions = nn.Parameter(torch.zeros(1, 20, 16))
        encoder_layer = nn.TransformerEncoderLayer(d_model=16,
            nhead=2, dim_feedforward=32, dropout=0.1,
            activation='gelu', batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer,
            num_layers=1, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(16),
                                  nn.Linear(16, 1))

    def forward(self, x):
        z = self.encoder(self.project(x) + self.positions)
        return self.head(z[:, -1]).squeeze(-1)

# 顺序均对应种子11、29、47；轮数已在验证阶段确定。
best_epochs = {'MLP': [118, 80, 87],
    'MLP-window': [29, 68, 22], 'CNN': [25, 21, 7],
    'Transformer': [3, 20, 6]}

def fit_neural(name, z, fit_mask, y, epochs_list=None):
    tx = torch.tensor(z, dtype=torch.float32)
    if name == 'MLP':
        tx = tx[:, -1]
    elif name == 'MLP-window':
        tx = tx.flatten(1)
    target_scale = y[fit_mask].mean()
    ty = torch.tensor(y[fit_mask] / target_scale,
                      dtype=torch.float32)
    train_x = tx[fit_mask]
    predictions = []
    fitted_models = []
    for seed, epochs in zip([11, 29, 47], best_epochs[name] if epochs_list is None else epochs_list):
        torch.manual_seed(seed)
        if name in ['MLP', 'MLP-window']:
            model = MLP(name == 'MLP-window', z.shape[-1])
        elif name == 'CNN':
            model = CNN(z.shape[-1])
        else:
            model = Transformer(z.shape[-1])
        lr = 0.003 if name == 'CNN' else 0.001
        wd = 0.01 if name == 'MLP' else 0.001
        batch = 128 if name in ['MLP', 'CNN'] else 64
        optimizer = torch.optim.AdamW(model.parameters(),
                                     lr=lr, weight_decay=wd)
        def forward(t):
            v = model(t)
            if name in ['CNN', 'Transformer']:
                v = nn.functional.softplus(v) + 1e-8
            return v
        for epoch in range(epochs):
            model.train()
            for b in torch.randperm(len(ty)).split(batch):
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(
                    forward(train_x[b]), ty[b])
                if not torch.isfinite(loss):
                    raise ValueError('训练损失出现非有限值')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            predictions.append(forward(tx).numpy().astype(float) * target_scale)
        fitted_models.append(model)
    return np.mean(predictions, axis=0), fitted_models, target_scale


# ========= 模型拟合与指标计算 =========
model_names = ['OLS', 'SVR', 'XGBoost', '随机森林',
               'MLP', 'MLP-window', 'CNN', 'Transformer']

def predict_neural(name, models, z, target_scale):
    tx = torch.tensor(z, dtype=torch.float32)
    if name == 'MLP':
        tx = tx[:, -1]
    elif name == 'MLP-window':
        tx = tx.flatten(1)
    with torch.no_grad():
        values = []
        for model in models:
            v = model.eval()(tx)
            if name in ['CNN', 'Transformer']:
                v = nn.functional.softplus(v) + 1e-8
            values.append(v.numpy().astype(float)*target_scale)
    return np.mean(values, axis=0)

def fit_model(name, X, y, fit_mask, fallback, params=None,
              epochs_list=None):
    scaler = StandardScaler().fit(X[fit_mask, -1])
    z = (X-scaler.mean_) / scaler.scale_
    if name in model_names[:4]:
        model = get_model(name, params)
        model.fit(z[fit_mask, -1], y[fit_mask])
        if name == 'SVR' and model.fit_status_ != 0:
            raise ValueError('SVR求解未收敛')
        p = model.predict(z[:, -1])
        target_scale = None
    else:
        p, model, target_scale = fit_neural(
            name, z, fit_mask, y, epochs_list)
    p = np.where(p > 0, p, fallback)
    return p, model, scaler, target_scale

def evaluate(y, p):
    return {'R2': r2_score(y, p),
            'RMSE': np.sqrt(np.mean((y-p)**2)),
            'MAE': mean_absolute_error(y, p)}

def save_table(table, filename):
    table.to_csv(output_dir / filename, index=False,
                 encoding='utf-8-sig')

def save_figure(fig, filename):
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(output_dir / (filename+'.'+ext),
                    dpi=300, bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    # 直接读取原始数据；也可把这里改为merged4.xlsx的绝对路径。
    file_path = Path(__file__).with_name('merged4.xlsx')
    output_dir = Path(__file__).parent / '运行结果' / '06_信息增量检验'
    output_dir.mkdir(parents=True, exist_ok=True)
    df, data, X, y, train_mask, val_mask, test_mask, feature_cols, row_indices = load_and_preprocess(file_path)
    refit_mask = train_mask | val_mask
    fallback = data['RV22'].to_numpy()
    print('训练集1595期，验证集484期，测试集485期')
    # 每组参数及各种子轮数已按对应信息集的验证结果选定。
    group_params = {'4项波动': {'OLS': {'fit_intercept': True, 'n_jobs': 1},
              'SVR': {'C': 100,
                      'cache_size': 128,
                      'epsilon': 0.01,
                      'gamma': 0.01,
                      'kernel': 'rbf',
                      'max_iter': -1},
              'XGBoost': {'colsample_bytree': 0.6,
                          'learning_rate': 0.05,
                          'max_depth': 10,
                          'n_estimators': 200,
                          'n_jobs': 1,
                          'objective': 'reg:squarederror',
                          'random_state': 42,
                          'reg_alpha': 1,
                          'reg_lambda': 1,
                          'subsample': 0.6,
                          'tree_method': 'hist'},
              '随机森林': {'bootstrap': True,
                       'max_depth': 10,
                       'max_features': 'sqrt',
                       'min_samples_leaf': 5,
                       'min_samples_split': 2,
                       'n_estimators': 200,
                       'n_jobs': 1,
                       'random_state': 42}},
     '10项含期权': {'OLS': {'fit_intercept': True, 'n_jobs': 1},
                'SVR': {'C': 100,
                        'cache_size': 128,
                        'epsilon': 0.01,
                        'kernel': 'linear',
                        'max_iter': -1},
                'XGBoost': {'colsample_bytree': 0.6,
                            'learning_rate': 0.1,
                            'max_depth': 3,
                            'n_estimators': 200,
                            'n_jobs': 1,
                            'objective': 'reg:squarederror',
                            'random_state': 42,
                            'reg_alpha': 1,
                            'reg_lambda': 1.5,
                            'subsample': 1.0,
                            'tree_method': 'hist'},
                '随机森林': {'bootstrap': True,
                         'max_depth': 10,
                         'max_features': 'sqrt',
                         'min_samples_leaf': 5,
                         'min_samples_split': 2,
                         'n_estimators': 1000,
                         'n_jobs': 1,
                         'random_state': 42}},
     '13项日频': {'OLS': {'fit_intercept': True, 'n_jobs': 1},
               'SVR': {'C': 100,
                       'cache_size': 128,
                       'epsilon': 0.01,
                       'gamma': 0.001,
                       'kernel': 'rbf',
                       'max_iter': -1},
               'XGBoost': {'colsample_bytree': 0.6,
                           'learning_rate': 0.1,
                           'max_depth': 3,
                           'n_estimators': 200,
                           'n_jobs': 1,
                           'objective': 'reg:squarederror',
                           'random_state': 42,
                           'reg_alpha': 1,
                           'reg_lambda': 1,
                           'subsample': 1.0,
                           'tree_method': 'hist'},
               '随机森林': {'bootstrap': True,
                        'max_depth': 30,
                        'max_features': 'sqrt',
                        'min_samples_leaf': 3,
                        'min_samples_split': 10,
                        'n_estimators': 200,
                        'n_jobs': 1,
                        'random_state': 42}},
     '16项完整': {'OLS': {'fit_intercept': True, 'n_jobs': 1},
               'SVR': {'C': 0.1,
                       'cache_size': 128,
                       'epsilon': 0.001,
                       'kernel': 'linear',
                       'max_iter': -1},
               'XGBoost': {'colsample_bytree': 1.0,
                           'learning_rate': 0.05,
                           'max_depth': 6,
                           'n_estimators': 200,
                           'n_jobs': 1,
                           'objective': 'reg:squarederror',
                           'random_state': 42,
                           'reg_alpha': 1,
                           'reg_lambda': 1,
                           'subsample': 0.6,
                           'tree_method': 'hist'},
               '随机森林': {'bootstrap': True,
                        'max_depth': 30,
                        'max_features': 'sqrt',
                        'min_samples_leaf': 3,
                        'min_samples_split': 2,
                        'n_estimators': 500,
                        'n_jobs': 1,
                        'random_state': 42}}}
    group_epochs = {'4项波动': {'MLP': [71, 79, 99],
              'MLP-window': [24, 52, 41],
              'CNN': [31, 21, 27],
              'Transformer': [36, 7, 6]},
     '10项含期权': {'MLP': [31, 96, 93],
                'MLP-window': [61, 113, 24],
                'CNN': [16, 12, 7],
                'Transformer': [11, 14, 30]},
     '13项日频': {'MLP': [91, 44, 146],
               'MLP-window': [59, 46, 30],
               'CNN': [9, 9, 11],
               'Transformer': [18, 7, 39]},
     '16项完整': {'MLP': [118, 80, 87],
               'MLP-window': [29, 68, 22],
               'CNN': [25, 21, 7],
               'Transformer': [3, 20, 6]}}
    groups = {'4项波动':[0,1,2,3], '10项含期权':[0,1,2,3,5,6,7,8,9,10],
              '13项日频':list(range(13)), '16项完整':list(range(16))}
    rows, predictions = [], {}
    for group, indices in groups.items():
        xx = X[:,:,indices]
        for name in model_names:
            params = group_params[group].get(name)
            epochs = group_epochs[group].get(name)
            initial, _, _, _ = fit_model(name,xx,y,train_mask,fallback,params,epochs)
            final, _, _, _ = fit_model(name,xx,y,refit_mask,fallback,params,epochs)
            predictions[(name,group)] = final[test_mask]
            for phase,mask,p in [('验证',val_mask,initial),('测试',test_mask,final)]:
                rows.append({'模型':name,'信息集':group,'变量数':len(indices),'阶段':phase,**evaluate(y[mask],p[mask])})
            print(group,name,'完成')
    save_table(pd.DataFrame(rows),'递进信息集指标.csv')
    changes, cw = [], []
    for first,second in zip(list(groups)[:-1],list(groups)[1:]):
        for name in model_names:
            a,b=predictions[(name,first)],predictions[(name,second)]
            changes.append({'模型':name,'起始信息集':first,'新增后信息集':second,
                'MSE改善率':1-np.mean((y[test_mask]-b)**2)/np.mean((y[test_mask]-a)**2),
                'MAE改善率':1-np.mean(abs(y[test_mask]-b))/np.mean(abs(y[test_mask]-a))})
        a,b=predictions[('OLS',first)],predictions[('OLS',second)]
        adjusted=(y[test_mask]-a)**2-(y[test_mask]-b)**2+(a-b)**2
        n=len(adjusted);L=int(np.floor(4*(n/100)**(2/9)));z=adjusted-adjusted.mean()
        var=z@z/n
        for j in range(1,L+1):var+=2*(1-j/(L+1))*(z[j:]@z[:-j]/n)
        stat=adjusted.mean()/np.sqrt(var/n)
        cw.append({'起始信息集':first,'新增后信息集':second,'CW':stat,'单侧P':norm.sf(stat)})
    order=np.argsort([r['单侧P'] for r in cw]);raw=np.array([r['单侧P'] for r in cw]);adj=np.empty(3)
    adj[order]=np.minimum(1,np.maximum.accumulate((3-np.arange(3))*raw[order]))
    for r,p in zip(cw,adj):r['Holm校正P']=p
    save_table(pd.DataFrame(changes),'信息增量改善.csv')
    save_table(pd.DataFrame(cw),'OLS信息增量CW检验.csv')
