# 03_稳健性分析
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
    output_dir = Path(__file__).parent / '运行结果' / '03_稳健性分析'
    output_dir.mkdir(parents=True, exist_ok=True)
    df, data, X, y, train_mask, val_mask, test_mask, feature_cols, row_indices = load_and_preprocess(file_path)
    refit_mask = train_mask | val_mask
    fallback = data['RV22'].to_numpy()
    print('训练集1595期，验证集484期，测试集485期')
    # ========= 不同估计窗口：仅使用测试前样本拟合 =========
    metrics, annual, noise_rows = [], [], []
    noise = [np.random.default_rng(20261202+i).normal(0,.05,X[test_mask].shape) for i in range(10)]
    for name in model_names:
        for setting, start in [('2015—2023','2015-01-01'), ('2017—2023','2017-01-01'), ('2019—2023','2019-01-01')]:
            fit_mask = refit_mask & data['目标日期'].ge(start).to_numpy()
            p, model, scaler, scale = fit_model(name,X,y,fit_mask,fallback)
            metrics.append({'模型':name,'估计窗口':setting,'拟合样本数':int(fit_mask.sum()),**evaluate(y[test_mask],p[test_mask])})
            if start=='2015-01-01':
                clean_r2 = r2_score(y[test_mask],p[test_mask])
                for year in [2024,2025]:
                    mask = test_mask & data['目标日期'].dt.year.eq(year).to_numpy()
                    annual.append({'模型':name,'年份':year,**evaluate(y[mask],p[mask])})
                # 固定最终模型，对标准化测试输入扰动，不进行带噪训练。
                z = ((X-scaler.mean_)/scaler.scale_)[test_mask]
                for draw, epsilon in enumerate(noise,1):
                    if name in model_names[:4]:
                        q = model.predict((z+epsilon)[:,-1])
                    else:
                        q = predict_neural(name,model,z+epsilon,scale)
                    q = np.where(q>0,q,fallback[test_mask])
                    noise_rows.append({'模型':name,'抽样':draw,**evaluate(y[test_mask],q)})
        print(name,'估计窗口及输入扰动检验完成')
    save_table(pd.DataFrame(metrics),'估计窗口检验.csv')
    save_table(pd.DataFrame(annual),'测试期年度指标.csv')
    noise_table = pd.DataFrame(noise_rows)
    save_table(noise_table,'测试输入扰动.csv')
    clean = pd.DataFrame(metrics).query('估计窗口 == "2015—2023"').set_index('模型')['R2']
    mean_r2 = noise_table.groupby('模型')['R2'].mean()
    summary = pd.DataFrame({'原始R2':clean,'扰动R2':mean_r2})
    summary['R2下降率%'] = (summary['原始R2']-summary['扰动R2'])/summary['原始R2']*100
    save_table(summary.rename_axis('模型').reset_index(),'抗噪检验汇总.csv')
    print(pd.DataFrame(metrics).to_string(index=False))
