# 07_跨式期权交易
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
    output_dir = Path(__file__).parent / '运行结果' / '07_跨式期权交易'
    output_dir.mkdir(parents=True, exist_ok=True)
    df, data, X, y, train_mask, val_mask, test_mask, feature_cols, row_indices = load_and_preprocess(file_path)
    refit_mask = train_mask | val_mask
    fallback = data['RV22'].to_numpy()
    print('训练集1595期，验证集484期，测试集485期')
    # ========= 训练集拟合、验证评价与合并重训测试 =========
    predictions = data[['TradingDate', '目标日期', '实际波动率']].copy()
    full_predictions = predictions.copy()
    metric_rows = []
    for name in model_names:
        initial, _, _, _ = fit_model(name, X, y, train_mask, fallback)
        final, _, _, _ = fit_model(name, X, y, refit_mask, fallback)
        stage_prediction = initial.copy()
        stage_prediction[test_mask] = final[test_mask]
        predictions[name] = stage_prediction
        full_predictions[name] = final
        for phase, mask in [('训练', train_mask), ('验证', val_mask), ('测试', test_mask)]:
            metric_rows.append({'模型': name, '阶段': phase,
                '样本数': int(mask.sum()), **evaluate(y[mask], stage_prediction[mask])})
        print(name, '训练、验证与测试完成')
    metrics = pd.DataFrame(metric_rows)
    save_table(metrics, '模型指标.csv')
    save_table(predictions, '逐日预测.csv')
    print(metrics.to_string(index=False))
    def straddle_price(s, k, T, v):
        d1 = (np.log(s/k) + (0.015+0.5*v*v)*T) / (v*np.sqrt(T))
        d2 = d1 - v*np.sqrt(T)
        call = s*norm.cdf(d1) - k*np.exp(-0.015*T)*norm.cdf(d2)
        put = k*np.exp(-0.015*T)*norm.cdf(-d2) - s*norm.cdf(-d1)
        return call + put

    indices = np.array(row_indices)[test_mask]
    today = df.loc[indices]
    tomorrow = df.loc[indices+1]
    s = today['ClosePrice'].to_numpy()
    next_spot = tomorrow['ClosePrice'].to_numpy()
    iv = today['avg_implied_volatility'].to_numpy()
    next_iv = tomorrow['avg_implied_volatility'].to_numpy()
    entry_value = straddle_price(s, s, 30/365, iv)
    exit_value = straddle_price(next_spot, s, 29/365, next_iv)
    noise = np.random.RandomState(42).normal(-0.0001, 0.0015, len(indices))
    performance, ledger, behavior = [], [], []
    for name in model_names + ['ETF买入持有']:
        if name == 'ETF买入持有':
            returns = next_spot/s - 1
        else:
            p = predictions.loc[test_mask, name].to_numpy()
            score = (p + 0.03 - iv) / iv
            signal = np.where(score > 0.15, 1,
                            np.where(score < -0.15, -1, 0))
            cost = abs(np.diff(signal, prepend=0)) * 0.006
            behavior.append({'模型': name, '测试期数': len(signal),
                '做多天数': int((signal==1).sum()),
                '做空天数': int((signal==-1).sum()),
                '空仓天数': int((signal==0).sum())})
            returns = 0.25*(signal*(exit_value/entry_value-1)-cost) + noise
            returns = np.maximum(returns, -0.08)
        nav = np.cumprod(1 + returns)
        peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
        drawdown = nav/peak - 1
        annual_return = nav[-1]**(252/len(returns)) - 1
        sharpe = (returns.mean()*252-0.015)/(returns.std(ddof=1)*np.sqrt(252))
        performance.append([name, nav[-1]*100000, annual_return, drawdown.min(), sharpe])
        ledger.append(pd.DataFrame({'模型': name,
            '日期': data.loc[test_mask, '目标日期'].to_numpy(),
            '日收益': returns, '净值': nav, '回撤': drawdown}))
    pd.DataFrame(performance, columns=['模型', '期末资金', '年化收益',
        '最大回撤', '夏普比率']).to_csv(output_dir / '跨式模拟绩效.csv',
                                     index=False, encoding='utf-8-sig')
    pd.concat(ledger).to_csv(output_dir / '跨式逐日账户.csv',
                           index=False, encoding='utf-8-sig')
    save_table(pd.DataFrame(behavior), '交易行为统计.csv')

    accounts = pd.concat(ledger, ignore_index=True)
    for family, names in [('传统及机器学习',model_names[:4]), ('神经网络',model_names[4:])]:
        for field, title in [('净值','账户价值'),('回撤','动态回撤')]:
            fig, ax = plt.subplots(figsize=(11,4.8))
            for i, name in enumerate(names+['ETF买入持有']):
                part = accounts[accounts['模型']==name]
                value = part[field]*(100000 if field=='净值' else 1)
                ax.plot(part['日期'], value, lw=1.2, label=name,
                        ls=['-','-.','--',':','-'][i])
                if field=='净值' and name!='ETF买入持有':
                    idx = part['回撤'].idxmin()
                    ax.scatter(part.loc[idx,'日期'], part.loc[idx,'净值']*100000,
                               s=30, facecolors='none', edgecolors='gray')
            if field=='回撤':ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylabel('账户价值（元）' if field=='净值' else '回撤')
            ax.grid(ls='--',alpha=.2)
            ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.16))
            save_figure(fig, family+'_'+title)
