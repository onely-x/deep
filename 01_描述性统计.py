# 01_描述性统计
# 本文件可单独运行，输入为原始merged4.xlsx。

from pathlib import Path
import numpy as np
import pandas as pd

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

def save_table(table, filename):
    table.to_csv(output_dir / filename, index=False,
                 encoding='utf-8-sig')


if __name__ == '__main__':
    # 直接读取原始数据；也可把这里改为merged4.xlsx的绝对路径。
    file_path = Path(__file__).with_name('merged4.xlsx')
    output_dir = Path(__file__).parent / '运行结果' / '01_描述性统计'
    output_dir.mkdir(parents=True, exist_ok=True)
    df, data, X, y, train_mask, val_mask, test_mask, feature_cols, row_indices = load_and_preprocess(file_path)
    refit_mask = train_mask | val_mask
    fallback = data['RV22'].to_numpy()
    print('训练集1595期，验证集484期，测试集485期')
    stats = data[feature_cols+['实际波动率']].describe().T
    stats['missing_count'] = data[feature_cols+['实际波动率']].isna().sum()
    stats['skewness'] = data[feature_cols+['实际波动率']].skew()
    stats['excess_kurtosis'] = data[feature_cols+['实际波动率']].kurt()
    save_table(stats.rename_axis('变量').reset_index(), '共同样本描述性统计.csv')
    raw_stats = df.select_dtypes(include=np.number).describe().T
    save_table(raw_stats.rename_axis('变量').reset_index(), '原始日表描述性统计.csv')
    save_table(data[['TradingDate','目标日期',*feature_cols,'实际波动率']], '清洗后共同样本.csv')
    print(stats.to_string())
