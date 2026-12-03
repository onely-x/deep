# 08_传统模型网格搜索
# 参考本科网格脚本：原表输入，固定训练/验证划分，选定后合并重训。
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error

from sklearn.model_selection import GridSearchCV, ParameterGrid, PredefinedSplit
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from threadpoolctl import threadpool_limits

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


# ========= 2. 当前论文的完整搜索范围 =========
def get_model_configs():
    return [
        ('OLS', LinearRegression(n_jobs=1), {'fit_intercept':[True]}),
        ('SVR', SVR(max_iter=-1,cache_size=128), [
            {'kernel':['rbf'],'C':[0.1,100],
             'epsilon':[0.001,0.01,0.2],
             'gamma':['scale','auto',0.001,0.01,0.1]},
            {'kernel':['linear'],'C':[0.1,100],
             'epsilon':[0.001,0.01,0.2]}]),
        ('随机森林', RandomForestRegressor(random_state=42,n_jobs=1),
            {'n_estimators':[200,500,1000],
             'max_depth':[10,20,30,None],
             'min_samples_split':[2,5,10],
             'min_samples_leaf':[1,3,5],
             'max_features':['sqrt','log2',None],
             'bootstrap':[True]}),
        ('XGBoost', XGBRegressor(random_state=42,n_jobs=1,
            objective='reg:squarederror',tree_method='hist'),
            {'learning_rate':[0.01,0.05,0.1],
             'n_estimators':[200,500,1000],
             'max_depth':[3,6,10],
             'colsample_bytree':[0.6,0.8,1.0],
             'subsample':[0.6,0.8,1.0],
             'reg_alpha':[0,0.1,1],
             'reg_lambda':[1,1.5,2]})]

def search_parameters(model, grid, train_x, train_y, val_x, val_y,
                      fallback, n_jobs=2):
    # refit=False，避免把合并样本拟合结果当成验证结果。
    def score(estimator, x, y):
        p=estimator.predict(x)
        if hasattr(estimator,'fit_status_') and estimator.fit_status_!=0:
            raise ValueError('SVR未收敛')
        if not np.isfinite(p).all():
            raise ValueError('非有限预测值')
        return r2_score(y,np.where(p>0,p,fallback))
    split=PredefinedSplit(np.r_[np.full(len(train_y),-1),
                                np.zeros(len(val_y),dtype=int)])
    gs=GridSearchCV(model,grid,cv=split,scoring=score,refit=False,
        n_jobs=n_jobs,pre_dispatch=n_jobs,error_score='raise')
    with threadpool_limits(limits=1):
        gs.fit(np.vstack([train_x,val_x]),np.r_[train_y,val_y])
    return gs

def metrics(y,p):
    return {'R2':r2_score(y,p),'RMSE':np.sqrt(np.mean((y-p)**2)),
            'MAE':mean_absolute_error(y,p)}

if __name__=='__main__':
    file_path=Path(__file__).with_name('merged4.xlsx')
    output_dir=Path(__file__).parent/'运行结果'/'08_传统模型网格搜索'
    output_dir.mkdir(parents=True,exist_ok=True)
    df,data,X,y,train_mask,val_mask,test_mask,features,rows=load_and_preprocess(file_path)
    # 若只复现主表，可只保留最后一个16项信息集；完整信息增量使用四组。
    feature_groups={'4项波动':[0,1,2,3],
        '10项含期权':[0,1,2,3,5,6,7,8,9,10],
        '13项日频':list(range(13)),'16项完整':list(range(16))}
    n_jobs=2  # 按电脑内存调整，模型内部固定单线程。
    choices=[]; candidates=[]
    fallback=data['RV22'].to_numpy()
    configs=get_model_configs()
    for group,indices in feature_groups.items():
        xx=X[:,-1,indices]
        scaler=StandardScaler().fit(xx[train_mask])
        train_x=scaler.transform(xx[train_mask])
        val_x=scaler.transform(xx[val_mask])
        for name,model,grid in configs:
            print(group,name,'候选数',len(ParameterGrid(grid)),flush=True)
            gs=search_parameters(model,grid,train_x,y[train_mask],
                val_x,y[val_mask],fallback[val_mask],n_jobs)
            choices.append((group,indices,name,model,gs.best_params_))
            for i,(params,r2) in enumerate(zip(gs.cv_results_['params'],
                    gs.cv_results_['mean_test_score']),1):
                # mean_test_score是sklearn字段名，这里实际指验证集R²。
                candidates.append({'信息集':group,'模型':name,
                    '候选序号':i,'验证R2':r2,**params})
            pd.DataFrame(candidates).to_csv(output_dir/'全部验证候选.csv',
                index=False,encoding='utf-8-sig')
            print('验证选定：',gs.best_params_,flush=True)
    # 所有信息集与模型选择完成后，才评分测试集。
    from sklearn.base import clone
    summary=[];selected=[]
    predictions=data.loc[test_mask,['TradingDate','目标日期','实际波动率']].copy()
    refit_mask=train_mask|val_mask
    for group,indices,name,constructor,params in choices:
        xx=X[:,-1,indices]
        for phase,fit_mask,score_mask in [
                ('验证',train_mask,val_mask),('测试',refit_mask,test_mask)]:
            scaler=StandardScaler().fit(xx[fit_mask])
            model=clone(constructor).set_params(**params)
            model.fit(scaler.transform(xx[fit_mask]),y[fit_mask])
            p=model.predict(scaler.transform(xx[score_mask]))
            p=np.where(p>0,p,fallback[score_mask])
            summary.append({'信息集':group,'模型':name,'阶段':phase,
                '拟合样本数':int(fit_mask.sum()),**metrics(y[score_mask],p)})
            if phase=='测试':predictions[group+'_'+name]=p
        selected.append({'信息集':group,'模型':name,**params})
    pd.DataFrame(selected).to_csv(output_dir/'验证选定参数.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(summary).to_csv(output_dir/'选参后验证与测试指标.csv',index=False,encoding='utf-8-sig')
    predictions.to_csv(output_dir/'合并重训测试预测.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(summary).to_string(index=False))
