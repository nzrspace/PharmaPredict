"""PharmaPredict FYP: chronological RF training with leakage-safe encoders.
Run: python train_model_final_fyp.py --data pharmacy_cleaned_v2.csv --out artifacts_final --quick
Full: python train_model_final_fyp.py --data pharmacy_cleaned_v2.csv --out artifacts_final
"""
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

FEATURES=['name_enc','dosage_form_enc','type_enc','Day','Month','Year','DayOfWeek','Hour','Minute']

def scores(y,p):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float);valid=y!=0
    return {'MAE':float(mean_absolute_error(y,p)),'RMSE':float(np.sqrt(mean_squared_error(y,p))),
            'R2':float(r2_score(y,p)),'MAPE_%':float(np.mean(np.abs((y[valid]-p[valid])/y[valid]))*100) if valid.any() else None}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='pharmacy_cleaned_v2.csv');ap.add_argument('--out',default='artifacts_final');ap.add_argument('--quick',action='store_true');args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.data,low_memory=False)
    for col in ['name','dosage_form','type']:
        df[col]=df[col].fillna('Unknown').astype(str).str.strip()
    df['addeddate']=pd.to_datetime(df['addeddate'],format='%m/%d/%Y',errors='coerce')
    times=pd.to_datetime(df['time_'].astype(str).str.strip().str.upper().str.replace(r'\s+','',regex=True),format='%I:%M%p',errors='coerce')
    df['Hour']=times.dt.hour;df['Minute']=times.dt.minute
    df['Sales_Sheet']=pd.to_numeric(df['Sales_Sheet'],errors='coerce')
    df=df.dropna(subset=['addeddate','Hour','Minute','Sales_Sheet']).copy()
    df=df[df['Sales_Sheet']>=0].copy()
    df['Hour']=df['Hour'].astype(int);df['Minute']=df['Minute'].astype(int)
    for c,attr in [('Day','day'),('Month','month'),('Year','year')]:df[c]=getattr(df['addeddate'].dt,attr)
    df['DayOfWeek'] = df['addeddate'].dt.day_of_week
    df['type_enc']=df['type'].str.lower().eq('supply').astype(int)
    df=df.sort_values(['addeddate','Hour','Minute'],kind='stable').reset_index(drop=True)
    # No calendar date is shared across train and test.
    boundary=df.iloc[int(len(df)*.8)]['addeddate']
    train=df[df.addeddate<boundary].copy();test=df[df.addeddate>=boundary].copy()
    if len(train)<100 or len(test)<10:raise ValueError('Insufficient train/test rows')
    encoders={}
    for c in ['name','dosage_form']:
        mapping={v:i for i,v in enumerate(sorted(train[c].unique()))}
        encoders[c]=mapping
        train[c+'_enc']=train[c].map(mapping).astype(int)
        test[c+'_enc']=test[c].map(mapping).fillna(-1).astype(int)
    X=train[FEATURES];y=train['Sales_Sheet'];Xt=test[FEATURES];yt=test['Sales_Sheet']
    base=RandomForestRegressor(n_estimators=120,max_depth=20,min_samples_split=10,max_features='sqrt',random_state=42,n_jobs=-1)
    base.fit(X,y);base_scores=scores(yt,base.predict(Xt));print('Baseline:',base_scores,flush=True)
    grid=({'n_estimators':[80,120],'max_depth':[15,20],'min_samples_leaf':[1,3]}
          if args.quick else {'n_estimators':[120,300],'max_depth':[15,20,None],'min_samples_split':[5,10],'min_samples_leaf':[1,3]})
    search=GridSearchCV(RandomForestRegressor(random_state=42,n_jobs=-1,max_features='sqrt'),grid,
        cv=TimeSeriesSplit(n_splits=5),scoring='neg_root_mean_squared_error',n_jobs=1,verbose=1,refit=False)
    search.fit(X,y);print('Best params:',search.best_params_,flush=True)
    model=RandomForestRegressor(random_state=42,n_jobs=-1,max_features='sqrt',**search.best_params_)
    model.fit(X,y);pred=model.predict(Xt);tuned_scores=scores(yt,pred)
    print('Tuned:',tuned_scores,flush=True)
    # Aggregation uses known historical test order lines: NOT independent future forecast validation.
    totals={};testout=test[['addeddate','name','dosage_form','type','Sales_Sheet']].copy();testout['predicted']=pred
    for label,rule in [('Daily','D'),('Weekly','W-SUN'),('Monthly','MS')]:
        agg=testout.set_index('addeddate')[['Sales_Sheet','predicted']].resample(rule).sum()
        agg.to_csv(out/f'{label.lower()}_test_totals.csv')
        if len(agg)>1:totals[label]=scores(agg.Sales_Sheet,agg.predicted)
    mdi=pd.DataFrame({'feature':FEATURES,'MDI':model.feature_importances_})
    sample=Xt.sample(n=min(1500,len(Xt)),random_state=42)
    perm=permutation_importance(model,sample,yt.loc[sample.index],n_repeats=2,random_state=42,scoring='neg_root_mean_squared_error',n_jobs=1)
    mdi['Permutation']=perm.importances_mean;mdi.to_csv(out/'feature_importance.csv',index=False)
    joblib.dump({'model':model,'encoders':encoders,'features':FEATURES},out/'rf_model.joblib',compress=3)
    df.drop(columns=['time_'],errors='ignore').to_csv(out/'clean_data.csv.gz',index=False,compression='gzip')
    testout.to_csv(out/'test_predictions.csv.gz',index=False,compression='gzip')
    metrics={'baseline':base_scores,'tuned':tuned_scores,'best_params':search.best_params_,
       'cv_rmse':float(-search.best_score_),'n_train':len(train),'n_test':len(test),
       'train_end':str(train.addeddate.max().date()),'test_start':str(test.addeddate.min().date()),
       'period_metrics':totals,'period_metrics_note':'Known historical test orders, not future forecasting validation',
       'prediction_unit':'order_line'}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print('Saved to',out.resolve(),flush=True)
if __name__=='__main__':main()
