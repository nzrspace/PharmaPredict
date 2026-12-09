"""Train a true daily medicine-demand Random Forest and save a forecastable bundle.
Run: python train_daily_demand.py --data pharmacy_cleaned_v3.csv --out artifacts_demand
Uses lagged actual daily sales; evaluates recursive future predictions on held-out dates.
"""
import argparse, json, re
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES=['product_id','dow','month','day','lag1','lag7','lag14','roll7','roll28','nonzero7']

def clean_name(s):
    s=str(s).strip()
    if not re.search('[A-Za-z0-9]',s) or len(re.sub('[^A-Za-z0-9]','',s))<3: return False
    if re.fullmatch(r'\d+',s): return False
    bad=['mascara','eyebrow','eyelash','lipstick','lip gloss','lip tint','blush','concealer','nail polish','perfume','brow gel','brow pencil','eyeshadow','foundation makeup']
    return not any(re.search(r'(?<!\w)'+re.escape(t)+r'(?!\w)',s.lower()) for t in bad)

def make_features(history, date, pid):
    # history: daily quantities ending immediately BEFORE date
    a=np.asarray(history,dtype=float)
    def lag(n): return float(a[-n]) if len(a)>=n else 0.
    return [pid,date.weekday(),date.month,date.day,lag(1),lag(7),lag(14),float(a[-7:].mean()) if len(a) else 0.,float(a[-28:].mean()) if len(a) else 0.,float((a[-7:]>0).sum())]

def forecast(model, history, pid, dates):
    values=list(map(float,history)); predictions=[]
    for date in dates:
        row=pd.DataFrame([make_features(values,pd.Timestamp(date),pid)],columns=FEATURES)
        y=max(0.,float(model.predict(row)[0]));predictions.append(y);values.append(y)
    return np.asarray(predictions)

def score(y,p):
    return {'MAE':round(float(mean_absolute_error(y,p)),4),'RMSE':round(float(np.sqrt(mean_squared_error(y,p))),4),
            'R2':round(float(r2_score(y,p)),4) if len(y)>1 else None,
            'WAPE_%':round(float(100*np.abs(np.asarray(y)-np.asarray(p)).sum()/max(np.asarray(y).sum(),1)),2)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='pharmacy_cleaned_v3.csv');ap.add_argument('--out',default='artifacts_demand');ap.add_argument('--min-days',type=int,default=20);ap.add_argument('--trees',type=int,default=120);a=ap.parse_args()
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    df=pd.read_csv(a.data,low_memory=False)
    df['addeddate']=pd.to_datetime(df.addeddate,format='%m/%d/%Y',errors='coerce')
    df['Sales_Sheet']=pd.to_numeric(df.Sales_Sheet,errors='coerce')
    df=df.dropna(subset=['addeddate','Sales_Sheet','name'])
    df=df[(df.Sales_Sheet>=0)&df.name.map(clean_name)].copy()
    df['name']=df.name.astype(str).str.strip()
    daily=df.groupby(['name','addeddate'],as_index=False)['Sales_Sheet'].sum()
    dates=pd.date_range(daily.addeddate.min(),daily.addeddate.max(),freq='D')
    # Split on calendar date, not transaction rows.
    cutoff=dates[int(len(dates)*.8)]
    count=daily[daily.addeddate<cutoff].groupby('name').addeddate.nunique()
    products=sorted(count[count>=a.min_days].index)
    if not products:raise ValueError('No products meet the min-days threshold')
    pid={p:i for i,p in enumerate(products)}
    daily=daily[daily.name.isin(products)]
    pivot=daily.pivot(index='addeddate',columns='name',values='Sales_Sheet').reindex(dates).fillna(0).reindex(columns=products)
    X=[];Y=[]
    # Only training dates; no future actuals enter lag features.
    train_dates=dates[dates<cutoff]
    for product in products:
        series=pivot[product].to_numpy(dtype=float)
        for i in range(28,len(train_dates)):
            X.append(make_features(series[:i],train_dates[i],pid[product]));Y.append(series[i])
    X=pd.DataFrame(X,columns=FEATURES);Y=np.asarray(Y)
    print(f'Training {len(products):,} products, {len(X):,} product-days; test starts {cutoff.date()}',flush=True)
    model=RandomForestRegressor(n_estimators=a.trees,max_depth=18,min_samples_leaf=3,min_samples_split=8,max_features=.8,n_jobs=-1,random_state=42)
    model.fit(X,Y)
    test_dates=dates[dates>=cutoff];rows=[]
    # Genuine recursive held-out forecast: no actual test demand used as inputs.
    for j,product in enumerate(products):
        history=pivot.loc[pivot.index<cutoff,product].to_numpy(dtype=float)
        preds=forecast(model,history,pid[product],test_dates)
        actual=pivot.loc[test_dates,product].to_numpy(dtype=float)
        for d,y,p in zip(test_dates,actual,preds):rows.append((product,d,y,p))
        if (j+1)%250==0:print('Backtested',j+1,'products',flush=True)
    test=pd.DataFrame(rows,columns=['name','date','actual','predicted'])
    metrics={'daily':score(test.actual,test.predicted),'n_products':len(products),'n_train_rows':len(X),
             'train_end':str(train_dates.max().date()),'test_start':str(cutoff.date()),
             'forecast_method':'recursive daily forecast using only training history'}
    for key,rule in [('weekly','W-SUN'),('monthly','MS')]:
        # Evaluate complete periods only, avoiding partial boundary periods.
        z=test.set_index('date').groupby('name')[['actual','predicted']].resample(rule).sum().reset_index()
        counts=test.set_index('date').groupby('name')['actual'].resample(rule).size().reset_index(name='n')
        z=z.merge(counts,on=['name','date'])
        if key=='weekly':z=z[z.n==7]
        else:z=z[z.apply(lambda r:r.n==pd.Timestamp(r.date).days_in_month,axis=1)]
        if len(z):metrics[key]=score(z.actual,z.predicted)
    joblib.dump({'model':model,'features':FEATURES,'product_ids':pid,'last_date':str(dates.max().date()),
                 'history':{p:pivot[p].to_numpy(dtype=np.float32) for p in products},
                 'start_date':str(dates.min().date())},out/'daily_demand_model.joblib',compress=3)
    test.to_csv(out/'daily_backtest.csv.gz',index=False,compression='gzip')
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    pd.DataFrame({'name':products,'sales_days_before_split':[int(count[p]) for p in products]}).to_csv(out/'supported_products.csv',index=False)
    print(json.dumps(metrics,indent=2));print('Saved:',out.resolve())
if __name__=='__main__':main()
