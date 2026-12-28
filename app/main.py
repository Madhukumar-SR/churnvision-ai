from contextlib import asynccontextmanager
from pathlib import Path
from io import BytesIO
from typing import Literal
import csv,io
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from app.ml import Engine, FEATURES, NUM, CAT, OPTIONS

@asynccontextmanager
async def lifespan(app):
    app.state.engine=Engine()
    yield
app=FastAPI(title='ChurnVision AI',version='2.0.0',description='Customer churn analytics and explainable ML inference.',lifespan=lifespan)
STATIC=Path(__file__).parent/'static'
app.mount('/static',StaticFiles(directory=STATIC),name='static')
class Customer(BaseModel):
    tenure:int=Field(ge=0,le=120)
    MonthlyCharges:float=Field(ge=0,le=10000,allow_inf_nan=False)
    TotalCharges:float=Field(ge=0,le=1000000,allow_inf_nan=False)
    Contract:Literal['Month-to-month','One year','Two year']
    InternetService:Literal['DSL','Fiber optic','No']
    TechSupport:Literal['Yes','No','No internet service']
    OnlineSecurity:Literal['Yes','No','No internet service']
    PaymentMethod:Literal['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)']
    PaperlessBilling:Literal['Yes','No']
    @model_validator(mode='after')
    def check_services(self):
        if any((self.InternetService=='No')!=(v=='No internet service') for v in [self.TechSupport,self.OnlineSecurity]): raise ValueError('Internet and add-on services must be consistent.')
        return self

def eng(): return app.state.engine
@app.get('/',include_in_schema=False)
def home(): return FileResponse(STATIC/'index.html')
@app.get('/health')
def health(): return {'status':'ok','model':eng().name}
@app.get('/api/model')
def model(): return eng().details
@app.get('/api/schema')
def schema(): return {'numeric':NUM,'options':OPTIONS,'features':FEATURES}

def tier(p): return 'High' if p>=.7 else 'Medium' if p>=.4 else 'Low'
def rec(customer,p):
    if p<.4: return 'Maintain engagement and monitor changes.'
    if customer['Contract']=='Month-to-month': return 'Offer a longer-term contract with a transparent loyalty discount.'
    if customer['TechSupport']=='No': return 'Offer proactive technical support and onboarding.'
    return 'Schedule a retention outreach and review the service plan.'

@app.get('/api/dashboard')
def dashboard(contract:str='All',internet:str='All',threshold:float=Query(.5,ge=0,le=1)):
    e=eng(); d=e.df
    if contract!='All': d=d[d.Contract==contract]
    if internet!='All': d=d[d.InternetService==internet]
    churn=d.Churn.eq('Yes'); active=d[~churn].copy(); high=active[active.probability>=threshold].sort_values('probability',ascending=False)
    def groups(col):
        return [{'name':str(k),'customers':len(g),'churned':int(g.Churn.eq('Yes').sum()),'rate':round(float(g.Churn.eq('Yes').mean()*100),2)} for k,g in d.groupby(col,dropna=False,observed=True)]
    t=d.copy();t['TenureBand']=pd.cut(t.tenure,[-1,12,24,48,120],labels=['0–12 mo','13–24 mo','25–48 mo','49+ mo']); tenure=[{'name':str(k),'rate':round(float(g.Churn.eq('Yes').mean()*100),2),'customers':len(g)} for k,g in t.groupby('TenureBand',observed=True)]
    risk=[{'name':label,'count':int(sum(tier(p)==label for p in active.probability))} for label in ['Low','Medium','High']]
    rows=[{'id':str(r.customerID),'contract':str(r.Contract),'tenure':int(r.tenure) if pd.notna(r.tenure) else None,'monthly':round(float(r.MonthlyCharges),2) if pd.notna(r.MonthlyCharges) else None,'probability':round(float(r.probability),4),'tier':tier(r.probability)} for r in high.head(30).itertuples()]
    return {'source':e.source,'total':len(d),'churned':int(churn.sum()),'rate':round(float(churn.mean()*100),2) if len(d) else 0,'active':len(active),'flagged':len(high),'revenue_at_risk':round(float(high.MonthlyCharges.sum()),2),'weighted_exposure':round(float((active.MonthlyCharges*active.probability).sum()),2),'contracts':groups('Contract'),'internet':groups('InternetService'),'payments':groups('PaymentMethod'),'tenure':tenure,'risk':risk,'rows':rows,'threshold':threshold}
@app.post('/api/predict')
def predict(customer:Customer):
    data=customer.model_dump(); df=pd.DataFrame([data]); e=eng(); p=float(e.predict(df)[0]); return {'probability':round(p,6),'prediction':'Churn' if p>=e.threshold else 'Retain','tier':tier(p),'threshold':e.threshold,'model':e.name,'explanation':e.explain(df),'recommendation':rec(data,p)}
@app.get('/api/template')
def template():
    data={'tenure':12,'MonthlyCharges':80,'TotalCharges':960,'Contract':'Month-to-month','InternetService':'Fiber optic','TechSupport':'No','OnlineSecurity':'No','PaymentMethod':'Electronic check','PaperlessBilling':'Yes'}
    return StreamingResponse(iter([pd.DataFrame([data]).to_csv(index=False)]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=churn-template.csv'})
@app.post('/api/batch')
async def batch(file:UploadFile=File(...)):
    raw=await file.read(2_000_001)
    if len(raw)>2_000_000: raise HTTPException(413,'File must be under 2 MB.')
    try: d=pd.read_excel(BytesIO(raw),nrows=2001,engine='openpyxl') if (file.filename or '').lower().endswith('.xlsx') else pd.read_csv(BytesIO(raw),nrows=2001)
    except Exception: raise HTTPException(422,'Invalid CSV or XLSX.')
    if not 0<len(d)<=2000: raise HTTPException(422,'Upload 1–2,000 rows.')
    missing=set(FEATURES)-set(d.columns)
    if missing: raise HTTPException(422,f'Missing columns: {sorted(missing)}')
    rows=[]
    for i,row in enumerate(d[FEATURES].to_dict('records')):
        try: rows.append(Customer(**row).model_dump())
        except Exception: raise HTTPException(422,f'Invalid values on CSV row {i+2}. Check schema and service consistency.')
    e=eng(); result=pd.DataFrame(rows); p=e.predict(result);result['churn_probability']=p.round(6);result['prediction']=np.where(p>=e.threshold,'Churn','Retain');result['risk_tier']=[tier(q) for q in p];result['monthly_weighted_exposure']=(result.MonthlyCharges*p).round(2);result['retention_action']=[rec(row,float(score)) for row,score in zip(rows,p)]
    return StreamingResponse(iter([result.to_csv(index=False)]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=churn-predictions.csv'})

@app.post('/api/scenarios')
def scenarios(customer:Customer):
    base=customer.model_dump()
    variants=[('Current profile',base)]
    if base['Contract']=='Month-to-month':
        variants.append(('One-year contract',{**base,'Contract':'One year'}))
    if base['InternetService']!='No' and base['TechSupport']=='No':
        variants.append(('Add technical support',{**base,'TechSupport':'Yes'}))
    if base['InternetService']!='No' and base['OnlineSecurity']=='No':
        variants.append(('Add online security',{**base,'OnlineSecurity':'Yes'}))
    variants.append(('10% lower monthly charge',{**base,'MonthlyCharges':round(base['MonthlyCharges']*.9,2)}))
    scores=eng().predict(pd.DataFrame([v for _,v in variants]))
    return {'scenarios':[{'name':name,'probability':round(float(score),6),'change_pp':round(float(score-scores[0])*100,2)} for (name,_),score in zip(variants,scores)],'note':'Model sensitivity only; not a causal estimate of intervention effectiveness.'}

@app.get('/api/retention-report')
def retention_report(contract:str='All',internet:str='All',threshold:float=Query(.5,ge=0,le=1)):
    d=dashboard(contract,internet,threshold)
    rows=[{'metric':k,'value':d[k]} for k in ['source','total','churned','rate','active','flagged','revenue_at_risk','weighted_exposure','threshold']]
    return StreamingResponse(iter([pd.DataFrame(rows).to_csv(index=False)]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=retention-report.csv'})

@app.get('/api/data-quality')
def data_quality():
    e=eng(); d=e.df
    return {'records':len(d),'missing_values':int(d.isna().sum().sum()),'duplicate_customer_ids':int(d.customerID.duplicated().sum()),'source':e.source}

@app.get('/api/segments')
def segments():
    d=eng().df.copy()
    d['churned']=d.Churn.eq('Yes').astype(int)
    d['tenure_band']=pd.cut(d.tenure,[-1,12,24,48,120],labels=['0–12','13–24','25–48','49+'])
    rows=d.groupby(['Contract','tenure_band'],observed=True).agg(customers=('churned','size'),churned=('churned','sum'),mean_monthly=('MonthlyCharges','mean')).reset_index()
    rows['churn_rate']=rows.churned/rows.customers
    return {'segments':rows.astype({'tenure_band':'str'}).to_dict('records'),'note':'Descriptive segment statistics; not causal.'}
