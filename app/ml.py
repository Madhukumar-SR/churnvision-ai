"""Reproducible churn pipeline. Synthetic demo or IBM-compatible CSV."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, roc_curve, precision_recall_curve)
from xgboost import XGBClassifier, DMatrix

NUM = ['tenure','MonthlyCharges','TotalCharges']
OPTIONS = {'Contract':['Month-to-month','One year','Two year'],
 'InternetService':['DSL','Fiber optic','No'],
 'TechSupport':['Yes','No','No internet service'],
 'OnlineSecurity':['Yes','No','No internet service'],
 'PaymentMethod':['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)'],
 'PaperlessBilling':['Yes','No']}
CAT=list(OPTIONS); FEATURES=NUM+CAT

def demo_data(n=7043):
    r=np.random.default_rng(42)
    contract=r.choice(OPTIONS['Contract'],n,p=[.55,.23,.22]); internet=r.choice(OPTIONS['InternetService'],n,p=[.35,.45,.20])
    tenure=np.clip(r.gamma(1.7,18,n).astype(int)+(contract=='Two year')*18,0,72)
    monthly=np.round(np.clip(20+(internet=='DSL')*30+(internet=='Fiber optic')*55+r.normal(0,13,n),18,120),2)
    support=np.where(internet=='No','No internet service',r.choice(['Yes','No'],n,p=[.35,.65])); security=np.where(internet=='No','No internet service',r.choice(['Yes','No'],n,p=[.4,.6]))
    payment=r.choice(OPTIONS['PaymentMethod'],n,p=[.35,.18,.24,.23]); paper=r.choice(['Yes','No'],n,p=[.60,.40])
    logit=-1.7+1.1*(contract=='Month-to-month')-.8*(contract=='Two year')-.035*tenure+.012*(monthly-55)+.55*(support=='No')+.35*(security=='No')+.5*(payment=='Electronic check')+.15*(paper=='Yes')+.3*(internet=='Fiber optic')
    churn=r.binomial(1,1/(1+np.exp(-logit)))
    return pd.DataFrame({'customerID':[f'CV-{i+1:05d}' for i in range(n)],'tenure':tenure,'MonthlyCharges':monthly,'TotalCharges':np.round(monthly*tenure,2),'Contract':contract,'InternetService':internet,'TechSupport':support,'OnlineSecurity':security,'PaymentMethod':payment,'PaperlessBilling':paper,'Churn':np.where(churn,'Yes','No')})

def load_data():
    path=Path(os.getenv('CHURN_DATA_PATH','data/telco.csv'))
    if not path.is_file():
        if os.getenv('CHURN_DATA_PATH'): raise FileNotFoundError(path)
        return demo_data(),'Synthetic telecom demo (not real customer records)'
    df=pd.read_csv(path)
    missing=set(FEATURES+['Churn'])-set(df.columns)
    if missing: raise ValueError(f'Missing training columns: {sorted(missing)}')
    if 'customerID' not in df: df['customerID']=[f'CV-{i+1:05d}' for i in range(len(df))]
    df=df.drop_duplicates('customerID').copy()
    for c in NUM: df[c]=pd.to_numeric(df[c],errors='coerce')
    for c in CAT: df[c]=df[c].where(df[c].isin(OPTIONS[c]),np.nan)
    df['Churn']=df['Churn'].astype(str).str.strip().str.lower().map({'yes':'Yes','no':'No','1':'Yes','0':'No'})
    df=df.dropna(subset=['Churn'])
    return df,'User-provided IBM-compatible CSV (verify source and permissions)'

def prep():
    return ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)],verbose_feature_names_out=False)

def metrics(y,p,t):
    pred=p>=t
    return {k:round(float(v),4) for k,v in {'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),'auc':roc_auc_score(y,p),'pr_auc':average_precision_score(y,p)}.items()}

class Engine:
    def __init__(self):
        self.df,self.source=load_data(); x=self.df[FEATURES]; y=(self.df.Churn=='Yes').astype(int)
        if len(x)<100 or y.value_counts().min()<20: raise ValueError('Training requires at least 100 rows and 20 examples in each class.')
        xdev,xt,ydev,yt=train_test_split(x,y,test_size=.2,stratify=y,random_state=42)
        xa,xv,ya,yv=train_test_split(xdev,ydev,test_size=.25,stratify=ydev,random_state=42)
        candidates={'Logistic regression':LogisticRegression(max_iter=1000,random_state=42),'XGBoost':XGBClassifier(n_estimators=140,max_depth=3,learning_rate=.06,subsample=.85,colsample_bytree=.9,eval_metric='logloss',random_state=42,n_jobs=1)}
        self.comparison=[]; best=-1
        for name,est in candidates.items():
            pipe=Pipeline([('prep',prep()),('model',est)]); pipe.fit(xa,ya)
            pv=pipe.predict_proba(xv)[:,1]
            t=max(np.arange(.1,.81,.025),key=lambda q:f1_score(yv,pv>=q,zero_division=0)); t=float(round(t,3))
            score=roc_auc_score(yv,pv); pt=pipe.predict_proba(xt)[:,1]
            row={'name':name,'threshold':t,'validation_auc':round(float(score),4),**metrics(yt,pt,t)};self.comparison.append(row)
            if score>best: best=score; self.pipe=pipe; self.name=name; self.threshold=t; self.performance=row; self.pt=pt
        fpr,tpr,_=roc_curve(yt,self.pt); pr,rc,_=precision_recall_curve(yt,self.pt)
        self.details={'source':self.source,'selected':self.name,'threshold':self.threshold,'comparison':self.comparison,'test_metrics':self.performance,'split':{'train':len(xa),'validation':len(xv),'test':len(xt)},'confusion':confusion_matrix(yt,self.pt>=self.threshold,labels=[0,1]).tolist(),'roc':[[round(float(a),4),round(float(b),4)] for a,b in zip(fpr,tpr)],'pr':[[round(float(a),4),round(float(b),4)] for a,b in zip(rc,pr)]}
        self.df['probability']=self.pipe.predict_proba(x)[:,1]
        tx=self.pipe['prep'].transform(xt); contributions=self.contributions(tx)
        names=self.pipe['prep'].get_feature_names_out(); grouped={f:0. for f in FEATURES}
        for j,n in enumerate(names): grouped[self.group(n)]+=float(np.abs(contributions[:,j]).mean())
        self.details['importance']=[{'feature':k,'value':round(v,4)} for k,v in sorted(grouped.items(),key=lambda z:-z[1])]
    @staticmethod
    def group(n):
        return next((c for c in CAT if n.startswith(c+'_')),n)
    def contributions(self,tx):
        model=self.pipe['model']
        if self.name=='XGBoost': return model.get_booster().predict(DMatrix(tx),pred_contribs=True)[:,:-1]
        return tx*model.coef_[0]
    def predict(self,df):
        p=self.pipe.predict_proba(df[FEATURES])[:,1]
        return p
    def explain(self,df):
        tx=self.pipe['prep'].transform(df[FEATURES]); vals=self.contributions(tx)[0]; names=self.pipe['prep'].get_feature_names_out(); grouped={f:0. for f in FEATURES}
        for n,v in zip(names,vals): grouped[self.group(n)]+=float(v)
        return [{'feature':k,'contribution':round(v,4)} for k,v in sorted(grouped.items(),key=lambda z:-abs(z[1]))]
