import pytest
from fastapi.testclient import TestClient
from app.main import app
@pytest.fixture(scope='module')
def client():
    with TestClient(app) as c: yield c

def test_dashboard(client):
    assert client.get('/').status_code==200
    assert client.get('/health').json()['status']=='ok'
    d=client.get('/api/dashboard').json()
    assert d['total']==d['active']+d['churned']
    assert sum(r['count'] for r in d['risk'])==d['active']
    assert client.get('/api/dashboard?contract=Two%20year').json()['total']<d['total']

def test_model(client):
    m=client.get('/api/model').json()
    assert len(m['comparison'])==2
    assert sum(map(sum,m['confusion']))==m['split']['test']
    assert 0<=m['test_metrics']['auc']<=1

def test_predict(client):
    import pandas as pd,io
    d=pd.read_csv(io.StringIO(client.get('/api/template').text)).iloc[0].to_dict()
    r=client.post('/api/predict',json=d)
    assert r.status_code==200,r.text
    assert 0<=r.json()['probability']<=1
    assert len(r.json()['explanation'])==9
    d['tenure']=-1
    assert client.post('/api/predict',json=d).status_code==422

def test_batch(client):
    r=client.post('/api/batch',files={'file':('template.csv',client.get('/api/template').content,'text/csv')})
    assert r.status_code==200,r.text
    assert 'churn_probability' in r.text
    assert client.post('/api/batch',files={'file':('bad.csv',b'x\n1','text/csv')}).status_code==422
