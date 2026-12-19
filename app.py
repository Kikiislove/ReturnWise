"""ReturnWise • Business Analytics Challenge 2027"""
from pathlib import Path
from html import escape
import os, time, re
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)
from threadpoolctl import threadpool_limits

# 1. 언어와 화면 구성
S=st.session_state
colors=['#fff381','#fc91b9','#83e3ee','#bc9aff','#94f3ad','#ffab91']
inks=['#7541bc','#ce3467','#037c79','#b75e03']
roles='orderID orderDate articleID colorCode sizeCode productGroup quantity price rrp voucherAmount returnQuantity Returned'.split()
def t(a):
    return a.split('|')[S.get('lang',0)] if '|' in a else a

def cards(*pairs):
    for c,(a,b),color in zip(st.columns(len(pairs)),pairs,colors):
        c.markdown(f'<div class="tile" style="background:{color}"><small>{escape(t(a))}</small><strong>{escape(str(b))}</strong></div>',unsafe_allow_html=True)

def chart(fig,dark=False):
    fig.update_layout(template='plotly_dark' if dark else 'plotly_white',
        paper_bgcolor='#24242b' if dark else '#ffffff',plot_bgcolor='rgba(0,0,0,0)',
        colorway=colors if dark else inks,margin=dict(l=24,r=24,b=26,t=36),height=360)
    st.plotly_chart(fig,use_container_width=True,theme=None)
def download(d,name):
    st.download_button(t('다운로드|下载|Download')+' · '+name,d.to_csv(index=False).encode('utf-8-sig'),name,'text/csv')
def select(a,opts,i=0):
    return st.selectbox(t(a),opts,index=i,format_func=lambda x:t(str(x)))
def num(a,v,lo=0,hi=None):
    return st.number_input(t(a),min_value=type(v)(lo),max_value=hi,value=v)
def stop(msg):
    st.info(t(msg))
    st.stop()
def read(f):
    if f.name.lower().endswith(('xls','xlsx')):
        return pd.read_excel(f)
    return pd.read_csv(f,sep=None,engine='python',encoding='utf-8-sig',dtype={'sizeCode':str})
def numeric(x):
    return pd.to_numeric(x.astype(str).str.replace(r'[,₩€$%\s]','',regex=True),errors='coerce').replace([np.inf,-np.inf],np.nan)

# 원본 컬럼을 공통 항목으로 연결하고 주문 시점 정보만 파생변수로 사용
def features(raw,m):
    d=raw.copy().reset_index(drop=True)
    for a,b in m.items():
        if b and b in raw: d[a]=raw[b].values
    for k in ['price','quantity','rrp','voucherAmount','returnQuantity','Returned']:
        if k in d: d[k]=numeric(d[k])
    if 'returnQuantity' in d:
        r=d.returnQuantity
        d['Returned']=(r>0).astype(float).where(r.notna() & (r>=0))
    if 'orderDate' in d:
        date=pd.to_datetime(d.orderDate,errors='coerce')
        d['Month']=date.dt.month
        d['Weekday']=date.dt.weekday
    if {'price','quantity'}<=set(d):
        d['UnitPrice']=d.price/d.quantity.where(d.quantity>0)
        if 'rrp' in d: d['Discount']=1-d.UnitPrice/d.rrp.where(d.rrp>0)
    if 'voucherAmount' in d: d['Coupon']=(d.voucherAmount>0).astype(int)
    if 'orderID' in d:
        g=d.groupby('orderID')
        d['Lines']=g.orderID.transform('size')
        if 'quantity' in d: d['BasketQty']=g.quantity.transform('sum')
        if {'articleID','sizeCode','colorCode'}<=set(d):
            n=d.groupby(['orderID','articleID','colorCode']).sizeCode.transform('nunique')
            d['MultiSize']=(n>1).astype(float).where(n.notna())
    return d

# 2. 먼저 분할하고 학습 데이터에서만 결측값, 경계값, 인코딩 기준 추정
def split(d,mode,ratio,val,seed):
    def cut(df,r):
        if mode==0:
            dt=pd.to_datetime(df.orderDate,errors='raise')
            if dt.isna().any(): raise ValueError('orderDate')
            if 'orderID' in df and df.groupby('orderID').orderDate.nunique().max()>1: raise ValueError('orderID / orderDate')
            k=dt.sort_values().iloc[int(len(df)*(1-r))]
            return df[dt<k],df[dt>=k]
        if mode==1:
            a,b=next(GroupShuffleSplit(1,test_size=r,random_state=seed).split(df,groups=df.orderID))
            return df.iloc[a],df.iloc[b]
        return train_test_split(df,test_size=r,random_state=seed,stratify=df.Returned)
    a,c=cut(d,ratio)
    a,b=cut(a,val/(1-ratio))
    return a,b,c

class Prep:
    def __init__(self,cols,cat,missing,out,method,z,enc,scale):
        self.cols,self.cat=cols,cat
        self.n=[k for k in cols if k not in cat]
        self.missing,self.out,self.method,self.z,self.enc,self.scale=missing,out,method,z,enc,scale

    def transform(self,d,fit=False):
        x=d[self.cols].copy()
        for k in self.n: x[k]=numeric(x[k])
        for k in self.cat:
            x[k]=x[k].map(lambda a:str(a) if pd.notna(a) else np.nan)
        if fit:
            if self.missing=='Drop': x=x.dropna()
            self.fill={k:(x[k].mode().iloc[0] if not x[k].mode().empty else 'Unknown') if k in self.cat or self.missing=='Mode'
                       else (x[k].mean() if self.missing=='Mean' else x[k].median()) for k in self.cols}
        x=x.fillna(self.fill)
        if x.isna().any().any(): raise ValueError(t('빈 열을 제외하세요|请排除全空列|Remove empty columns'))
        if self.out:
            v=x[self.out]
            if fit:
                if self.method=='IQR':
                    q,h=v.quantile(.25),v.quantile(.75)
                    self.low,self.high=q-self.z*(h-q),h+self.z*(h-q)
                else: self.low,self.high=v.quantile(self.z),v.quantile(1-self.z)
                self.audit=pd.DataFrame({'Low':self.low,'High':self.high,'Count':((v<self.low)|(v>self.high)).sum()})
                self.audit['%']=100*self.audit.Count/len(x)
            if fit and self.method_remove:
                x=x[~((v<self.low)|(v>self.high)).any(axis=1)]
            elif not self.method_remove: x[self.out]=v.clip(self.low,self.high,axis=1)
        parts=[]
        if self.n:
            a=x[self.n].values.astype(float)
            if self.scale!='None':
                if fit: self.sc=(StandardScaler() if self.scale=='Standard' else MinMaxScaler()).fit(a)
                a=self.sc.transform(a)
            parts.append(pd.DataFrame(a,columns=self.n,index=x.index))
        if self.cat:
            if fit:
                if x[self.cat].nunique().sum()>700: raise ValueError(t('고유값이 너무 많습니다|类别太多，请移除编号类字段|Too many categories. Remove IDs.'))
                self.encoder=(OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1) if self.enc=='Label' else
                    OneHotEncoder(drop='first' if self.enc=='Dummy' else None,handle_unknown='ignore',sparse_output=False)).fit(x[self.cat])
            a=self.encoder.transform(x[self.cat])
            parts.append(pd.DataFrame(a,index=x.index,columns=self.encoder.get_feature_names_out(self.cat)))
        return pd.concat(parts,axis=1).astype('float32')

def scores(y,p,k):
    pred=p>=k
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(Accuracy=accuracy_score(y,pred),Precision=precision_score(y,pred,zero_division=0),
                Recall=recall_score(y,pred),Specificity=tn/(tn+fp),F1=f1_score(y,pred,zero_division=0),AUC=roc_auc_score(y,p))
def rankplot(y,p):
    a=np.asarray(y)[np.argsort(-p)]
    q=np.arange(1,11)/10
    hits=np.cumsum(a)[np.ceil(q*len(a)).astype(int)-1]
    return pd.DataFrame({'Top %':q*100,'Lift':hits/np.ceil(q*len(a))/a.mean(),'Gain':hits/a.sum()})

def load_data(raw,m):
    S.raw=raw
    S.mapping=m
    S.d=features(raw,m)
    S.models={}
    S.pop('parts',None)
    S.pop('final',None)
    S.pop('scenario',None)

def home():
    st.markdown('<div class="hero">ReturnWise <span>↗</span><p>'+t('주문에서 반품 위험과 개선 기회를 찾으세요.|从订单中发现退货风险与改善机会。|Find return risks and opportunities in your orders.')+'</p></div>',unsafe_allow_html=True)
    cards(('01 / DATA','Explore'),('02 / RISK','Predict'),('03 / VALUE','Simulate'))
    f=st.file_uploader(t('주문 파일|订单文件|Order file'),type=['csv','txt','xls','xlsx'])
    demo=Path(__file__).with_name('ReturnWise_demo.csv')
    a,b,c=st.columns(3)
    if a.button(t('파일 열기|读取文件|Open file'),disabled=f is None):
        r=read(f);load_data(r,{k:k for k in roles if k in r});st.rerun()
    if b.button(t('예시 데이터|示例数据|Load demo'),disabled=not demo.exists()):
        r=read(demo);load_data(r,{k:k for k in roles if k in r});st.rerun()
    if c.button(t('초기화|重置|Reset')):
        for k in list(S):
            if k not in ['lang','login']: S.pop(k,None)
        st.rerun()
    if demo.exists(): st.download_button('↓ ReturnWise_demo.csv',demo.read_bytes(),demo.name)
    else: st.caption(t('예시 파일을 직접 업로드하세요.|请手动上传演示 CSV。|Upload the demo CSV manually.'))
    if 'd' not in S:return
    r=S.raw
    with st.expander(t('변수 연결 · 다른 쇼핑몰|其他电商字段匹配|Map custom fields')):
        st.caption(t('Returned = 0/1 · returnQuantity 우선 · price는 행 합계|Returned 为 0/1，退货数量优先，price 为明细总额|Returned = 0/1. Return quantity overrides it. Price is line total.'))
        with st.form('map'):
            opts=['—']+list(r)
            cc=st.columns(3);m={}
            for i,k in enumerate(roles):
                v=cc[i%3].selectbox(k,opts,index=opts.index(S.mapping.get(k,'—')))
                if v!='—':m[k]=v
            if st.form_submit_button(t('적용|应用|Apply')):
                load_data(r,m);st.rerun()
    d=S.d
    cards(('Rows',f'{len(r):,}'),('Columns',len(r.columns)),('Orders',d.orderID.nunique() if 'orderID' in d else '—'),
          ('Returned / lines',f'{d.Returned.mean():.2%}' if 'Returned' in d else '—'))
    st.dataframe(r.head(10))
    st.caption(f'NA · {r.isna().sum().sum():,}')
    st.dataframe(r.describe().T)

def explore(d):
    a,b,c,h=st.tabs([t(x) for x in ['개요|概览|Overview','변수|变量|Fields','시각화|图表|Charts','상관관계|相关性|Correlation']])
    n=d.select_dtypes('number')
    with a:
        cards(('Rows',len(d)),('NA',d.isna().sum().sum()),('Duplicates',d.duplicated().sum()),('Numeric',len(n.columns)))
        chart(px.pie(names=['Numeric','Other'],values=[len(n.columns),len(d.columns)-len(n.columns)],hole=.65,color_discrete_sequence=inks))
    with b: st.dataframe(pd.DataFrame({'Type':d.dtypes.astype(str),'Unique':d.nunique(),'NA':d.isna().sum(),'NA %':100*d.isna().mean()}))
    with c:
        kind=select('Chart',['Histogram','Box','Scatter','Bar','Line','Donut'])
        x=select('X',list(d));y=select('Y',list(n)) if len(n.columns) else None
        g=select('Group',[None]+[k for k in d if d[k].nunique()<30])
        top=st.slider('Top N',3,60,15)
        v=d[d[x].isin(d[x].value_counts().head(top).index)] if d[x].nunique()>60 and x not in n else d
        if kind=='Histogram':fig=px.histogram(v,x=x,color=g)
        elif kind in ['Box','Scatter']:fig=(px.box if kind=='Box' else px.scatter)(v.head(5000),x=x,y=y,color=g)
        elif kind=='Donut':
            w=d[x].value_counts().head(top);fig=px.pie(names=w.index,values=w.values,hole=.6)
        else:
            keys=list(dict.fromkeys([x]+([g] if g else [])))
            w=v.groupby(keys)[y].mean().rename('Mean').reset_index().head(top*10 if g else top)
            fig=(px.line if kind=='Line' else px.bar)(w,x=x,y='Mean',color=g,barmode='group') if kind=='Bar' else px.line(w,x=x,y='Mean',color=g)
        chart(fig)
        st.caption(t('산점도와 상자 그림은 최대 5천 행 · 막대와 선은 평균|散点和箱线最多5000行，柱形和折线显示均值|Scatter and box up to 5k rows. Bars and lines show means.'))
    with h:
        if len(n.columns):chart(px.imshow(n.corr(),color_continuous_scale='RdBu',range_color=[-1,1]))

# 3. 전처리 옵션과 모델 설정
def prepare(d):
    if 'Returned' not in d:stop('홈에서 목표 변수 연결|请先在首页匹配退货字段|Map return field on Home')
    keys=['결측값|缺失值|Missing','이상치|异常值|Outliers','변환|转换|Convert','파생변수|衍生|Derived','인코딩|编码|Encoding','변수|变量|Fields','스케일|缩放|Scale','분할|划分|Split']
    tabs=st.tabs(list(map(t,keys)))
    with tabs[0]:
        missing=select('NA',['Median','Mean','Mode','Drop'])
        st.caption(t('범주는 최빈값 · 삭제는 학습 데이터만|类别用众数，删除只作用于训练集|Mode for categories. Removal only on training data.'))
        st.dataframe(d.isna().sum().rename('NA'))
    with tabs[1]:
        out=st.multiselect(t('이상치 검사|检查异常值|Inspect'),list(d.select_dtypes('number').columns))
        method=select('Method',['IQR','Percentile'])
        z=st.slider('IQR ×',1.,4.,1.5) if method=='IQR' else st.slider('Tail %',1,20,2)/100
        remove=select('Action',['Clipping','Row Removal'])=='Row Removal'
    with tabs[2]:
        convert=st.multiselect(t('숫자로 변환|转为数字|Parse numbers'),list(d.select_dtypes(exclude='number').columns))
        st.caption('1,200 → 1200 · 15% → 15')
        for k in convert:st.dataframe(pd.DataFrame({'Raw':d[k],'Numeric':numeric(d[k])}).head())
    derived=[k for k in d if k not in S.raw]
    with tabs[3]:
        st.caption('UnitPrice = price / quantity · Discount = 1 − UnitPrice / rrp')
        st.dataframe(d[derived].head(10))
    blocked=set(['returnQuantity','Returned','orderID','customerID','articleID','voucherID','orderDate']+list(S.mapping.values()))
    allowed=[k for k in d if (k not in blocked or k in ['price','rrp','quantity','deviceID','paymentMethod','productGroup','sizeCode','colorCode','voucherAmount']) and not re.search('return|review|refund|status|rating|반품|退货',k,re.I)]
    with tabs[5]:
        st.caption(t('Y = Returned · 구매 이후 정보 제외|Y = Returned，请排除售后信息|Y = Returned. Exclude post-sale data.'))
        cols=st.multiselect('X',allowed,[k for k in allowed if k in 'price quantity rrp voucherAmount productGroup deviceID paymentMethod sizeCode MultiSize BasketQty'.split()])
    with tabs[4]:
        cat=st.multiselect(t('범주형 변수|类别变量|Categories'),cols,[k for k in cols if k not in convert and (not pd.api.types.is_numeric_dtype(d[k]) or k in ['productGroup','deviceID','colorCode','sizeCode'])])
        enc=select('Encoding',['Dummy','One-Hot','Label'])
        st.caption('Dummy → drop first · One-Hot → all levels · Label → ordinal codes')
    with tabs[6]:scale=select('Numeric',['Standard','MinMax','None'])
    with tabs[7]:
        opts=['Time','Group / orderID','Random / stratified']
        mode=opts.index(select('Split',opts,0 if 'orderDate' in d else 1 if 'orderID' in d else 2))
        ratio=select('Train / Validation / Test',['70 / 15 / 15','60 / 20 / 20','80 / 10 / 10'])
        v=int(ratio.split('/')[1])/100
        seed=num('Seed',42)
    if st.button(t('전처리 실행|应用并划分|Prepare & split'),type='primary'):
        if not cols:stop('X 선택|请选择X|Select X')
        if not set(out)<=set(cols)-set(cat):stop('숫자 X만 선택|异常值仅可选数值X|Use numeric X for outliers')
        if mode<2 and ['orderDate','orderID'][mode] not in d:stop('필드 연결 필요|缺少划分字段|Missing split field')
        a,b,c=split(d[d.Returned.isin([0,1])],mode,v,v,seed)
        p=Prep(cols,cat,missing,out,method,z,enc,scale);p.method_remove=remove
        parts=[]
        for i,w in enumerate([a,b,c]):
            x=p.transform(w,i==0);y=w.loc[x.index,'Returned'].astype(int)
            if y.nunique()<2:stop('분할 변경|请更改划分方式，两类都需要样本|Both classes required per split')
            parts.append((x,y))
        S.parts=parts;S.prep=p;S.models={};S.seed=seed;S.pop('final',None)
        st.rerun()
    if 'parts' in S:
        x,y=S.parts[0]
        cards(*[(l,len(a)) for l,(a,b) in zip(['Train','Validation','Test'],S.parts)],('X',x.shape[1]))
        st.caption(t('마지막 실행 결과 · 설정 변경 후 다시 실행|上次应用结果，修改后请重新执行|Last applied settings. Apply again after edits.'))
        st.dataframe(d.loc[x.index[:6],S.prep.cols]);st.dataframe(x.head(6))
        if S.prep.out:st.dataframe(S.prep.audit)
        download(x.assign(Returned=y),'train.csv')

names=['Logistic Regression','Decision Tree','Random Forest','MLP']
def train():
    if 'parts' not in S:stop('전처리 먼저|先执行预处理|Prepare data first')
    seed=S.seed
    choose=st.multiselect(t('모델 선택|选择模型|Models'),names,names)
    with st.expander(t('모델 설정|模型参数|Parameters')):
        tabs=st.tabs(names)
        with tabs[0]:lr=LogisticRegression(C=num('C',1.,.01),max_iter=num('LR iterations',400,10,3000))
        with tabs[1]:dt=DecisionTreeClassifier(max_depth=num('Depth',6,1,50),criterion=select('Criterion',['gini','entropy']),min_samples_leaf=num('Min leaf',50,1),random_state=seed)
        with tabs[2]:rf=RandomForestClassifier(n_estimators=num('Trees',100,10,400),max_depth=num('Forest depth',16,1,50),min_samples_leaf=num('Forest leaf',12,1),random_state=seed,n_jobs=2)
        with tabs[3]:mlp=MLPClassifier(hidden_layer_sizes=tuple(map(int,select('Hidden',['32','64','64,32']).split(','))),activation=select('Activation',['relu','tanh']),learning_rate_init=num('Learning rate',.001,.0001,.1),max_iter=num('MLP iterations',80,5,400),early_stopping=True,random_state=seed)
    if st.button(t('선택 모델 학습|训练所选模型|Train selected'),type='primary'):
        (x,y),(b,z),_=S.parts
        S.pop('final',None)
        for n,m in zip(names,[lr,dt,rf,mlp]):
            if n in choose:
                with st.spinner(n),threadpool_limits(limits=1):
                    start=time.time();m.fit(x,y)
                    S.models[n]=(m,m.predict_proba(b)[:,1],time.time()-start)
    if st.button(t('모델 삭제|清除模型|Clear models')):
        S.models={};S.pop('final',None);st.rerun()
    for n,(m,p,sec) in S.models.items():
        st.write(f'✓ {n} · {sec:.2f}s');st.code(str(m))
        st.dataframe(pd.DataFrame([scores(S.parts[1][1],p,.5)]))

def compare():
    y=S.parts[1][1]
    k=st.slider('Validation · Cut-off',.01,.99,.50,.01)
    res=pd.DataFrame({n:scores(y,m[1],k) for n,m in S.models.items()}).T
    best=res[select('Rank by',['AUC','F1','Recall','Precision','Accuracy'])].idxmax()
    st.success('★ '+best)
    st.dataframe(res)
    chart(px.bar(res.T,barmode='group',color_discrete_sequence=colors),True)
    download(res.rename_axis('Model').reset_index(),'validation.csv')
    roc=go.Figure();cs=st.columns(2)
    for j,(n,(m,p,_)) in enumerate(S.models.items()):
        f,r,_=roc_curve(y,p);roc.add_scatter(x=f,y=r,name=n,mode='lines')
        with cs[j%2]:
            st.write(n)
            st.dataframe(pd.DataFrame(confusion_matrix(y,p>=k),columns=['Pred 0','Pred 1'],index=['True 0','True 1']))
    chart(roc.update_xaxes(title='FPR').update_yaxes(title='TPR'))
    n=select('Model',list(res.index),list(res.index).index(best))
    m,p,_=S.models[n]
    if hasattr(m,'feature_importances_'):
        w=pd.Series(m.feature_importances_,index=S.parts[0][0].columns).nlargest(15).sort_values()
        chart(px.bar(x=w.values,y=w.index,orientation='h',labels={'x':'Importance','y':'X'}))
    q=rankplot(y,p)
    chart(px.line(q,x='Top %',y=['Lift','Gain'],markers=True))
    if st.checkbox('Max F1 · validation'):
        k=max(np.arange(.01,1,.01),key=lambda a:f1_score(y,p>=a))
        st.write(f'Cut-off = {k:.2f}')
    if st.button(t('선택 확정 및 테스트|锁定并测试|Confirm & test'),type='primary'):
        S.final=(n,k)
    if 'final' in S:
        n,k=S.final;x,y=S.parts[2]
        st.write(f'Test · {n} · {k:.2f}')
        st.dataframe(pd.DataFrame([scores(y,S.models[n][0].predict_proba(x)[:,1],k)]))

# 4. 실제 주문과 비용을 연결하는 의사결정 도구
def risk(d):
    if 'final' not in S:stop('05에서 모델 확정|先在05确认模型|Confirm a model in 05')
    n,k=S.final
    st.write(f'{n} · Cut-off {k:.2f}')
    f=st.file_uploader(t('신규 주문 · 기본값은 테스트 데이터|上传新订单，默认展示测试集|New orders · default is test set'),type=['csv','txt','xlsx','xls'])
    if f:
        w=features(read(f),S.mapping)
        if set(S.prep.cols)-set(w):stop('Missing X · '+', '.join(sorted(set(S.prep.cols)-set(w))))
        x=S.prep.transform(w)
    else:
        x,_=S.parts[2];w=d.loc[x.index].copy()
    w=w.drop(columns=['Returned','returnQuantity'],errors='ignore')
    w['Risk']=S.models[n][0].predict_proba(x)[:,1]
    a,b=st.slider(t('위험 구간|风险分界|Risk bands'),0,100,(40,70))
    if a==b:stop('Low < High')
    w['Band']=np.select([w.Risk>=b/100,w.Risk>=a/100],['High','Mid'],'Low')
    cards(('Lines',len(w)),('High',(w.Band=='High').sum()),('Mean',f'{w.Risk.mean():.1%}'),('Σ p',round(w.Risk.sum())))
    st.caption(t('행별 가정 손실 = 처리비 + 판매액 × 손실률|假设每行退货损失 = 处理成本 + 明细金额 × 损失比例|Assumed loss per returned line = fee + line price × loss share'))
    fee=num('Fee',6.);share=st.slider('Loss %',0,100,20)
    w['ExpectedLoss']=w.Risk*(fee+w.get('price',0)*share/100)
    key=select('Rank',['Risk','ExpectedLoss']+(['price'] if 'price' in w else []))
    top=st.slider('Top %',1,100,10)
    sub=w.sort_values(key,ascending=False).head(max(1,round(len(w)*top/100)))
    st.dataframe(sub[['Risk','Band','ExpectedLoss']+[c for c in sub if c not in ['Risk','Band','ExpectedLoss']]])
    download(sub,'risk.csv')

def products(d):
    if 'Returned' not in d:stop('Returned 필수|需要退货字段|Map returns first')
    w=d[d.Returned.isin([0,1])].copy()
    if 'Discount' in w:w['Discount %']=pd.cut(w.Discount*100,[-np.inf,-.001,.001,10,20,30,50,100,np.inf]).astype(str)
    fields=[k for k in ['MultiSize','articleID','productGroup','Discount %','Coupon','paymentMethod','sizeCode','colorCode'] if k in w]
    if not fields:stop('01 변수 연결|请在01匹配商品字段|Map product fields on 01')
    col=select('Group by',fields)
    g=w.groupby(col,dropna=False).Returned.agg(['size','mean']).rename(columns={'mean':'Rate','size':'Lines'})
    minimum=num('Min lines',30,1)
    g=g[g.Lines>=minimum].sort_values('Rate',ascending=False)
    chart(px.bar(g.head(20).reset_index(),x=col,y='Rate',color='Rate',color_continuous_scale=['#83e3ee','#bc9aff','#fc91b9']).update_xaxes(type='category').update_yaxes(tickformat='.0%'))
    st.dataframe(g);download(g.reset_index(),'segments.csv')
    st.info(t('MultiSize 1 = 같은 주문·상품·색상에서 여러 사이즈. 사이즈 안내를 검토하세요. 인과관계는 확인되지 않았습니다.|MultiSize 1 为同单同款同色多尺码。可优先检查尺码说明，相关性不代表因果。|MultiSize 1: multiple sizes for one style and color in one order. Review sizing guidance. Associations are not causal.') if col=='MultiSize' else t('표본 수와 반품률을 함께 확인하세요.|结合样本量复核高退货率商品及说明。|Check sample size and review high-return listings.'))

def profit():
    st.caption(t('가정에 따른 월별 추정 · 반품 감소분은 판매 유지로 가정|月度情景假设，减少的退货均转化为保留销售|Monthly scenario. Avoided returns assumed to become retained sales.'))
    l,r=st.columns([1,1.55])
    with l:
        u=select('Currency',['€','₩','$'])
        count=num(t('월 판매 수량|月销售件数|Monthly units'),10000,1)
        price=num(t('평균 단가|平均售价|Unit price'),50.)
        margin=st.slider(t('매출총이익률 %|毛利率 %|Gross margin %'),0,100,30)
        now=st.slider(t('현재 반품률 %|当前件数退货率 %|Current return %'),0,100,20)
        target=st.slider(t('목표 반품률 %|目标件数退货率 %|Target return %'),0,100,17)
        cost=num(t('건당 물류비|每件物流费|Shipping per unit'),5.)+num(t('건당 처리비|每件处理费|Handling per unit'),2.)
        invest=num(t('월 투자비|月投入|Monthly investment'),1000.)
    delta=count*(now-target)/100
    unit=price*margin/100+cost
    gain=delta*unit-invest
    with r:
        cards(('Δ Units',f'{delta:,.0f}'),('Savings',f'{u}{delta*cost:,.0f}'))
        cards(('Month',f'{u}{gain:,.0f}'),('Year',f'{u}{gain*12:,.0f}'))
        if unit:st.write(f'Break-even · {int(np.ceil(invest/unit)):,} units')
        x=np.arange(101);fig=go.Figure(go.Scatter(x=x,y=count*(now-x)/100*unit-invest,line_color=colors[3],fill='tozeroy'))
        chart(fig.add_hline(y=0).add_vline(x=target,line_color=colors[0]).update_xaxes(title='Return %').update_yaxes(title='Δ '+u),True)
        st.caption(t('통화 기호만 변경 · 환산 없음|仅切换符号，不换汇|Display currency only, no conversion'))
    if st.button(t('시나리오 저장|保存方案|Save scenario')):
        S.scenario=(S.get('scenario',[])+[dict(Currency=u,Units=count,Price=price,Margin=margin,Before=now,After=target,Cost=cost,Investment=invest,Gain=gain)])[-3:]
    if S.get('scenario'):
        results=pd.DataFrame(S.scenario);st.dataframe(results);download(results,'scenarios.csv')

# 5. 사이드바와 접근 제어
pages=['홈 / 데이터 업로드|首页与上传|Home & upload','데이터 탐색|数据探索|Explore','데이터 전처리|数据预处理|Prepare','모델 학습|模型训练|Train','모델 성능 비교|模型性能比较|Compare','반품 위험 예측|退货风险预测|Risk forecast','상품별 반품 분석|商品退货分析|Product insights','수익성 시뮬레이션|盈利模拟|Profit simulator','이용 가이드|使用指南|Guide']
def main():
    st.set_page_config(page_title='ReturnWise',layout='wide')
    st.markdown("""<style>
    .stMain{color-scheme:light}.stApp{background:#f4f3fa;color:#202028}header[data-testid="stHeader"]{background:transparent}
    .block-container{max-width:1400px;padding:3.6rem 3%}
    [data-testid="stSidebar"]{background:#202026}
    [data-testid="stSidebar"] p,[data-testid="stSidebar"] h2{color:white}
    [data-testid="stSidebar"] button{background:#202026;border:none;justify-content:flex-start;padding:10px 16px}
    [data-testid="stSidebar"] button[kind=primary]{background:#fff381}
    [data-testid="stSidebar"] button[kind=primary] p{color:#19191c;font-weight:700}
    .tile,.hero{padding:20px;border-radius:22px;position:relative;overflow:hidden;margin:6px 0 12px}
    .tile:after{content:"✳";position:absolute;font-size:110px;right:-14px;bottom:-60px;opacity:.10}
    .tile strong{display:block;font-size:clamp(20px,2.3vw,42px);letter-spacing:-1px;overflow-wrap:anywhere}
    .tile small{font-weight:700;letter-spacing:1px}
    .hero{background:#232329;color:white;font-size:clamp(38px,5vw,82px);letter-spacing:-2px;font-weight:800;padding:32px}
    .hero p{letter-spacing:0;font-weight:400;color:#e4e1ed}
    .hero span{float:right;background:#fff381;border-radius:100%;color:#19191b;font-size:46px;padding:0 16px}
    .stButton button,.stDownloadButton button{border-radius:26px}
    .stMain button[kind=primary]{background:#202026;color:white;border:0}
    [data-testid="stPlotlyChart"]{border-radius:22px;overflow:hidden}
    </style>""",unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('## ↗ ReturnWise')
        S.lang=st.radio('Language',range(3),format_func=lambda i:['한국어','中文','EN'][i],horizontal=True,label_visibility='collapsed')
    if not S.get('login'):
        st.markdown('<div class="hero">ReturnWise <span>↗</span><p>Smarter returns. Better decisions.</p></div>',unsafe_allow_html=True)
        with st.form('loginbox',clear_on_submit=True):
            password=st.text_input(t('비밀번호|密码|Password'),type='password')
            if st.form_submit_button(t('로그인|登录|Sign in')):
                if password==os.getenv('RETURNWISE_PASSWORD','kmis'):
                    S.login=True;st.rerun()
                else:st.error(t('비밀번호 오류|密码错误|Wrong password'))
        return
    def go(i):S.page=i
    page=S.get('page',0)
    with st.sidebar:
        for i,a in enumerate(pages):
            if i in [0,3,5,8]:st.markdown('**'+{0:'DATA',3:'MODELS',5:'BUSINESS',8:'HELP'}[i]+'**')
            st.button(f'0{i+1}　{t(a)}',key='page'+str(i),on_click=go,args=(i,),type='primary' if i==page else 'secondary',use_container_width=True)
        st.markdown(f"**WORKSPACE**  \n{len(S.get('d',[])):,} rows · {len(S.get('models',{}))} / 4 models")
        if st.button(t('로그아웃|退出|Sign out')):
            S.clear();st.rerun()
    if page:st.title(f'0{page+1}　{t(pages[page])}')
    if page==0:return home()
    if page==7:return profit()
    if page==8:
        st.write(t('01 파일 업로드 → 03 전처리 실행 → 04 학습 → 05 검증 및 테스트 → 06 신규 주문 예측|01 上传后点击读取 → 03 应用并划分 → 04 训练 → 05 验证及测试 → 06 新订单预测|01 Open file → 03 Prepare → 04 Train → 05 Validate and test → 06 Score new orders'))
        st.info(t('CSV / Excel / TXT · 주문 항목당 한 행. 반품 수량 또는 0/1 결과가 필요합니다. 반품 후 정보는 X에서 제외하세요.|每行一条商品明细，按订单完整上传。需退货数量或0/1标签，排除所有售后字段。|One row per order line, keep complete orders. Supply return quantity or 0/1 outcome. Exclude post-sale fields.'))
        st.write(t('AUC는 위험 순위의 구분력, Recall은 실제 반품 중 탐지 비율입니다. Lift는 전체 대비 상위 그룹 반품률의 배수입니다.|AUC 衡量风险排序能力，Recall 是已退货明细中被识别的比例，Lift 为高风险组退货发生率与总体之比。|AUC measures ranking. Recall measures the share of returns detected. Lift compares top-group return frequency with the overall rate.'))
        st.code('Δ profit = avoided units × (unit price × gross margin + return cost) − investment')
        st.markdown('[Data Mining Cup 2016 · Fashion orders](https://www.kaggle.com/datasets/oscarm524/predicting-returns-of-discounted-articles-sales)')
        return
    if 'd' not in S:stop('01에서 파일을 불러오세요.|请先在01加载文件。|Open a file in 01.')
    if page in [4,5] and not S.models:stop('04 모델 학습 필요|请先在04训练|Train in 04 first')
    if page in [1,2,5,6]:[home,explore,prepare,None,None,risk,products][page](S.d)
    else:{3:train,4:compare}[page]()

if __name__=='__main__':
    try:main()
    except Exception as e:
        st.error(t('데이터 및 설정 확인|请检查字段和设置|Check data and settings')+' · '+str(e)[:240])
