from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from .legacy_xls import read_xls_dataframe

RAW = Path('data/raw')
CONV = Path('data/converted')
OUT = Path('artifacts')


def configure_paths(raw_dir: Path | str, converted_dir: Path | str, work_dir: Path | str) -> None:
    """Configure source and working directories for dataset construction."""
    global RAW, CONV, OUT
    RAW = Path(raw_dir)
    CONV = Path(converted_dir)
    OUT = Path(work_dir)
    OUT.mkdir(parents=True, exist_ok=True)

def read_any(name):
    p=RAW/name
    if p.suffix.lower()=='.xls':
        a=CONV/(p.stem+'.xlsx')
        if a.exists(): return pd.read_excel(a)
        return read_xls_dataframe(p)
    return pd.read_excel(p)

def norm_id(x):
    if pd.isna(x): return None
    s=str(x).strip(); return s[4:] if s.startswith('003-') else s

def yn(x):
    if pd.isna(x): return np.nan
    if isinstance(x,(bool,np.bool_)): return float(x)
    if isinstance(x,(int,float,np.integer,np.floating)) and x in (0,1): return float(x)
    s=str(x).strip().upper()
    if s in {'Y','YES','CÓ','CO','1','TRUE','T','X'}: return 1.
    if s in {'N','NO','KHÔNG','KHONG','0','FALSE','F'}: return 0.
    return np.nan

def loose_num(x):
    if pd.isna(x): return np.nan
    if isinstance(x,(int,float,np.integer,np.floating)) and not isinstance(x,bool): return float(x)
    m=re.search(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?',str(x).strip().replace(',','.'))
    return float(m.group()) if m else np.nan

def numericish(s, threshold=.70):
    if pd.api.types.is_numeric_dtype(s): return pd.to_numeric(s,errors='coerce').astype(float)
    z=s.map(yn)
    if z.notna().mean()>=threshold: return z.astype(float)
    z=pd.to_numeric(s,errors='coerce')
    if z.notna().mean()>=threshold: return z.astype(float)
    return None

def static_select(df,prefix,exclude=(),max_cat=20):
    out=pd.DataFrame({'pid':df.pid})
    for c in df.columns:
        if c in set(exclude)|{'pid','SUBJID','USUBJID','INITIAL'}: continue
        s=df[c]
        if pd.api.types.is_datetime64_any_dtype(s): continue
        if pd.api.types.is_numeric_dtype(s) or s.nunique(dropna=True)<=max_cat: out[prefix+c]=s
    return out

def prep_daily_numeric(df,idc,datec,prefix,exclude=(),rename=None,loose=()):
    x=df.copy(); x['pid']=x[idc].map(norm_id); x['date']=pd.to_datetime(x[datec],errors='coerce').dt.normalize()
    if rename: x=x.rename(columns=rename)
    out=pd.DataFrame({'pid':x.pid,'date':x.date})
    ex=set(exclude)|{idc,'pid',datec,'date','INITIAL','Sequence','GridSequence','STUDYID','EVENT','SITEID'}
    for c in x.columns:
        if c in ex: continue
        if c in loose: z=x[c].map(loose_num)
        else: z=numericish(x[c])
        if z is not None and z.notna().sum()>20: out[prefix+c]=z
    return out

def daily_last(df):
    # groupby.last returns last non-null for each column, suitable for repeated same-day measures
    return df.sort_values(['pid','date']).groupby(['pid','date'],as_index=False).last()

def build_grid(cohort, pre_dates):
    pieces=[]
    pre_min=pre_dates.groupby('pid')['date'].min().to_dict()
    for r in cohort.itertuples(index=False):
        en=pd.to_datetime(r.DRESEARCH,errors='coerce'); out=pd.to_datetime(r.DOUTH,errors='coerce')
        if pd.isna(en) or pd.isna(out) or out<=en: continue
        start=min(en,pre_min.get(r.pid,en)) if pd.notna(pre_min.get(r.pid,en)) else en
        # cap pre-history at 14 days before enrollment: no need to create months of empty calendar rows
        start=max(start,en-pd.Timedelta(days=14))
        dates=pd.date_range(start.normalize(),out.normalize(),freq='D')
        pieces.append(pd.DataFrame({'pid':r.pid,'date':dates,'enroll_date':en.normalize(),'discharge_date':out.normalize(),'year':int(r.year),'onset_date':pd.to_datetime(r.Ngay_khoi_phat,errors='coerce')}))
    return pd.concat(pieces,ignore_index=True)

def trajectory_features(grid, daily):
    cols=[c for c in daily.columns if c not in {'pid','date'}]
    z=grid[['pid','date']].merge(daily,on=['pid','date'],how='left')
    measured=z[cols].notna().astype(float)
    state=z.copy(); state[cols]=state.groupby('pid',sort=False)[cols].ffill()
    last=state[cols].add_suffix('__last')
    lag1=state.groupby('pid',sort=False)[cols].shift(1).add_suffix('__lag1')
    lag2=state.groupby('pid',sort=False)[cols].shift(2).add_suffix('__lag2')
    delta1=(state[cols]-state.groupby('pid',sort=False)[cols].shift(1)); delta1.columns=[c+'__delta1' for c in cols]
    slope2=(state[cols]-state.groupby('pid',sort=False)[cols].shift(2))/2.; slope2.columns=[c+'__slope2d' for c in cols]
    # rolling 3-day state window
    grp=state.groupby('pid',sort=False)[cols]
    rmean=grp.rolling(3,min_periods=1).mean().reset_index(level=0,drop=True); rmean.columns=[c+'__mean3d' for c in cols]
    rmin=grp.rolling(3,min_periods=1).min().reset_index(level=0,drop=True); rmin.columns=[c+'__min3d' for c in cols]
    rmax=grp.rolling(3,min_periods=1).max().reset_index(level=0,drop=True); rmax.columns=[c+'__max3d' for c in cols]
    rstd=grp.rolling(3,min_periods=2).std().reset_index(level=0,drop=True); rstd.columns=[c+'__std3d' for c in cols]
    # observation process
    m=measured.copy(); m.columns=['obs_'+c+'__measured_today' for c in cols]
    cnt=measured.groupby(z.pid,sort=False).cumsum(); cnt.columns=['obs_'+c+'__count' for c in cols]
    ds={}
    for c in cols:
        obsdate=z['date'].where(z[c].notna()).groupby(z.pid,sort=False).ffill()
        ds['obs_'+c+'__days_since_last']=(z['date']-obsdate).dt.days.astype(float)
    days=pd.DataFrame(ds,index=z.index)
    feat=pd.concat([z[['pid','date']],last,lag1,lag2,delta1,slope2,rmean,rmin,rmax,rstd,m,cnt,days],axis=1)
    return feat, cols

def tx_daily(rxs):
    frames=[]
    for d in rxs:
        x=d.copy(); x['pid']=x['SUBJID'].map(norm_id); x['date']=pd.to_datetime(x['Ngày'],errors='coerce').dt.normalize()
        ren={}
        for a,b in [('Liều Albumin','Liều albumin'),('Liều alb','Liều albumin'),('Kết tủa','Kết tủa lạnh'),('Ten KS','Tên KS')]:
            if a in x.columns and b not in x.columns: ren[a]=b
        frames.append(x.rename(columns=ren))
    x=pd.concat(frames,ignore_index=True,sort=False)
    out=pd.DataFrame({'pid':x.pid,'date':x.date})
    rs=x['Hô hấp'].astype(str).str.strip().replace({'Oxy mui':'Oxy mũi'})
    for cat in ['Oxy mũi','Oxy mask','HFNC','NIV','NKQ']: out['tx_resp_'+cat]=(rs==cat).astype(float)
    out['tx_resp_level']=rs.map({'Không':0,'Oxy mũi':1,'Oxy mask':1,'HFNC':2,'NIV':3,'NKQ':4}).astype(float)
    core=['Lợi tiểu','Sốc','Sốc SXHD','XH','Sốc tim','Sốc NT','Vận mạch','DOPAMIN','DOBUTAMIN','NORADRENALIN','ADRENALIN','Kháng sinh','METRONIDAZOLE','RIFAXIMIN','PPI','ALBUMIN','CRRT','TPE','NAC','Chống co giật','Truyền máu']
    for c in core:
        if c in x:
            q=numericish(x[c]);
            if q is not None: out['tx_'+c]=q
    doses=['Liều Dopamin','Liều Dobu','Liều Nor','Liều Adre','Liều albumin','BLOODFLOW','SUBTITUATE','DIALYSATE','UF','Liều TPE','Liều NAC','HCL','Huyết tương','Kết tủa lạnh','Tiểu cầu']
    for c in doses:
        if c in x:
            q=x[c].map(loose_num)
            if q.notna().sum()>5: out['tx_'+c]=q
    return out.sort_values(['pid','date']).groupby(['pid','date'],as_index=False).max()

def treatment_features(grid,daily):
    cols=[c for c in daily.columns if c not in {'pid','date'}]
    z=grid[['pid','date']].merge(daily,on=['pid','date'],how='left')
    # unrecorded treatment on a recorded treatment day is not necessarily zero, so retain missingness;
    # explicit binary flags are already 0/1 in the raw rows. For daily state, forward-fill only the support level; other treatments are event/actions.
    cur=z[cols].copy()
    feat=[z[['pid','date']]]
    feat.append(cur.add_suffix('__today'))
    feat.append(cur.groupby(z.pid,sort=False).shift(1).add_suffix('__lag1'))
    active=(cur.fillna(0)>0).astype(float)
    cnt=active.groupby(z.pid,sort=False).cumsum(); cnt.columns=[c+'__cum_active_days' for c in cols]; feat.append(cnt)
    ds={}
    for c in cols:
        ad=z['date'].where(cur[c].fillna(0)>0).groupby(z.pid,sort=False).ffill()
        ds[c+'__days_since_active']=(z['date']-ad).dt.days.astype(float)
    feat.append(pd.DataFrame(ds,index=z.index))
    return pd.concat(feat,axis=1),cols

def build_dataset(raw_dir: Path | str = 'data/raw', converted_dir: Path | str = 'data/converted', work_dir: Path | str = 'artifacts'):
    """Build the leakage-controlled patient-day landmark dataset and feature manifest."""
    configure_paths(raw_dir, converted_dir, work_dir)
    hc=read_any('Hanh chinh.xlsx'); bs=read_any('Bẹnh su.xlsx'); tc=read_any('Tien can.xls'); ls0=read_any('Lam sang luc vào NC.xls')
    clin=read_any('Dien tien LS 10N dau.xls'); pre=read_any('CLS trước NV.xls')
    labs=[read_any(x) for x in ['CLS 10N dau cua benh.xls','CLS N11-N20.xls','CLS từ N21.xls']]
    rxs=[read_any(x) for x in ['Rx 10N dau.xls','Rx N11-20.xls','Rx từ N21.xls']]
    summary=read_any('Tóm tắt XV.xls')
    # Normalize a few legacy-XLS columns for consistent typing/header behavior.
    for _c in ['PULSE','DBP']:
        if _c in ls0.columns: ls0[_c]=pd.to_numeric(ls0[_c],errors='coerce')
    if 'Chay mau mieng' in ls0.columns and 'Chay mau mieng ' not in ls0.columns:
        ls0=ls0.rename(columns={'Chay mau mieng':'Chay mau mieng '})
    for d,idc in [(hc,'USUBJID'),(bs,'USUBJID'),(tc,'SUBJID'),(ls0,'SUBJID'),(clin,'SUBJID'),(summary,'SUBJID'),(pre,'USUBJID')]: d['pid']=d[idc].map(norm_id)
    for d in labs+rxs: d['pid']=d['SUBJID'].map(norm_id)

    cohort=hc[['pid','Tuổi','SEX','Ngay NV','Ngay khoi phat','DRESEARCH','DOUTH','Khoa NV','Ngay benh NV','Ngay vao NC']].copy()
    cohort=cohort.rename(columns={'Ngay khoi phat':'Ngay_khoi_phat'})
    cohort['year']=pd.to_datetime(cohort['Ngay NV']).dt.year
    cohort=cohort[cohort.pid.isin(set(summary.pid))].drop_duplicates('pid')

    # Static
    static=pd.DataFrame({'pid':hc.pid,'hc_age':pd.to_numeric(hc['Tuổi'],errors='coerce'),'hc_sex':hc['SEX'].astype(object),
                         'hc_illness_day_enroll':pd.to_numeric(hc['Ngay vao NC'],errors='coerce'),'hc_illness_day_admit':pd.to_numeric(hc['Ngay benh NV'],errors='coerce'),
                         'hc_days_admit_to_enroll':(pd.to_datetime(hc.DRESEARCH)-pd.to_datetime(hc['Ngay NV'])).dt.days,'hc_admit_unit':hc['Khoa NV'].astype(object)})
    static=static.merge(static_select(tc,'hx_',{'Benh nen lam sach','OTHTREAT','Lý do sảy thai'}),on='pid',how='left')
    static=static.merge(static_select(bs,'hist_',{'Vị trí đau bụng','Chảy máu VT khác','Triệu chứng khác','Ngày NV tuyen truoc','Ngay NV','Chẩn đoán tuyến trước','POLYNAME','OTHORGAN','LD khác','Tên kháng sinh','OTHDRUG','Sốc kéo dài','HEMORRHAGE','Tái sốc','Tổn thương tạng','Loại tạng'}),on='pid',how='left')
    static=static.merge(static_select(ls0,'base_',{'DTC','DTCH','Vi tri bam mau','Chay mau vi tri khac','ENLARGELIVERSPEC','ENLARGESPLEENSPEC','Triệu  chứng khác'}),on='pid',how='left').drop_duplicates('pid')

    # Clinical
    clin_daily=prep_daily_numeric(clin,'SUBJID','Ngày khám','clin_',exclude={'Vị trí','OTHSYMP'})
    if {'clin_SBP','clin_DBP'}.issubset(clin_daily.columns):
        clin_daily['clin_MAP']=(clin_daily['clin_SBP']+2*clin_daily['clin_DBP'])/3.; clin_daily['clin_PP']=clin_daily['clin_SBP']-clin_daily['clin_DBP']
    clin_daily=daily_last(clin_daily)

    # Labs including pre-admission
    lab_parts=[]
    for d in labs:
        if 'LACTATEDM' in d.columns and 'LACTATEDMTM' not in d.columns: d=d.rename(columns={'LACTATEDM':'LACTATEDMTM'})
        lab_parts.append(prep_daily_numeric(d,'SUBJID','DTC','lab_',loose={'TROPONIN'}))
    pre2=pre.rename(columns={'INR':'TQINR','PH':'PHDM','PO2':'PO2DM','PCO2':'PCO2DM','HCO3':'HCO3DM'})
    pre_daily=prep_daily_numeric(pre2,'USUBJID','DTC','lab_',loose={'TROPONIN'})
    lab_daily=daily_last(pd.concat([pre_daily]+lab_parts,ignore_index=True,sort=False))

    # Tx
    txd=tx_daily(rxs)

    # Full calendar grid + feature trajectories
    pre_dates=pre_daily[['pid','date']].dropna()
    grid=build_grid(cohort,pre_dates)
    cfeat,cbase=trajectory_features(grid,clin_daily)
    lfeat,lbase=trajectory_features(grid,lab_daily)
    tfeat,tbase=treatment_features(grid,txd)
    daily_feat=grid.merge(cfeat,on=['pid','date'],how='left').merge(lfeat,on=['pid','date'],how='left').merge(tfeat,on=['pid','date'],how='left')
    daily_feat=daily_feat.merge(static,on='pid',how='left')
    daily_feat['time_illness_day_pred']=(daily_feat['date']+pd.Timedelta(days=1)-daily_feat['onset_date']).dt.days+1
    daily_feat['time_days_since_enroll']=(daily_feat['date']-daily_feat['enroll_date']).dt.days+1
    # Only prediction cutoffs from enrollment through day before discharge. prediction_date=cutoff+1.
    data=daily_feat[(daily_feat.date>=daily_feat.enroll_date)&(daily_feat.date<daily_feat.discharge_date)].copy()
    data=data.rename(columns={'date':'cutoff_date'}); data['prediction_date']=data.cutoff_date+pd.Timedelta(days=1)

    # Outcomes
    event_specs={'bleeding':('Xuất huyết nặng','Ngày XH  nặng'),'liver':('Gan nặng','Ngày gan nặng'),'aki':('Tổn thương thận cấp','Ngày bắt đầu Suy thận'),
                 'cardiac':('Tổn thương tim','Ngày tổn thương tim'),'neuro':('Thể não','Ngày thể não'),'resp':('Suy hô hấp','Ngày suy hô hấp')}
    s=summary.set_index('pid'); evt={}; unk={}; RESP_MISSING_AS_NEGATIVE=[]
    for pid,r in s.iterrows():
        evt[pid]={}; unk[pid]={}
        for k,(fc,dc) in event_specs.items():
            f=yn(r.get(fc));
            # The respiratory-failure flag was confirmed to be a complete binary field
            # (1023 positive / 761 negative = 1784 records), so this branch should never
            # fire. It is kept as an explicit, auditable default rather than an implicit
            # one: if a future extract does contain missing values, treating them as
            # negative would silently mislabel the most frequent component of the
            # composite endpoint.
            if k=='resp' and pd.isna(f):
                RESP_MISSING_AS_NEGATIVE.append(pid)
                f=0.
            dt=pd.to_datetime(r.get(dc),errors='coerce')
            evt[pid][k]=dt.normalize() if f==1 and pd.notna(dt) else pd.NaT; unk[pid][k]=bool(f==1 and pd.isna(dt))
    cr=clin.copy(); cr['pid']=cr.SUBJID.map(norm_id); cr['date']=pd.to_datetime(cr['Ngày khám'],errors='coerce').dt.normalize(); cr['ry']=cr['Suy hô hấp'].map(yn)
    first_ry=cr[cr.ry==1].groupby('pid').date.min().to_dict()

    labels=[]
    for r in data[['pid','prediction_date','discharge_date','year']].itertuples(index=False):
        d=r.prediction_date; rec={'pid':r.pid,'prediction_date':d,'valid_24':1,'valid_48':int(r.discharge_date>=d+pd.Timedelta(days=1))}; y24=[];y48=[];amb=False
        for k in event_specs:
            dt=evt.get(r.pid,{}).get(k,pd.NaT); valid=not unk.get(r.pid,{}).get(k,False); risk=not(pd.notna(dt) and dt<d)
            if k=='resp':
                fd=first_ry.get(r.pid,pd.NaT)
                if pd.notna(fd) and pd.notna(dt) and fd<dt and fd<d<=dt: valid=False
            rec['risk_'+k]=int(risk); rec['valid_'+k]=int(valid and risk)
            rec['y24_'+k]=int(valid and risk and pd.notna(dt) and dt==d)
            rec['y48_'+k]=int(valid and risk and pd.notna(dt) and d<=dt<=d+pd.Timedelta(days=1))
            if risk and not valid: amb=True
            y24.append(rec['y24_'+k]);y48.append(rec['y48_'+k])
        rec['y24_any']=int(any(y24)); rec['y48_any']=int(any(y48)); rec['valid_primary']=int(not amb); labels.append(rec)
    labdf=pd.DataFrame(labels)
    data=data.merge(labdf,on=['pid','prediction_date'],how='inner')
    # Calendar year is retained only as metadata. It is not used for splitting or prediction.

    idmeta={'pid','prediction_date','cutoff_date','year','enroll_date','discharge_date','onset_date'}
    target_starts=('y24_','y48_','risk_','valid_')
    featcols=[c for c in data.columns if c not in idmeta and not c.startswith(target_starts)]
    static_cols=[c for c in featcols if c.startswith(('hc_','hx_','hist_','base_'))]
    care_kw=['hc_admit_unit','hist_Rx','hist_Truyền','hist_Kháng sinh','hist_vận mạch','hist_Dịch','hist_Tổng thời gian truyền dịch','hist_Lý do truyền dịch','base_OXYTREAT','base_Vận mạch','base_Tên vận mạch','base_Liều vận mạch','base_CATHETER','base_An thần','base_Dãn cơ']
    static_care=[c for c in static_cols if any(k in c for k in care_kw)]; static_bio=[c for c in static_cols if c not in static_care]
    dynval=[c for c in featcols if c.startswith(('clin_','lab_')) and not c.startswith('obs_')]
    obs=[c for c in featcols if c.startswith('obs_')]
    tx=[c for c in featcols if c.startswith('tx_')]
    timecols=[c for c in featcols if c.startswith('time_')]
    # NOTE ON GROUP SEMANTICS (both manuscripts must describe these exactly):
    #  * `static_care` is ADMISSION-TIME care/triage context (admitting unit, referral
    #    treatment, baseline support), not in-admission treatment. It is therefore not
    #    part of R0 even though R0 is a "static" representation, and the Full-minus-
    #    Dynamic increment mixes it with `treatment_process`. Scripts 03/09 provide the
    #    two separate arms needed to attribute that increment.
    #  * `treatment_process` includes `*__today`, i.e. treatment recorded on the cutoff
    #    day itself. That is available at the cutoff, but at calendar-day resolution it
    #    is a residual channel by which same-day escalation can anticipate an event
    #    documented the next day. `lgb_full_lagged_care_only` drops these columns.
    #  * `timecols` (time_illness_day_pred, time_days_since_enroll) are packed into
    #    `dynamic_values`, but the R1/R2/Compact builders select on the `__last`,
    #    `__delta1` and `__slope2d` suffixes and therefore EXCLUDE them. R3/R4/R5
    #    include them. Any Compact-versus-Full comparison consequently differs by these
    #    two time-index features as well as by the rolling summaries.
    manifest={'static_bio':static_bio,'static_care':static_care,'dynamic_values':dynval+timecols,'observation_process':obs,'treatment_process':tx,'time_index':timecols,'primary_events':list(event_specs)}

    try:
        data.to_parquet(OUT/'landmark_dataset.parquet',index=False); ds='landmark_dataset.parquet'
    except Exception:
        data.to_pickle(OUT/'landmark_dataset.pkl'); ds='landmark_dataset.pkl'
    (OUT/'feature_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    audit={'n_patients':int(data.pid.nunique()),'n_landmarks':int(len(data)),'respiratory_binary_user_confirmed':{'positive':1023,'negative':761},
           'respiratory_flag_missing_defaulted_negative':len(RESP_MISSING_AS_NEGATIVE),
           'known_event_dates':{k:int(sum(pd.notna(evt[p][k]) for p in evt)) for k in event_specs},'unknown_positive_event_dates':{k:int(sum(unk[p][k] for p in unk)) for k in event_specs},
           'primary_48h':{},'event_48h_positive_rows':{},'dataset_path':ds}
    _m=(data.valid_primary==1)&(data.valid_48==1)
    audit['primary_48h']={'rows':int(_m.sum()),'positive':int(data.loc[_m,'y48_any'].sum()),'eligible_patients':int(data.loc[_m,'pid'].nunique()),'positive_patients':int(data.loc[_m].groupby('pid')['y48_any'].max().sum())}
    # Report both eligibility filters explicitly. Each removes landmarks using
    # information that is not available at the cutoff, so their magnitude belongs in
    # the manuscript flow diagram rather than in a code comment: valid_primary==0 is an
    # outcome-dependent exclusion (component flagged positive with a missing date, which
    # removes every landmark of that patient), and valid_48==0 removes the last two
    # cutoffs before discharge or death because their 48-hour window is not fully
    # observed.
    _p=(data.valid_primary==1)
    audit['landmark_attrition']={
        'constructed_rows':int(len(data)),'constructed_patients':int(data.pid.nunique()),
        'dropped_undated_component_event':{'rows':int((~_p).sum()),'patients':int(data.loc[~_p,'pid'].nunique()),'positive':int(data.loc[~_p,'y48_any'].sum())},
        'dropped_incomplete_48h_window':{'rows':int((_p&(data.valid_48!=1)).sum()),'patients':int(data.loc[_p&(data.valid_48!=1),'pid'].nunique()),'positive':int(data.loc[_p&(data.valid_48!=1),'y48_any'].sum())},
    }
    for k in event_specs:
        m=(data['valid_'+k]==1)&(data.valid_48==1); audit['event_48h_positive_rows'][k]={'rows':int(m.sum()),'positive':int(data.loc[m,'y48_'+k].sum())}
    (OUT/'dataset_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))

if __name__ == '__main__':
    build_dataset()
