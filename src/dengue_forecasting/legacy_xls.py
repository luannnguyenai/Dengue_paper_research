from __future__ import annotations
import struct, math, unicodedata, re
from pathlib import Path
from dataclasses import dataclass
import pandas as pd
import numpy as np

FREESECT=0xFFFFFFFF
ENDOFCHAIN=0xFFFFFFFE
FATSECT=0xFFFFFFFD
DIFSECT=0xFFFFFFFC
NOSTREAM=0xFFFFFFFF

@dataclass
class DirEntry:
    name:str; obj_type:int; start:int; size:int; child:int; left:int; right:int

class CompoundFile:
    def __init__(self,path):
        self.path=Path(path); self.data=self.path.read_bytes()
        h=self.data[:512]
        if h[:8]!=bytes.fromhex('D0CF11E0A1B11AE1'):
            raise ValueError('Not an OLE Compound File')
        self.major=struct.unpack_from('<H',h,26)[0]
        self.sector_size=1<<struct.unpack_from('<H',h,30)[0]
        self.mini_sector_size=1<<struct.unpack_from('<H',h,32)[0]
        self.num_fat=struct.unpack_from('<I',h,44)[0]
        self.first_dir=struct.unpack_from('<I',h,48)[0]
        self.mini_cutoff=struct.unpack_from('<I',h,56)[0]
        self.first_minifat=struct.unpack_from('<I',h,60)[0]
        self.num_minifat=struct.unpack_from('<I',h,64)[0]
        self.first_difat=struct.unpack_from('<I',h,68)[0]
        self.num_difat=struct.unpack_from('<I',h,72)[0]
        difat=list(struct.unpack_from('<109I',h,76))
        difat=[x for x in difat if x not in (FREESECT,ENDOFCHAIN)]
        sec=self.first_difat
        for _ in range(self.num_difat):
            if sec in (FREESECT,ENDOFCHAIN): break
            b=self._sector(sec); n=self.sector_size//4-1
            vals=list(struct.unpack_from('<%dI'%n,b,0)); difat.extend(x for x in vals if x!=FREESECT)
            sec=struct.unpack_from('<I',b,n*4)[0]
        self.fat=[]
        for s in difat[:self.num_fat]:
            self.fat.extend(struct.unpack('<%dI'%(self.sector_size//4),self._sector(s)))
        dbytes=self._read_chain(self.first_dir)
        self.entries=[]
        for off in range(0,len(dbytes),128):
            e=dbytes[off:off+128]
            if len(e)<128: break
            nlen=struct.unpack_from('<H',e,64)[0]
            if nlen>=2:
                name=e[:nlen-2].decode('utf-16le','replace')
            else: name=''
            obj=e[66]
            left,right,child=struct.unpack_from('<III',e,68)
            start=struct.unpack_from('<I',e,116)[0]
            size=struct.unpack_from('<Q',e,120)[0]
            if self.major==3: size &= 0xFFFFFFFF
            self.entries.append(DirEntry(name,obj,start,size,child,left,right))
        self.root=next((e for e in self.entries if e.obj_type==5),None)
        self.minifat=[]
        if self.num_minifat and self.first_minifat not in (FREESECT,ENDOFCHAIN):
            mb=self._read_chain(self.first_minifat, max_sectors=self.num_minifat)
            if mb: self.minifat=list(struct.unpack('<%dI'%(len(mb)//4),mb[:len(mb)//4*4]))
        self.mini_stream=self._read_chain(self.root.start)[:self.root.size] if self.root and self.root.start not in (FREESECT,ENDOFCHAIN) else b''
    def _sector(self,n):
        off=(n+1)*self.sector_size
        return self.data[off:off+self.sector_size]
    def _read_chain(self,start,max_sectors=None):
        if start in (FREESECT,ENDOFCHAIN): return b''
        out=[]; s=start; seen=set(); n=0
        while s not in (FREESECT,ENDOFCHAIN) and s < len(self.fat) and s not in seen:
            seen.add(s); out.append(self._sector(s)); n+=1
            if max_sectors and n>=max_sectors: break
            s=self.fat[s]
        return b''.join(out)
    def _read_mini(self,start,size):
        out=[]; s=start; seen=set()
        while s not in (FREESECT,ENDOFCHAIN) and s < len(self.minifat) and s not in seen and len(out)*self.mini_sector_size<size:
            seen.add(s); off=s*self.mini_sector_size; out.append(self.mini_stream[off:off+self.mini_sector_size]); s=self.minifat[s]
        return b''.join(out)[:size]
    def open_stream(self,name):
        low=name.lower()
        e=next((x for x in self.entries if x.obj_type==2 and x.name.lower()==low),None)
        if e is None: raise KeyError(name)
        if e.size < self.mini_cutoff and self.minifat:
            return self._read_mini(e.start,e.size)
        return self._read_chain(e.start)[:e.size]
    def stream_names(self): return [e.name for e in self.entries if e.obj_type==2]

class SegReader:
    def __init__(self,segments): self.segs=[memoryview(x) for x in segments]; self.i=0; self.p=0
    def _advance(self):
        while self.i < len(self.segs) and self.p>=len(self.segs[self.i]): self.i+=1; self.p=0
        return self.i<len(self.segs)
    def read(self,n):
        out=bytearray()
        while n>0:
            if not self._advance(): raise EOFError
            a=min(n,len(self.segs[self.i])-self.p); out.extend(self.segs[self.i][self.p:self.p+a]); self.p+=a; n-=a
        return bytes(out)
    def read_u8(self): return self.read(1)[0]
    def read_u16(self): return struct.unpack('<H',self.read(2))[0]
    def read_u32(self): return struct.unpack('<I',self.read(4))[0]
    def read_chars(self,cch,is16):
        parts=[]; rem=cch; cur16=is16
        while rem>0:
            if not self._advance(): raise EOFError
            avail=len(self.segs[self.i])-self.p; unit=2 if cur16 else 1
            nch=min(rem,avail//unit)
            if nch:
                b=bytes(self.segs[self.i][self.p:self.p+nch*unit]); self.p+=nch*unit
                parts.append(b.decode('utf-16le' if cur16 else 'latin1','replace')); rem-=nch
            if rem>0:
                # BIFF CONTINUE while inside character data begins with a new option byte.
                if not self._advance(): raise EOFError
                opt=self.read_u8(); cur16=bool(opt&1)
        return ''.join(parts)

def _records(buf,start=0):
    p=start; n=len(buf)
    while p+4<=n:
        rid,ln=struct.unpack_from('<HH',buf,p); q=p+4; payload=buf[q:q+ln]
        if q+ln>n: break
        yield p,rid,payload
        p=q+ln

def _parse_short_unicode(payload,off):
    if off>=len(payload): return ''
    cch=payload[off]; off+=1
    if off>=len(payload): return ''
    flags=payload[off]; off+=1; hi=flags&1
    b=payload[off:off+cch*(2 if hi else 1)]
    return b.decode('utf-16le' if hi else 'latin1','replace')

def parse_sst(segments):
    r=SegReader(segments)
    total=r.read_u32(); unique=r.read_u32(); out=[]
    for _ in range(unique):
        try:
            cch=r.read_u16(); flags=r.read_u8(); hi=bool(flags&1); rich=bool(flags&8); ext=bool(flags&4)
            crun=r.read_u16() if rich else 0; cbext=r.read_u32() if ext else 0
            s=r.read_chars(cch,hi)
            if crun: r.read(crun*4)
            if cbext: r.read(cbext)
            out.append(s)
        except Exception:
            out.append('')
            break
    if len(out)<unique: out.extend(['']*(unique-len(out)))
    return out

def rk_value(rk):
    mult=bool(rk&1); isint=bool(rk&2)
    if isint:
        # signed 32 then arithmetic shift
        v=struct.unpack('<i',struct.pack('<I',rk))[0]>>2
        v=float(v)
    else:
        raw=rk & 0xFFFFFFFC
        v=struct.unpack('<d',struct.pack('<II',0,raw))[0]
    return v/100.0 if mult else v

def _norm_name(s):
    return unicodedata.normalize('NFC',s).strip()

class LegacyXLS:
    def __init__(self,path):
        self.path=Path(path); cf=CompoundFile(path)
        names=cf.stream_names(); wbname='Workbook' if 'Workbook' in names else ('Book' if 'Book' in names else None)
        if wbname is None: raise ValueError('Workbook stream not found: '+repr(names))
        self.buf=cf.open_stream(wbname); self.sst=[]; self.sheets=[]; self.datemode=0
        recs=list(_records(self.buf,0)); i=0
        while i<len(recs):
            pos,rid,p=recs[i]
            if rid==0x0022 and len(p)>=2: self.datemode=struct.unpack_from('<H',p,0)[0]
            elif rid==0x0085 and len(p)>=8:
                off=struct.unpack_from('<I',p,0)[0]; vis=p[4]; typ=p[5]; name=_parse_short_unicode(p,6)
                self.sheets.append((name,off,vis,typ))
            elif rid==0x00FC:
                seg=[p]; j=i+1
                while j<len(recs) and recs[j][1]==0x003C:
                    seg.append(recs[j][2]); j+=1
                self.sst=parse_sst(seg); i=j-1
            i+=1
    def sheet_names(self): return [x[0] for x in self.sheets]
    def read_sheet(self,index=0):
        name,off,vis,typ=self.sheets[index]
        cells={}; maxr=-1; maxc=-1; pending_formula=None
        for pos,rid,p in _records(self.buf,off):
            if rid==0x000A: break
            try:
                if rid==0x00FD and len(p)>=10: # LABELSST
                    r,c,xf=struct.unpack_from('<HHH',p,0); si=struct.unpack_from('<I',p,6)[0]; v=self.sst[si] if si<len(self.sst) else ''
                    cells[(r,c)]=v
                elif rid==0x0203 and len(p)>=14: # NUMBER
                    r,c,xf=struct.unpack_from('<HHH',p,0); cells[(r,c)]=struct.unpack_from('<d',p,6)[0]
                elif rid==0x027E and len(p)>=10: # RK
                    r,c,xf=struct.unpack_from('<HHH',p,0); cells[(r,c)]=rk_value(struct.unpack_from('<I',p,6)[0])
                elif rid==0x00BD and len(p)>=6: # MULRK
                    r,fc=struct.unpack_from('<HH',p,0); lc=struct.unpack_from('<H',p,len(p)-2)[0]
                    q=4
                    for c in range(fc,lc+1):
                        if q+6>len(p)-2: break
                        xf=struct.unpack_from('<H',p,q)[0]; rk=struct.unpack_from('<I',p,q+2)[0]; q+=6; cells[(r,c)]=rk_value(rk)
                elif rid==0x0205 and len(p)>=8: # BOOLERR
                    r,c,xf=struct.unpack_from('<HHH',p,0); val=p[6]; iserr=p[7]; cells[(r,c)]=np.nan if iserr else bool(val)
                elif rid==0x0204 and len(p)>=8: # LABEL (older inline)
                    r,c,xf=struct.unpack_from('<HHH',p,0); ln=struct.unpack_from('<H',p,6)[0]; b=p[8:8+ln]; cells[(r,c)]=b.decode('latin1','replace')
                elif rid==0x0006 and len(p)>=14: # FORMULA cached result
                    r,c,xf=struct.unpack_from('<HHH',p,0); res=p[6:14]
                    if res[:2]==b'\xff\xff':
                        typv=res[2]
                        if typv==1: cells[(r,c)]=bool(res[3])
                        elif typv==3: cells[(r,c)]=''
                        else: pending_formula=(r,c)
                    else: cells[(r,c)]=struct.unpack('<d',res)[0]
                elif rid==0x0207 and pending_formula is not None: # STRING after formula
                    # XLUnicodeString: cch(2), flags(1), chars
                    if len(p)>=3:
                        cch=struct.unpack_from('<H',p,0)[0]; flags=p[2]; hi=flags&1; b=p[3:3+cch*(2 if hi else 1)]
                        cells[pending_formula]=b.decode('utf-16le' if hi else 'latin1','replace')
                    pending_formula=None
            except Exception:
                continue
        if cells:
            maxr=max(r for r,c in cells); maxc=max(c for r,c in cells)
        arr=[[None]*(maxc+1) for _ in range(maxr+1)]
        for (r,c),v in cells.items(): arr[r][c]=v
        return name,arr

def _dedupe_headers(headers):
    seen={}; out=[]
    for i,h in enumerate(headers):
        h='' if h is None else str(h).strip()
        if h=='': h=f'Unnamed: {i}'
        if h not in seen: seen[h]=0; out.append(h)
        else:
            seen[h]+=1; out.append(f'{h}.{seen[h]}')
    return out

def read_xls_dataframe(path, sheet_index=0):
    wb=LegacyXLS(path); name,arr=wb.read_sheet(sheet_index)
    if not arr: return pd.DataFrame()
    # mimic pandas.read_excel(header=0), drop completely empty trailing rows/cols
    headers=_dedupe_headers(arr[0])
    rows=arr[1:]
    df=pd.DataFrame(rows,columns=headers)
    # drop columns/rows that are entirely empty; keep internal empty columns if named
    df=df.dropna(how='all')
    # Excel serial -> datetime only for date-like headers and values in plausible serial range
    for c in df.columns:
        cn=unicodedata.normalize('NFD',str(c)).encode('ascii','ignore').decode().lower()
        date_like=(c in {'DTC','DRESEARCH','DOUTH'}) or ('ngay' in cn and 'ngay benh' not in cn and 'ngay vao nc' not in cn)
        if date_like:
            vals=pd.to_numeric(df[c],errors='coerce'); plausible=vals.between(20000,60000)
            if plausible.sum()>=max(1,int(0.5*vals.notna().sum())):
                origin=pd.Timestamp('1904-01-01') if wb.datemode==1 else pd.Timestamp('1899-12-30')
                conv=origin+pd.to_timedelta(vals,unit='D')
                # preserve nonnumeric text as-is only if exists; otherwise datetime column
                if vals.notna().sum()==df[c].notna().sum(): df[c]=conv
                else:
                    z=df[c].copy(); z.loc[vals.notna()]=conv.loc[vals.notna()]; df[c]=z
    return df

if __name__=='__main__':
    import sys
    for p in sys.argv[1:]:
        d=read_xls_dataframe(p); print(p,d.shape); print(list(d.columns[:20])); print(d.head(2).to_string())
