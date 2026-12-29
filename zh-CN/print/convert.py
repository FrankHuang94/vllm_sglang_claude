#!/usr/bin/env python3
"""Markdown (via pandoc JSON) -> Typst, for the Chinese print edition."""
import json, re, subprocess, sys, unicodedata, os
SRC=sys.argv[1]; OUT=sys.argv[2]
W=467/8.6            # text width in em at table size
def dw(s):
    r=0;p=None
    for c in s:
        if unicodedata.combining(c) or c=='\u200b': continue
        wide=unicodedata.east_asian_width(c) in 'WF'; han='\u4e00'<=c<='\u9fff'
        r+=1.0 if wide else .27 if c==' ' else .68 if c.isupper() else .52 if c.isalnum() else .58 if c in '.,:;-/()' else .75
        if p is not None and ((han and p.isascii() and p.isalnum()) or (p and '\u4e00'<=p<='\u9fff' and c.isascii() and c.isalnum())): r+=.25
        p=c
    return r*1.02+.1
SPECIAL=re.compile(r'([\\#$*_`<>@\[\]~=\-+/"\'])')
def esc(s):
    s=s.replace('⭐','★').replace('\ufe0f','')
    s=re.sub(r'([\\#$*_`<>@\[\]~"\'])',r'\\\1',s).replace('//','\\/\\/').replace('--','-\\-')
    return re.sub(r'(?<!\\)-(?=\d)',r'\\-',s)
def q(s): return '"'+s.replace('\\','\\\\').replace('"','\\"')+'"'
HEADS={}
class C:
    def __init__(s,num): s.num=num; s.sec=''
    def link_refs(s,t):
        """turn section references into links; t is plain text"""
        out=[];pos=0
        pat=re.compile(r'第 (\d\d) 篇(?: §(\d+(?:\.\d+)?))?|§(\d+(?:\.\d+)?)')
        for m in pat.finditer(t):
            f=m.group(1) or s.cur or s.num; sec=m.group(2) or m.group(3)
            if m.group(1): s.cur=m.group(1)
            key=f'c{f}'+(f'-s{sec}' if sec else '')
            out.append(esc(t[pos:m.start()]))
            lbl=esc(m.group(0)).replace(' ','~')
            out.append(f'#xl({q(key)})[{lbl}]' if key in HEADS else lbl)
            pos=m.end()
        rest=t[pos:]; out.append(esc(rest))
        return ''.join(out)
    def inl(s,xs,top=True):
        # merge text runs so that references spanning Str/Space are seen
        o=[];buf=''
        if top: s.cur=None
        def flush():
            nonlocal buf
            if buf:
                # a reference to another chapter is valid up to the next sentence end
                for part in re.split(r'(?<=[。；）!?])',buf):
                    o.append(s.link_refs(part))
                    if part and part[-1] in '。；）': s.cur=None
                buf=''
        for x in xs:
            t=x['t'];c=x.get('c')
            if t=='Str': buf+=c; continue
            if t in('Space','SoftBreak'): buf+=' '; continue
            flush()
            if t=='LineBreak': o.append(' \\ ')
            elif t=='Strong': o.append('#strong['+s.inl(c,False)+']')
            elif t=='Emph': o.append('#emph['+s.inl(c,False)+']')
            elif t=='Strikeout': o.append('#strike['+s.inl(c,False)+']')
            elif t=='Superscript': o.append('#super['+s.inl(c,False)+']')
            elif t=='Subscript': o.append('#sub['+s.inl(c,False)+']')
            elif t=='Code': o.append(s.code(c[1]))
            elif t=='Math': o.append(s.code(c[1]))
            elif t=='Link':
                url=c[2][0]; body=s.inl(c[1],False); m=re.match(r'(?:\.\./)?(\d\d)_[\w]+\.md',url)
                if m: o.append(f'#xl("c{m.group(1)}")[{body}]')
                elif url.startswith('http'): o.append(f'#link({q(url)})[{body}]')
                else: o.append(body)
            elif t=='Quoted': o.append(('“' if c[0]['t']=='DoubleQuote' else '‘')+s.inl(c[1],False)+('”' if c[0]['t']=='DoubleQuote' else '’'))
            elif t=='RawInline': o.append(esc(c[1]))
            elif t=='Span': o.append(s.inl(c[1],False))
            else: raise Exception(t)
        flush()
        return ''.join(o)
    def code(s,t):
        # long identifiers may break after separators; a tiny space allows it without adding a character
        ps=re.split(r'(?<=[/_.,=:}])(?=\w)',t) if len(t)>11 else [t]
        out=[ps[0]]
        for p in ps[1:]:
            if len(out[-1])<4 or len(p)<3: out[-1]+=p
            else: out.append(p)
        return '#h(0.001pt)'.join(f'#raw({q(p)})' for p in out)
    def plain(s,xs):
        r=''
        for x in xs:
            t=x['t'];c=x.get('c')
            if t=='Str': r+=c
            elif t in('Space','SoftBreak','LineBreak'): r+=' '
            elif t in('Strong','Emph','Strikeout','Superscript','Subscript'): r+=s.plain(c)
            elif t in('Code','Math'): r+=c[1]
            elif t in('Link','Span','Quoted'): r+=s.plain(c[1])
        return r
    def blocks(s,bs,ind=0):
        r=[]
        for i,b in enumerate(bs):
            x=s.blk(b,ind)
            if not x: continue
            nx=bs[i+1]['t'] if i+1<len(bs) else ''
            if b['t']=='Para' and nx in('CodeBlock','Table','BulletList','OrderedList') and (s.plain(b['c']).rstrip()[-1:] in '：:' or nx in('CodeBlock','Table')) and len(s.plain(b['c']))<160:
                x='#block(sticky: true)['+x+']'
            r.append(x)
        return '\n\n'.join(r)
    def blk(s,b,ind):
        t=b['t'];c=b.get('c')
        if t in('Para','Plain'):
            r=s.inl(c); return ('#[]'+r) if re.match(r'[=\-+/\d]',r) else r
        if t=='Header':
            lvl,attr,xs=c; p=s.plain(xs)
            if lvl==1: return ''
            m=re.match(r'(\d+(?:\.\d+)?)[. ]',p); lab=f' <c{s.num}-s{m.group(1)}>' if m and f'c{s.num}-s{m.group(1)}' not in s.seen else ''
            if lab: s.seen.add(f'c{s.num}-s{m.group(1)}')
            return '='*lvl+' '+s.inl(xs)+lab
        if t=='HorizontalRule': return ''
        if t=='CodeBlock':
            txt=c[1].replace('\t','    '); mx=max([sum(2 if unicodedata.east_asian_width(z) in 'WF' else 0 if unicodedata.combining(z) else 1 for z in l) for l in txt.split('\n')] or [0])
            return f'#codeblock({mx},{q(txt).replace(chr(10),chr(92)+"n")})'
        if t=='BlockQuote': return '#note['+s.blocks(c)+']'
        if t=='BulletList': return '#list('+('tight: true, ' if s.tight(c) else 'tight: false, ')+', '.join('['+s.blocks(i)+']' for i in c)+')'
        if t=='OrderedList': return f'#enum(start: {c[0][0]}, '+('tight: true, ' if s.tight(c[1]) else 'tight: false, ')+', '.join('['+s.blocks(i)+']' for i in c[1])+')'
        if t=='Table': return s.table(c)
        if t=='Div': return s.blocks(c[1])
        if t=='RawBlock': return ''
        raise Exception(t)
    def tight(s,items): return all(i and i[0]['t']=='Plain' for i in items)
    def table(s,c):
        al=[a[0]['t'] for a in c[2]]; n=len(al)
        def rows(rs): return [[(cell[4],cell[2],cell[3]) for cell in r[1]] for r in rs]
        head=rows(c[3][1]); body=[r for b in c[4] for r in rows(b[3])]
        nat=[1.5]*n; mn=[1.5]*n
        for k,r in enumerate(head+body):
            for i,(bl,_,_) in enumerate(r):
                if i>=n: continue
                p=' '.join(s.plain(b['c']) for b in bl if b['t'] in('Plain','Para'))
                f=1.09 if k<len(head) or any(z['t']=='Strong' for b in bl if b['t'] in('Plain','Para') for z in b['c']) else 1
                nat[i]=max(nat[i],dw(p)*f)
                words=[w for w in re.split(r'[\s\u3000-\uffef\u4e00-\u9fff、，。；：（）“”…—]+',p) if w]
                mn[i]=max([mn[i]]+[min(dw(w)*1.1,14) for w in words]+[min(4,dw(p))])
        pad=1.35*n; avail=W-pad
        if sum(nat)<=avail*.98:
            tot=sum(nat)+pad
            if tot<W*.72: cols='('+', '.join(f'{(x+1.35):.2f}em' for x in nat)+')' ; cols=cols.replace(')',',)') if n==1 else cols
            else: cols='('+', '.join(f'{(x+1.35):.2f}fr' for x in nat)+(',)' if n==1 else ')')
        else:
            w=[min(a,b) for a,b in zip(mn,nat)]; left=avail-sum(w)
            # small needs are met in full first; the rest is shared in proportion to need**0.6
            todo=[k for k in range(n) if nat[k]>w[k]]
            while todo and left>.05:
                share=left/len(todo); ok=[k for k in todo if nat[k]-w[k]<=share]
                if not ok:
                    tn=sum((nat[k]-w[k])**.6 for k in todo)
                    for k in todo: w[k]+=left*(nat[k]-w[k])**.6/tn
                    break
                for k in ok: left-=nat[k]-w[k]; w[k]=nat[k]
                todo=[k for k in todo if k not in ok]
            cols='('+', '.join(f'{(x+1.35):.2f}fr' for x in w)+(',)' if n==1 else ')')
        A={'AlignLeft':'left','AlignRight':'right','AlignCenter':'center','AlignDefault':'left'}
        def cell(x): 
            bl,rs,cs=x; body=s.blocks(bl)
            return f'[{body}]' if rs==1 and cs==1 else f'table.cell(rowspan: {rs}, colspan: {cs})[{body}]'
        o=[f'#tbl({cols}, ({", ".join(A[a] for a in al)},),']
        o.append('table.header('+', '.join(cell(x) for r in head for x in r)+'),')
        for r in body: o.append('  '+', '.join(cell(x) for x in r)+',')
        o.append(')')
        return '\n'.join(o)
def ast(f): return json.loads(subprocess.run(['pandoc','-f','gfm-tex_math_dollars-smart','-t','json',f],capture_output=True,check=True,text=True).stdout)['blocks']
if __name__=='__main__':
    files=sorted(x for x in os.listdir(SRC) if re.match(r'\d\d_',x)); asts={}
    for f in files+['README.md']:
        a=ast(os.path.join(SRC,f)); asts[f]=a
        if f=='README.md': continue
        n=f[:2]; HEADS[f'c{n}']=1; c=C(n)
        for b in a:
            if b['t']=='Header' and b['c'][0]>1:
                m=re.match(r'(\d+(?:\.\d+)?)[. ]',c.plain(b['c'][2]))
                if m: HEADS[f'c{n}-s{m.group(1)}']=1
    os.makedirs(OUT,exist_ok=True)
    for f in files:
        c=C(f[:2]); c.seen=set(); a=asts[f]
        title=next(c.plain(b['c'][2]) for b in a if b['t']=='Header' and b['c'][0]==1)
        body=c.blocks(a)
        open(os.path.join(OUT,f'{f[:2]}.typ'),'w').write(f'#import "/lib.typ": *\n#chapter("{f[:2]}", {q(title)})\n\n{body}\n')
    # front matter and appendix from README
    a=asts['README.md']; secs={}; cur=None
    for b in a:
        if b['t']=='Header' and b['c'][0]==2: cur=C('00').plain(b['c'][2]); secs[cur]=[]
        elif cur: secs[cur].append(b)
    def emit(name,parts):
        c=C('00'); c.seen=set()
        open(os.path.join(OUT,name),'w').write('#import "/lib.typ": *\n'+'\n\n'.join((f'#frontsec({q(t)})\n\n' if h else '')+c.blocks(secs[k]) for k,t,h in parts)+'\n')
    emit('front.typ',[('如何阅读','如何阅读',True),('阅读路线','阅读路线',True)])
    emit('app_index.typ',[('核心概念索引','',False)]); emit('app_terms.typ',[('术语对照','',False)])
    print(len(files),'chapters',len(HEADS),'anchors',list(secs))
