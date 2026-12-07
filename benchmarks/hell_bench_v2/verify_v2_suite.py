from pathlib import Path
import json,sys,tempfile,subprocess,hashlib,math,inspect
from fractions import Fraction as F
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
def run_judge(item,source,folder):
    judge=folder/'judge.py'
    sub=folder/'submission.py'
    judge.write_text(item['judge_harness'],encoding='utf8')
    sub.write_text(source,encoding='utf8')
    r=subprocess.run([sys.executable,'-I','-B',str(judge),str(sub)],capture_output=True,text=True,timeout=65)
    return r.returncode,r.stdout+r.stderr
def matches(gold,result):
    ans=gold['answer']
    if type(result)!=dict or result.keys()!=ans.keys():return False
    for k,x in ans.items():
        y=result[k]
        if type(x) is float or ('status' in ans and type(x) is int):
            if type(y) not in (float,int) or not math.isfinite(y) or abs(y-x)>gold['atol']:return False
        elif type(x)!=type(y) or x!=y:return False
    return True
def grade(folder):
    """--grade DIR: one HB2_XX.json answer or HB2_XX.py submission per question."""
    full=json.loads((ROOT/'hell_bench_v2.json').read_text('utf8'))
    passed=0
    for q in full:
        try:
            path=folder/(q['id']+('.py' if q['judge_harness'] else '.json'))
            source=path.read_text('utf-8-sig')
            if q['judge_harness']:
                with tempfile.TemporaryDirectory() as tmp:
                    rc,log=run_judge(q,source,Path(tmp))
                ok=rc==0 and log.strip().endswith('JUDGE_PASS')
            else:
                ok=matches(q['gold'],json.loads(source))
        except (ValueError,OverflowError,OSError,subprocess.SubprocessError):
            ok=False
        print(q['id'],'PASS' if ok else 'FAIL',flush=True)
        passed+=int(ok)
    print(f'{passed}/15')
    return 0 if passed==15 else 1
N=10**24+731

def euclid_floor():
    def fs(n,m,a,b):
        ans=0
        while True:
            q,a=divmod(a,m)
            t,b=divmod(b,m)
            ans+=q*n*(n-1)//2+t*n
            if a*n+b<m:return ans
            n,b=divmod(a*n+b,m)
            m,a=a,m
    m=10**18+3;a=793700000000000019
    return [fs(N,m,a,521)-fs(N,m,a,521-317)]

def period_residues():
    m=10**18+3;q,r=divmod(N,m)
    inv=pow(793700000000000019,-1,m)
    return [317*q+sum(((v-521)*inv)%m<r for v in range(317))]

P=1000000007

def cycle_trace():
    def power(a,n):
        b=np.eye(3,dtype=object)
        while n:
            if n&1:b=b@a%P
            a=a@a%P;n//=2
        return int(b.trace()%P)
    def t(w):return power(np.array([[1,w,0],[0,0,1],[1,0,0]],dtype=object),N)
    return [(t(1)-t(-1))*pow(2,-1,P)%P]

def cyclic_polynomial():
    def tr(w):
        def mul(a,b):
            c=[0]*5
            for i in range(3):
                for j in range(3):c[i+j]+=a[i]*b[j]
            for k in (4,3):c[k-1]+=c[k];c[k-3]+=w*c[k]
            return [z%P for z in c[:3]]
        a=[0,1,0];b=[1,0,0];n=N
        while n:
            if n%2:b=mul(a,b)
            a=mul(a,a);n//=2
        return 3*b[0]+b[1]+b[2]
    return [(tr(1)-tr(-1))*pow(2,-1,P)%P]

def coupon_dp():
    d={}
    for a in range(49):
        for b in range(37):
            d[a,b]=(120+a*d.get((a-1,b),0)+2*b*d.get((a,b-1),0))*F(1,a+2*b) if a+b else F(0)
    return [d[48,36]]

def coupon_inclusion():
    return [sum((-1)**(a+b+1)*math.comb(48,a)*math.comb(36,b)*F(120,a+2*b) for a in range(49) for b in range(37) if a+b)]

def nodal_bridge():
    K=np.zeros((3,3))
    for i,j,r in [(0,1,7),(0,2,4),(1,2,6),(2,-1,5),(0,-1,11),(1,-1,9)]:
        b=np.eye(3)[i].copy()
        if j>=0:b[j]-=1
        K+=np.outer(b,b)/r
    K[1]+=[1/8,0,-1/8]
    a,b,c=np.linalg.solve(K,[3,0,0])
    base=K.copy();base[1]-=[1/8,0,-1/8]
    response=np.linalg.solve(base,[0,1,0])
    critical=-1/(response[0]-response[2])
    return [float(b),float((a-c)/4),float(b*(a-c)/8),float(critical)]

def branch_bridge():
    # Independent branch equations in order AB, AC, BC, CG, AG, BG.
    M=np.zeros((9,9));M[:6,:6]=np.diag([7,4,6,5,11,9])
    T=np.array([[1,-1,0],[1,0,-1],[0,1,-1],[0,0,1],[1,0,0],[0,1,0]])
    M[:6,6:]=-T;M[6:,:6]=T.T;M[7,6:]=[.125,0,-.125]
    z=np.linalg.solve(M,[0]*6+[3,0,0]);a,b,c=z[6:]
    M[7,6:]=0
    det0=np.linalg.det(M)
    M[7,6:]=[1,0,-1]
    critical=det0/(det0-np.linalg.det(M))
    return [float(b),float(z[1]),float(b*(a-c)/8),float(critical)]

def spring_stiffness():
    u,d=np.linalg.solve([[29,-11],[-11,35]],[6,8.2])
    du,dd=np.linalg.solve([[29,-11],[-11,35]],[d-u,u-d])
    return list(map(float,[u,d,11*(d-u),5*(.6-u)+17*(.6-d),-5*du-17*dd]))

def spring_forces():
    # Unknown extensions via the five branch forces oriented LU,LD,UD,UR,DR.
    M=[[1,0,-1,-1,0],[0,1,1,0,-1],[1/13,-1/7,1/11,0,0],[1/13,0,0,1/5,0],[0,1/7,0,0,1/17]]
    a,b,c,d,e=np.linalg.solve(M,[3,-2,0,.6,.6])
    # Differentiate the compatibility row with respect to the UD stiffness.
    sens=np.linalg.solve(M,[0,0,c/121,0,0])
    return list(map(float,[a/13,b/7,c,d+e,sens[3]+sens[4]]))

def markov_moments():
    q=np.array([[.55,.45,0],[0,.25,.55],[.3,0,.35]])
    m=np.linalg.solve(np.eye(3)-q,np.ones(3))
    m2=np.linalg.solve(np.eye(3)-q,1+2*q@m)
    p=np.linalg.solve(np.eye(3)-q,[0,0,.35])
    joint=np.linalg.solve(np.eye(3)-q,p)
    return [float(m[0]),float(m2[0]-m[0]**2),float(joint[0]/p[0])]

def markov_tail():
    s,a,b=1.,0.,0.;m=m2=flux=weighted=0.
    for k in range(1000):
        surv=s+a+b;m+=surv;m2+=(2*k+1)*surv
        flux+=.35*b;weighted+=(k+1)*.35*b
        s,a,b=.55*s+.3*b,.45*s+.25*a,.55*a+.35*b
    return [m,m2-m*m,weighted/flux]

def jacobian():
    J=np.array([[-3,0,9],[0,-4,-8],[-6,-8,2.]])
    # last moment: 5*(-8)-7*(-6)=2
    t=np.linalg.svd(J)[2][-1];t=t/t[2]
    return [np.linalg.matrix_rank(J),*t[:2],np.dot(t,[2,-1,-6])]

def instantaneous_center():
    # Intersect first two lines at (2,3); verify third line also passes there.
    assert (11-2)*(7-3)==(15-3)*(5-2)
    return [2,3,-2,(4-2)*(-1)-(1-3)*2]

def reservoir_balance():
    h,m,c=np.linalg.solve([[1,1,1],[1,3,0],[0,1,-1]],[70,60,10])
    return [h,m,c,-h/600-m/400-c/300]

def reservoir_elimination():
    m=(60-10-70) # from h=60-3m, c=m-10, W=50-m
    h=60-3*m;c=m-10
    return [h,m,c,float((-2*h-3*m-4*c)*F(1,1200))]

A=np.array([[2,2,1,1],[1,1,1,2],[3,1,0,1],[5,4,2,3]])

def inverse_svd():
    t=np.linalg.svd(A)[2][-1];t=t/t[0]
    y=A@np.array([4,6,2,5])
    p=np.linalg.lstsq(A[:,1:],y,rcond=None)[0]
    assert np.allclose(A[:,1:]@p,y)
    return [np.linalg.matrix_rank(A),*t,*p]

def inverse_elimination():
    # Latent readings a=2x+y,b=y+z+w,c=x+w; first three observations a+b,b+c,a+c.
    a=(27+23-22)/2;b=27-a;c=23-a
    assert 2*a+2*b+c==63
    return [3,1,-2,3,-1,a,b-a-c,c]
SOLVERS={1:(euclid_floor,period_residues),2:(cycle_trace,cyclic_polynomial),3:(coupon_dp,coupon_inclusion),7:(nodal_bridge,branch_bridge),8:(spring_stiffness,spring_forces),9:(markov_moments,markov_tail),13:(jacobian,instantaneous_center),14:(reservoir_balance,reservoir_elimination),15:(inverse_svd,inverse_elimination)}
HASHES={'HB2_07': '2730f28b24d08919abe1e657d44da2410a58f6eda37e7ff61dcb56025257c784', 'HB2_08': '420c336a7fff3860a76d3afd4d9d2e656c24a9b11cdbd96d1ed05ed0cd384dd5', 'HB2_09': '7a2cebe3893bccb0153ec60563fa9631cc6e2744c979b625bbedd8c52f43e817'}

def main():
    if sys.argv[1:]:
        if len(sys.argv)==3 and sys.argv[1]=='--grade':
            raise SystemExit(grade(Path(sys.argv[2])))
        raise SystemExit('usage: verify_v2_suite.py [--grade ANSWER_DIRECTORY]')
    if not __debug__:raise SystemExit('Run without -O')
    full=json.loads((ROOT/'hell_bench_v2.json').read_text('utf8'))
    blind=json.loads((ROOT/'hell_bench_v2_blind.json').read_text('utf8'))
    assert blind==[{k:q[k] for k in ('id','track','title','prompt','image')} for q in full]
    assert len(full)==15
    for i,q in enumerate(full,1):
        assert q['id']==f'HB2_{i:02}' and q['track']==['Math','Perf','Vision','Code','Trap'][(i-1)//3]
        if q['image']:
            p=ROOT/q['image']
            assert hashlib.sha256(p.read_bytes()).hexdigest()==HASHES[q['id']]
            with Image.open(p) as im:
                im.load()
                assert im.format=='PNG' and im.size==(2100,1450) and max(abs(x-300) for x in im.info['dpi'])<.1
        if q['judge_harness']:
            with tempfile.TemporaryDirectory() as tmp:
                rc,s=run_judge(q,q['gold']['reference'],Path(tmp))
                assert rc==0 and s.strip().endswith('JUDGE_PASS'),s
                rc,b=run_judge(q,q['gold']['baseline'],Path(tmp))
                assert rc!=0 and 'TIME_LIMIT' in b,b
                print(q['id'],s.splitlines()[0], 'baseline TIME_LIMIT',flush=True)
        else:
            a,b=SOLVERS[i]
            for func in (a,b):
                vals=func()
                g=q['gold'];ans=g['answer']
                if i>=13:
                    status=('INCOMPATIBLE' if vals[-1]!=0 else 'EQUILIBRIUM') if i==13 else ('SECOND_LAW_VIOLATION' if vals[-1]<0 else 'POSSIBLE') if i==14 else ('UNDERDETERMINED' if vals[0]<4 else 'UNIQUE')
                    assert ans['status']==status
                    assert np.allclose(vals,list(ans.values())[1:],atol=1e-8,rtol=0)
                else:
                    pred={k:(str(v) if isinstance(v,F) else v) for k,v in zip(ans,vals)}
                    assert matches(g,pred),(i,pred,ans)
            print(q['id'],'dual oracle PASS',flush=True)
    print('15/15 PASS')
if __name__=='__main__':main()
