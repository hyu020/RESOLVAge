"""Conditional Student-t widths and finite-rank group calibration."""

from functools import cache
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm, qmc

from .engine import AXES, AXIS_INDEX, BITS, FEATURES, FULL

PANEL_MARKERS={
    "3 markers":("wbc","mcv","albumin"),
    "5 markers":("wbc","mcv","lymph_pct","rdw_cv","albumin"),
    "9 markers":("wbc","mcv","lymph_pct","rdw_cv","albumin","creatinine","glucose","alp","crp"),
    "12 markers":("wbc","mcv","lymph_pct","rdw_cv","albumin","creatinine","glucose","alp","crp","hemoglobin","bmi","sbp"),
}
AXIS_BITS={axis:int(BITS[AXIS_INDEX==j].sum()) for j,axis in enumerate(AXES)}
NAMED_MASKS={label:int(sum(BITS[FEATURES.index(n)] for n in names)) for label,names in PANEL_MARKERS.items()}
NAMED_MASKS.update({f"Without {a}": FULL ^ bits for a,bits in AXIS_BITS.items()})
NAMED_MASKS.update({"SHARE mask": int(BITS[FEATURES.index("hemoglobin")] | BITS[FEATURES.index("crp")]),
                    "KLoSA mask": int(BITS[FEATURES.index("bmi")])})
MASK_LABELS={value:key for key,value in NAMED_MASKS.items()}


@cache
def group(code):
    if code in MASK_LABELS:
        return MASK_LABELS[code]
    k=int(code).bit_count()
    size="1–5" if k<=5 else "6–10" if k<=10 else "11–15"
    if not code & AXIS_BITS["Renal"]:
        organ="No renal assay"
    elif any(not code & bits for bits in AXIS_BITS.values()):
        organ="Other axis absent"
    else:
        organ="All axes represented"
    return f"{size} markers · {organ}"


def catalog():
    groups={}
    for code in range(1,FULL):
        groups.setdefault(group(code),[]).append(code)
    return groups


class AxisAwareConformalCalibrator:
    """Participants are sampled once per mask group in independent calibration data."""

    def __init__(self,engine,alpha=.05,draws=256,seed=51231):
        self.engine=engine
        self.nu=engine.student_t_df
        self.alpha,self.draws,self.seed=alpha,draws,seed
        grid=qmc.Sobol(len(FEATURES)+1,scramble=True,seed=seed).random_base2(int(np.log2(draws)))
        boundary=np.finfo(float).eps
        grid=np.clip(grid,boundary,1-boundary)
        self.normal=norm.ppf(grid[:,:len(FEATURES)])
        self.chi={k:np.sqrt((self.nu+k)/chi2.ppf(grid[:,-1],self.nu+k)) for k in range(1,len(FEATURES))}
        self.d_threshold={k:chi2.ppf(.90,k) for k in range(1,len(FEATURES))}
        self.factors={}
        self.audit=[]

    def raw_halfwidth(self,mu,cov,obs,miss,d2,age,sex):
        if not len(miss):
            return np.zeros(len(mu))
        k=len(obs)
        pm=self.engine.model
        L=np.linalg.cholesky(cov)
        shock=self.normal[:,:len(miss)]@L.T
        inflation=np.maximum(1.,(self.nu-2.+d2)/(self.nu+k-2.))
        t_scale=np.sqrt(inflation*(self.nu+k-2.)/(self.nu+k))
        clip_min=.5*np.diff(self.engine.age_grid).min()
        widths=[]
        fixed=(pm.age_rate*(age-45.)+pm.male_coef*(1.-sex)
               + np.maximum(mu[:,obs],0.)@pm.pos[obs] + np.maximum(-mu[:,obs],0.)@pm.neg[obs])
        for start in range(0,len(mu),256):
            at=slice(start,start+256)
            values=mu[at,None,miss]+t_scale[at,None,None]*self.chi[k][None,:,None]*shock[None,:,:]
            lp=fixed[at,None]+np.maximum(values,0.)@pm.pos[miss]+np.maximum(-values,0.)@pm.neg[miss]
            years=self.engine.age_for(lp.ravel(),np.repeat(sex[at],self.draws)).reshape(lp.shape)
            lo,hi=np.quantile(years,[self.alpha/2,1-self.alpha/2],axis=1)
            widths.append(np.maximum(.5*(hi-lo),clip_min))
        return np.concatenate(widths)

    def fit(self,y,age,sex):
        if not np.isfinite(y).all():
            raise ValueError("Calibration targets require complete development panels.")
        target=self.engine.score_arrays(y,age,sex)["resolv_age"]
        rng=np.random.default_rng(self.seed)
        for label,codes in catalog().items():
            sampled=rng.choice(codes,len(y))
            mask=(sampled[:,None]&BITS)!=0
            partial=np.where(mask,y,np.nan)
            out=self.engine.score_arrays(partial,age,sex,raw_interval=True)
            error=np.abs(target-out["resolv_age"])/out["raw_halfwidth"]
            cutoff=np.array([self.d_threshold[k] for k in mask.sum(axis=1)])
            high=out["resolv_mahalanobis_d2"]>cutoff
            for name,sel in [("All",np.ones(len(y),dtype=bool)),("Typical",~high),("High",high)]:
                scores=np.sort(error[sel])
                n=len(scores)
                rank=int(np.ceil((n+1)*(1-self.alpha)))
                # Five expected tail observations before estimating a separate group quantile.
                enough=n*self.alpha>=5 and rank<=n
                q=float(scores[rank-1]) if enough else None
                if enough:
                    self.factors[label,name]=q
                self.audit.append(dict(group=label,dysregulation=name,n=n,rank=rank,factor=q,
                                       source=name if enough else "All"))
            if (label,"All") not in self.factors:
                raise ValueError(f"Insufficient complete calibration records for {label}.")
        return self

    def width(self,code,d2,raw):
        if code==FULL:
            return raw
        name=group(code)
        all_cases=self.factors[name,"All"]
        typical=self.factors.get((name,"Typical"),all_cases)
        extreme=self.factors.get((name,"High"),all_cases)
        return raw*np.where(d2>self.d_threshold[code.bit_count()],extreme,typical)

    def save(self,path):
        Path(path).write_text(json.dumps(dict(alpha=self.alpha,draws=self.draws,seed=self.seed,
                              factors=[[grp,dys,q] for (grp,dys),q in self.factors.items()],
                              calibration=self.audit),indent=2,ensure_ascii=False),encoding="utf-8")

    @classmethod
    def load(cls,path,engine):
        d=json.loads(Path(path).read_text(encoding="utf-8"))
        obj=cls(engine,d["alpha"],d["draws"],d["seed"])
        obj.factors={(grp,dys):q for grp,dys,q in d["factors"]}
        obj.audit=d["calibration"]
        return obj
