"""Aggregate existing default-draw image fidelity and cached attacker mPL.

No generation, model loading, resizing for metrics, or updates to source runs.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import shutil
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / 'output/reports/image_utility_seed0_20260917'
EXP = ROOT / 'experiments/pixel_exponential_pilot/runs/effective200_seed0_20260917'
LAP = ROOT / 'experiments/pixel_laplace_pilot/runs/effective200_20260915'
EPS = [2., 4., 6., 8., 10.]
CONDITIONS = [('original', None)] + [(m,e) for m in ['laplace','exponential'] for e in [0.]+EPS]
UTILITY = ['ssim_full','ssim_mask','mse_full','mse_mask']
REFERENCES = ['laplace_limit','exponential_uniform_limit']
SOURCE_MPL = {
    'GeoRanker': EXP/'analysis/metrics.jsonl',
    'GeoCLIP': ROOT/'experiments/attacker_geoclip/runs/effective200_seed0_20260917/analysis/metrics.jsonl',
    'StreetCLIP': ROOT/'experiments/attacker_streetclip/runs/effective200_seed0_20260917/analysis/metrics.jsonl',
}
COLORS = {'laplace':'#AD5E3C', 'exponential':'#237D85', 'original':'#5D6672'}
LABELS = {'laplace':'Laplace','exponential':'Exponential','original':'Original'}
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
    'mathtext.fontset':'dejavuserif','font.size':10,'axes.titlesize':11,
    'axes.labelsize':10,'legend.fontsize':9,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.7,'axes.axisbelow':True,
    'grid.color':'#E7E8EA','grid.linewidth':.65,'pdf.fonttype':42,
    'savefig.facecolor':'white'})

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8-sig').splitlines() if l.strip()]

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def save(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

def key(r):
    return (r['image_id'],int(r['draw_index']),r['mechanism'],r['epsilon'])

def stats(values, bs):
    a=np.asarray(values,dtype=float)
    assert len(a)==200 and np.isfinite(a).all()
    means=a[bs].mean(axis=1)
    return {'n_images':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'ci95':[float(x) for x in np.quantile(means,[.025,.975])]}

def verify_and_join(out):
    calculation=read(out/'computation_summary.json')
    seed_audit=read(out/'seed_audit.json')
    assert calculation['complete'] and not calculation['partial']
    assert calculation['images']==200 and calculation['views']==2600
    assert calculation['draw_indices']==[0] and seed_audit['audit_complete']
    assert seed_audit['default_draw_index']==0
    assert calculation['output_sha256']==sha(out/'utility_metrics.jsonl')
    urows=rows(out/'utility_metrics.jsonl')
    assert len(urows)==2600, f'Expected 2600 views, got {len(urows)}'
    index={key(r):r for r in urows}
    assert len(index)==2600 and {r['draw_index'] for r in urows}=={0}
    manifest=read(EXP/'generation/manifest.json')
    case_by_id={c['image_id']:c for c in manifest['cases']}
    ids=[c['image_id'] for c in manifest['cases']]
    assert len(ids)==200 and {r['image_id'] for r in urows}==set(ids)
    jobs={j['key']:j for j in manifest['jobs']+manifest['reused_jobs']}
    deviations=[]
    for r in urows:
        assert r['case']==case_by_id[r['image_id']]['case']
        assert (r['mechanism'],r['epsilon']) in CONDITIONS
        source_job=jobs[f"{r['case']}/{r['condition']}"]
        assert r['source_sha256']==source_job['sha256']
        assert Path(r['source_path']).resolve()==Path(source_job['path']).resolve()
        for field in UTILITY: assert np.isfinite(r[field]), (r['case'],field)
        assert 0<=r['mse_full']<=1 and 0<=r['mse_mask']<=1
        assert -1.000001<=r['ssim_full']<=1.000001
        deviations.append(abs(r['mse_full']-r['mask_fraction']*r['mse_mask']))
        if r['mechanism']=='original':
            assert r['mse_full']==0 and r['mse_mask']==0
            assert abs(r['ssim_full']-1)<1e-12 and abs(r['ssim_mask']-1)<1e-12
    assert max(deviations)<1e-12
    old=read(EXP/'generation/distortion_summary.json')
    rmse_errors=[]
    by_case={c['case']:c['image_id'] for c in manifest['cases']}
    for r in old['rows']:
        got=index[(by_case[r['case']],0,r['method'],r['epsilon'])]['mse_mask']
        rmse_errors.append(abs(got-r['masked_rmse']**2))
    assert len(rmse_errors)==2400 and max(rmse_errors)<1e-10
    joined=[]; coverage={}; hashes={}
    for attacker,path in SOURCE_MPL.items():
        assert path.exists(), f'Missing cached attacker results: {path}'
        mrows=rows(path)
        seen=set()
        assert len(mrows)==5200
        for m in mrows:
            k=key(m)
            assert m['draw_index']==0 and m['reference'] in REFERENCES
            assert (m['reference'],k) not in seen
            seen.add((m['reference'],k))
            u=index[k]
            assert m['case']==u['case']
            ref_suffix='draw_0_pixel_limit' if m['reference']=='laplace_limit' else 'draw_0_exponential_limit'
            assert m['reference_key']==f"{u['case']}/{ref_suffix}"
            assert m['posterior_key']==f"{u['case']}/{u['condition']}"
            assert np.isfinite(m['pair_mean']) and np.isfinite(m['pair_max'])
            assert 0<=m['pair_mean']<=m['pair_max']+1e-12
            joined.append({**u,**m,'attacker':attacker})
        coverage[attacker]=len(mrows);hashes[str(path)]=sha(path)
    assert len(joined)==15600
    (out/'utility_mpl_joined.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in joined),encoding='utf8')
    return urows,joined,ids,{'complete':True,'n_images':200,'utility_rows':len(urows),
        'joined_rows':len(joined),'draw_indices':[0],'attacker_rows':coverage,
        'max_mse_area_identity_error':max(deviations),
        'rmse_crosscheck_rows':len(rmse_errors),'max_rmse_squared_difference':max(rmse_errors),
        'source_metrics_sha256':hashes,'utility_metrics_sha256':sha(out/'utility_metrics.jsonl'),
        'source_exponential_manifest_sha256':sha(EXP/'generation/manifest.json')}

def aggregate(urows,joined,ids):
    bs=np.random.default_rng(2026091701).integers(0,len(ids),size=(3000,len(ids)))
    ui={key(r):r for r in urows};ji={(r['attacker'],r['reference'],key(r)):r for r in joined}
    ustats=[];mstats=[];comparisons=[];trend=[];endpoint_changes=[]
    for method,eps in CONDITIONS:
        values=[ui[(iid,0,method,eps)] for iid in ids]
        ustats.append({'mechanism':method,'epsilon':eps,**{metric:stats([r[metric] for r in values],bs) for metric in UTILITY}})
        for attacker in SOURCE_MPL:
            for ref in REFERENCES:
                values=[ji[(attacker,ref,(iid,0,method,eps))] for iid in ids]
                mstats.append({'attacker':attacker,'reference':ref,'mechanism':method,'epsilon':eps,
                    **{metric:stats([r[metric] for r in values],bs) for metric in ['pair_mean','pair_max']}})
    for method in ['laplace','exponential']:
        for metric in UTILITY:
            matrix=np.array([[ui[(iid,0,method,eps)][metric] for eps in EPS] for iid in ids])
            diff=np.diff(matrix,axis=1)
            desirable=diff>=-1e-12 if metric.startswith('ssim') else diff<=1e-12
            trend.append({'mechanism':method,'metric':metric,'images_monotone':int(np.all(desirable,axis=1).sum()),
                          'images':len(ids),'adjacent_pairs_in_expected_direction':int(desirable.sum())})
    for eps in EPS:
        differences={metric:stats([ui[(iid,0,'exponential',eps)][metric]-ui[(iid,0,'laplace',eps)][metric] for iid in ids],bs) for metric in UTILITY}
        comparisons.append({'epsilon':eps,'difference':'exponential minus laplace','utility':differences})
    for method in ['laplace','exponential']:
        changes={metric:stats([ui[(iid,0,method,10.)][metric]-ui[(iid,0,method,2.)][metric] for iid in ids],bs) for metric in UTILITY}
        lchanges={metric:stats([ji[('GeoRanker','laplace_limit',(iid,0,method,10.))][metric]-ji[('GeoRanker','laplace_limit',(iid,0,method,2.))][metric] for iid in ids],bs) for metric in ['pair_mean','pair_max']}
        endpoint_changes.append({'mechanism':method,'difference':'epsilon 10 minus epsilon 2',
                                 'utility':changes,'GeoRanker_laplace_reference':lchanges})
    return {'n_images':200,'draw_indices':[0],'reserved_draw_indices':[1,2],
        'bootstrap':{'unit':'image','replications':3000,'seed':2026091701,'paired_across_conditions':True,
                     'scope':'95% confidence intervals over images, conditional on draw 0; not noise-seed uncertainty.'},
        'utility_reference':'Exact original RGB image at native saved resolution',
        'mse_units':'squared normalized RGB channel values, data range [0,1]',
        'ssim_region_definition':'Mean local RGB SSIM over mask centers in the valid 5-pixel-border interior; windows may include unchanged neighbouring context.',
        'utility':ustats,'leakage':mstats,'paired_utility_differences':comparisons,
        'paired_endpoint_changes':endpoint_changes,'per_image_monotonicity':trend}

def uget(s,m,e,metric):
    return next(r[metric] for r in s['utility'] if r['mechanism']==m and r['epsilon']==e)

def lget(s,a,ref,m,e,metric):
    return next(r[metric] for r in s['leakage'] if r['attacker']==a and r['reference']==ref and r['mechanism']==m and r['epsilon']==e)

def finish(fig,out,name,title,footer):
    fig.suptitle(title,fontsize=14,y=.995)
    fig.text(.5,.012,footer,ha='center',fontsize=8,color='#59636D')
    fig.savefig(out/'figures'/f'{name}.png',dpi=190,bbox_inches='tight')
    fig.savefig(out/'figures'/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)

def quality_fig(s,out):
    fig,axes=plt.subplots(2,2,figsize=(11,7.6))
    configs=[('ssim_full','Whole-image SSIM ↑','(a) Whole-image structure'),
             ('ssim_mask','Protected-region SSIM ↑','(b) Structure inside the masks'),
             ('mse_full','Whole-image MSE ↓','(c) Whole-image distortion'),
             ('mse_mask','Protected-region MSE ↓','(d) Distortion inside the masks')]
    for ax,(metric,ylabel,title) in zip(axes.flat,configs):
        for m in ['laplace','exponential']:
            v=[uget(s,m,e,metric) for e in EPS]
            y=np.array([x['mean'] for x in v]);ci=np.array([x['ci95'] for x in v])
            ax.plot(EPS,y,'o-',color=COLORS[m],label=LABELS[m],lw=1.8,ms=4)
            ax.fill_between(EPS,ci[:,0],ci[:,1],color=COLORS[m],alpha=.12,lw=0)
        ax.set(title=title,ylabel=ylabel,xlabel=r'Noise parameter $\epsilon$ (larger = weaker noise)')
        ax.set_xticks(EPS);ax.grid(True);ax.margins(x=.04)
        if metric.startswith('ssim'):ax.set_ylim(0,1.025)
        else:ax.set_ylim(bottom=0)
    axes[0,0].legend(loc='lower right')
    fig.subplots_adjust(left=.08,right=.98,bottom=.11,top=.91,hspace=.42,wspace=.25)
    finish(fig,out,'01_utility_vs_epsilon','Visual fidelity | 200 images · default draw 0',
        'Mean and 95% image-bootstrap CI. Utility reference: original image. MSE uses RGB / 255.')

def trade_panel(ax,s,attacker,ref,metric,utility='ssim_full',labels=True):
    for m in ['laplace','exponential']:
        xv=[lget(s,attacker,ref,m,e,metric) for e in EPS]
        yv=[uget(s,m,e,utility) for e in EPS]
        x=np.array([v['mean'] for v in xv]);y=np.array([v['mean'] for v in yv])
        xc=np.array([v['ci95'] for v in xv]);yc=np.array([v['ci95'] for v in yv])
        ax.errorbar(x,y,xerr=np.maximum(0,np.vstack([x-xc[:,0],xc[:,1]-x])),
                    yerr=np.maximum(0,np.vstack([y-yc[:,0],yc[:,1]-y])),
                    fmt='o-',color=COLORS[m],label=LABELS[m],lw=1.6,ms=4,
                    elinewidth=.65,capsize=2,alpha=.95)
        if labels:
            for e,xx,yy in zip(EPS,x,y):
                offset=(4,9) if m=='exponential' else (4,-12)
                ax.annotate(str(int(e)),(xx,yy),xytext=offset,textcoords='offset points',
                            fontsize=8,color=COLORS[m])
    xx=lget(s,attacker,ref,'original',None,metric)['mean']
    yy=uget(s,'original',None,utility)['mean']
    ax.scatter([xx],[yy],marker='D',s=33,color=COLORS['original'],label='Original',zorder=4)
    ax.annotate('Original',(xx,yy),xytext=(-4,-13 if utility=='ssim_full' else 9),textcoords='offset points',ha='right',fontsize=8,color=COLORS['original'])
    mlabel='Mean-pair' if metric=='pair_mean' else 'Maximum-pair'
    ax.set_xlabel(f'{mlabel} mPL ↓ (nats / 1,000 km)')
    ax.set_ylabel('Whole-image SSIM ↑' if utility=='ssim_full' else 'Protected-region MSE ↓')
    ax.grid(True);ax.margins(x=.14,y=.16)
    if utility=='ssim_full':ax.set_ylim(top=1.035)
    else:ax.set_ylim(bottom=-.005)

def trade_fig(s,out,reference,filename,utility='ssim_full'):
    fig,axes=plt.subplots(1,2,figsize=(11,4.9))
    for ax,metric in zip(axes,['pair_mean','pair_max']):
        trade_panel(ax,s,'GeoRanker',reference,metric,utility)
        ax.set_title('Mean over city pairs' if metric=='pair_mean' else 'Worst city pair, then mean over images')
    axes[0].legend(loc='best',frameon=False)
    fig.subplots_adjust(left=.09,right=.98,top=.83,bottom=.20,wspace=.28)
    ref='Laplace clipping limit' if reference=='laplace_limit' else 'uniform RGB limit'
    direction='upper left' if utility=='ssim_full' else 'lower left'
    finish(fig,out,filename,f'Privacy–quality trade-off | common {ref} reference',
        f'GeoRanker · 200 images · draw 0 · labels = ε · preferable direction: {direction}\nBars: marginal 95% image-bootstrap CI, conditional on draw 0. Lines connect tested settings.')

def attackers_fig(s,out):
    fig,axes=plt.subplots(2,3,figsize=(13.8,8.3))
    for row,ref in enumerate(REFERENCES):
        for col,a in enumerate(SOURCE_MPL):
            ax=axes[row,col];trade_panel(ax,s,a,ref,'pair_mean',labels=True)
            ax.set_title(a+ (' | Laplace-limit reference' if row==0 else ' | uniform-limit reference'),fontsize=10)
    axes[0,0].legend(loc='best',fontsize=8,frameon=False)
    fig.subplots_adjust(left=.065,right=.985,top=.91,bottom=.115,wspace=.29,hspace=.40)
    finish(fig,out,'05_attackers_and_references','Reference sensitivity | identical images, three attackers',
           '200 images · draw 0 · mean-pair mPL · labels = ε. Axes are model-specific; compare methods within each panel.')

def example_fig(urows,out):
    lookup={(r['case'],r['mechanism'],r['epsilon']):r for r in urows}
    fig,axes=plt.subplots(3,4,figsize=(11.4,9.1))
    cases=['statue','tram','stone_column'];names=['Statue','Tram','Stone column']
    for i,(case,name) in enumerate(zip(cases,names)):
        for j,(m,e) in enumerate([('original',None)]+[('laplace',e) for e in [2.,6.,10.]]):
            r=lookup[(case,m,e)];ax=axes[i,j]
            im=Image.open(r['source_path']).convert('RGB');ax.imshow(im,interpolation='nearest');ax.axis('off')
            if i==0:ax.set_title('Original' if e is None else rf'Laplace $\epsilon={int(e)}$',fontsize=12)
            if j==0:ax.text(-.05,.5,name,transform=ax.transAxes,va='center',ha='right',rotation=90,fontsize=11)
            else:ax.text(.5,-.035,f"SSIM {r['ssim_full']:.3f} | region MSE {r['mse_mask']:.3f}",transform=ax.transAxes,ha='center',va='top',fontsize=8)
    fig.subplots_adjust(left=.08,right=.98,top=.93,bottom=.075,wspace=.055,hspace=.13)
    finish(fig,out,'06_three_examples','Original and noisy images | all cue regions protected',
           'Default draw 0. Display may scale images; all metrics are computed at native saved resolution.')

def report_text(s,verification):
    text='''# 图像效用与隐私的权衡：默认 draw 0

本报告仅分析原始 im2gps 的 200 张有效图片，每张一个固定随机实现（draw 0）。包含全部线索并集加噪的 Laplace 与有限 RGB 指数机制。draw 1 和 draw 2 保留为备选重复实验，本次没有混入。所有图像和后验均复用已有结果，无重新采样、无重新评分。

## 默认种子及口径

“seed 0”在本项目中表示默认的 draw_index=0，不是强行把各历史任务的 RNG 整数种子改成 0。历史样本保留其原始 seed entropy；新样本也保留原有每图派生种子。指数机制使用已保存 draw-0 Laplace 随机数的 CDF 作为 uniform draw。跨攻击者比较复用相同图像，不能把不同攻击模型的绝对 mPL 当成同一尺度。

Utility 的参照是原始图像。mPL 的参照在同一面板内对两个机制保持一致。主图沿用 Laplace-limit；另给 uniform-limit 敏感性图。参照选择会影响机制比较；Laplace 极限相对自身为 0 是定义上的恒等式，所以极限点不加入主权衡曲线。

指数机制沿用当前项目的有限 RGB 像素距离机制；这里的 SSIM 仅用于评估，不是当前采样的质量函数，因此不是参考论文中 SSIM-based exponential mechanism 的复现。

## 度量

- RGB 通道除以 255；MSE 是对应原图的平均平方误差，越小越好。
- 同时报告整图 MSE 与 mask 内 MSE。逐图严格满足 MSE_full = mask_fraction × MSE_mask；不对不同图片用平均 mask_fraction 近似此式。
- SSIM 使用 11×11 Gaussian 窗口、sigma=1.5、population covariance、data_range=1，并平均 RGB 通道。整图 SSIM 和区域 SSIM 都在去除外边界 5 像素后的有效中心点计算。
- 区域 SSIM 是相同局部 SSIM map 在 mask 中心点上的平均，窗口仍可包含区域外背景；不是裁出区域或给背景涂黑后的 SSIM。
- 这些指标衡量视觉保真度（visual fidelity），没有测量下游任务准确率。
- 所有均值先在每张图上计算，再对 200 张等权平均。95% CI 为配对 image-bootstrap（3000 次），仅反映固定 draw 0 下图片间的不确定性，不代表多随机种子的稳定性。

## 默认攻击者 GeoRanker 的结果

主表使用共同的 Laplace-limit 参照；SSIM 的参照始终是原图。

| 机制 | ε | 整图 SSIM ↑ | 区域 SSIM ↑ | 整图 MSE ↓ | 区域 MSE ↓ | mean-pair mPL ↓ | maximum-pair mPL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
    for m,e in [('original',None)]+[(m,e) for m in ['laplace','exponential'] for e in EPS]:
        values=[uget(s,m,e,k)['mean'] for k in UTILITY]
        leaks=[lget(s,'GeoRanker','laplace_limit',m,e,k)['mean'] for k in ['pair_mean','pair_max']]
        text+=f"| {LABELS[m]} | {'—' if e is None else int(e)} | "+' | '.join(f'{v:.4f}' for v in values+leaks)+' |\n'
    s2=uget(s,'laplace',2.,'ssim_full')['mean'];s10=uget(s,'laplace',10.,'ssim_full')['mean']
    d2=uget(s,'laplace',2.,'mse_mask')['mean'];d10=uget(s,'laplace',10.,'mse_mask')['mean']
    l2=lget(s,'GeoRanker','laplace_limit','laplace',2.,'pair_mean')['mean']
    l10=lget(s,'GeoRanker','laplace_limit','laplace',10.,'pair_mean')['mean']
    text+=f'\nLaplace 的 ε 从 2 增至 10 时，整图 SSIM 均值 {s2:.4f} → {s10:.4f}，区域 MSE {d2:.4f} → {d10:.4f}，mean-pair mPL {l2:.4f} → {l10:.4f}。这是同一 draw、同一批图片、相同参照定义下的质量与泄露关系。\n'
    text+='\n## 图的阅读顺序\n\n'
    text+='1. `figures/01_utility_vs_epsilon`：四个面板分别显示整图与区域内的 SSIM/MSE。ε 越大代表噪声越弱。\n'
    text+='2. `figures/02_tradeoff_laplace_reference`：横轴是实测泄露，纵轴是整图 SSIM，理想方向为左上。每个点是一档有限 ε；原图为独立参照点。\n'
    text+='3. `figures/03_tradeoff_uniform_reference`：更换为共同 uniform-limit 参照，检查结论是否依赖参考图。不要把机制自身极限定义出的零点当作保护有效的证据。\n'
    text+='4. `figures/04_tradeoff_region_mse`：以区域内失真衡量质量代价，理想方向为左下。\n'
    text+='5. `figures/05_attackers_and_references`：GeoRanker、GeoCLIP、StreetCLIP；同图像、同 draw，模型分别成图。\n'
    text+='6. `figures/06_three_examples`：雕像、电车、石柱的原图及 Laplace ε=2,6,10。示例展示顺序不影响全 200 张的统计。\n'
    text+='\n## 有限噪声范围内的逐图趋势检查\n\n| 机制 | 指标 | 方向符合预期的图片数 |\n|---|---|---:|\n'
    for r in s['per_image_monotonicity']:
        text+=f"| {LABELS[r['mechanism']]} | {r['metric']} | {r['images_monotone']}/200 |\n"
    text+='\n原图 SSIM=1、MSE=0 作为正确性检查。mask 外零改动只是机制实现校验，不单独当作具有说服力的 utility 成果。\n'
    text+='\n相同 ε 对应相同形式的像素 metric-DP 上界，并不代表相同失真。连线只连接实测设置，不能据此断言在相同质量下某机制全面占优。二维图误差棒是各坐标均值的边际 95% 区间，不是联合 95% 置信区域。\n'
    text+='\n## 核验与下一步\n\n'
    text+=f"完成 {verification['utility_rows']} 个图像版本的 utility，匹配 {verification['joined_rows']} 条模型/参照测量。已逐图对照 2400 条现有 RMSE 记录，MSE 最大差异 {verification['max_rmse_squared_difference']:.3g}；面积分解最大误差 {verification['max_mse_area_identity_error']:.3g}。\n\n"
    text+='下一步先根据这一版选定论文主图和希望保留的质量水平，再用保留的 draw 1、2 检查默认 draw 0 的结论是否稳定。跨机制优劣需同时看共同参照的敏感性，不能只看谁更接近某一种噪声参考。\n\n'
    text+='复现：`python experiments/image_utility/compute.py` 后执行 `python experiments/image_utility/report.py`。完整种子对应在 seed_audit.json，逐图数据在 utility_metrics.jsonl / utility_mpl_joined.jsonl。源码与核验记录保留在独立目录，源实验不变。\n'
    text+='\n参考：[Croft et al., §6.6 像素隐私与质量实验](https://arxiv.org/pdf/2102.11072)；[Wang et al., SSIM 原始论文与实现](https://www.cns.nyu.edu/~lcv/ssim/)。\n'
    return text

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);args=ap.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True);(out/'figures').mkdir(exist_ok=True)
    u,j,ids,verification=verify_and_join(out)
    s=aggregate(u,j,ids);save(out/'summary.json',s)
    quality_fig(s,out)
    trade_fig(s,out,'laplace_limit','02_tradeoff_laplace_reference')
    trade_fig(s,out,'exponential_uniform_limit','03_tradeoff_uniform_reference')
    trade_fig(s,out,'laplace_limit','04_tradeoff_region_mse','mse_mask')
    attackers_fig(s,out);example_fig(u,out)
    (out/'REPORT_zh.md').write_text(report_text(s,verification),encoding='utf8')
    verification['report_script_sha256']=sha(__file__)
    verification['generated_utc']=datetime.now(timezone.utc).isoformat()
    verification['figures_png']=len(list((out/'figures').glob('*.png')))
    save(out/'verification.json',verification)
    with zipfile.ZipFile(out/'image_utility_draw0_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted((out/'figures').glob('*')):z.write(p,p.relative_to(out))
        for name in ['REPORT_zh.md','summary.json','verification.json','seed_audit.json','utility_metrics.jsonl',
                     'utility_mpl_joined.jsonl','computation_summary.json']:
            if (out/name).exists():z.write(out/name,name)
        for p in Path(__file__).parent.glob('*.py'):z.write(p,'scripts/'+p.name)
    print(json.dumps(verification,ensure_ascii=False))

if __name__=='__main__':main()
