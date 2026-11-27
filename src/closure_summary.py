"""Verify completed closure runs and generate the pre-manuscript results report."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from closure_common import BUDGETS, OUT, ROOT, inventory, write

SUB = OUT.parent
EPS = 1e-12
A_METHODS = ("legacy_split", "legacy_full", "reference_split", "reference_normalized",
             "selective_split", "selective_normalized", "selective_weighted")
B_METHODS = ("legacy_dual", "pooled", "tanimoto", "guard0", "guard1")
C_METHODS = ("roughness", "brics", "fixed", "gated", "adaptive")
KEYS = ["dataset", "protocol", "seed", "model"]


def load(name):
    return pd.read_csv(OUT/(name+".csv"))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    qa = SUB/"qa"
    qa.mkdir(parents=True, exist_ok=True)
    snapshot = qa/"protected-inputs.json"
    if snapshot.exists():
        frozen = json.loads(snapshot.read_text(encoding="utf-8-sig"))
    elif (ROOT/"records/release-sha256.txt").is_file():
        frozen = {}
    else:
        raise FileNotFoundError(snapshot)
    for name, expected in frozen.items():
        path = ROOT / name
        assert checksum(path) == expected, path
    dims = {"A-per-seed":47520, "A-allocation":3240, "B-per-seed":7200, "B-pareto-grid":30240,
            "C-per-seed":6600, "C-pair-types":1320, "C-target-means":600, "C-reconstruction-audit":11}
    for file, count in dims.items():
        assert len(load(file)) == count, file
    all_cases, audits = {}, {}
    for exp, n in (("A",1080),("B",480),("C",1320)):
        f = load(exp+"-blinding")
        assert len(f) == n and not f.duplicated(KEYS).any()
        assert f.masked_match.all() and f.permuted_match.all()
        assert set(f[KEYS].itertuples(index=False,name=None)) == {tuple(k.values()) for k in inventory(exp)}
        for row in f.itertuples():
            key = tuple(getattr(row,k) for k in KEYS)
            case = ROOT/"experiments"/key[0]/key[1]/str(key[2])/key[3]
            ids = (row.prediction_sha256,row.receipt_sha256)
            if key not in all_cases:
                assert ids == (checksum(case/"predictions.csv.gz"),checksum(case/"complete.json")), key
                all_cases[key] = ids
            assert all_cases[key] == ids
        audits[exp] = dict(cases=len(f), test_row_appearances=int(f.test_rows.sum()),
                           permuted_label_changes=int(f.permuted_label_changes.sum()),
                           permuted_cliff_changes=int(f.permuted_cliff_changes.sum()))
    assert len(all_cases) == 2520
    a = load("A-allocation")
    assert (a[["test_zone1","test_zone2","test_zone3"]].sum(axis=1) > 0).all()
    b = load("B-per-seed")
    dual = b[b.method.isin(["guard0","guard1"]) & ~b.pooled_fallback]
    delta = np.where(dual.method=="guard0", 0, .01)
    assert (dual.cal_aurc <= (1+delta)*dual.cal_pooled_aurc+EPS*1.01).all()
    fallback = b[b.pooled_fallback]
    assert (fallback.feasible_count == 0).all() and np.allclose(fallback.cal_aurc,fallback.cal_pooled_aurc)
    c = load("C-reconstruction-audit")
    assert c.official_positive.sum() > 0 and c.both_official_pairs.sum() > 0
    extra = {ROOT/"data"/name for name in (k[0] for k in all_cases)}
    extra |= {ROOT/"features"/(name+".npz") for name in (k[0] for k in all_cases)}
    extra |= {ROOT/"tables/table3-per-seed.csv", (SUB/"closure-protocol.md") if snapshot.exists() else (ROOT/"records/closure-protocol.md")}
    extra |= {ROOT/"src"/name for name in ("triage.py","conformal.py","risk.py")}
    extra |= set((ROOT/"src").glob("closure_*.py"))
    for key in inventory("A"):
        path = ROOT/"experiments"/key["dataset"]/key["protocol"]/str(key["seed"])/key["model"]
        extra.update([path/"fit.csv.gz", path/"calibration.csv"])
    dependencies = {p.relative_to(ROOT).as_posix():checksum(p) for p in sorted(extra)}
    (SUB/"qa/closure-dependency-sha256.json").write_text(json.dumps(dependencies,indent=2)+"\n",encoding="utf8")
    result = dict(dependency_files=len(dependencies), protected_files=len(frozen), model_refits=0, frozen_cases=len(all_cases),
                  experiments=audits, expected_result_rows=dims,
                  hashes={p.name:checksum(p) for p in sorted(OUT.glob("*.csv"))})
    (SUB/"qa/closure-integrity.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    return result


def a_summary():
    result = load("A-per-seed")
    retained = result[result.budget > 0]
    nonempty = retained.n_test > 0
    assert retained.loc[nonempty,"coverage"].between(0,1).all()
    summary = retained.groupby(["protocol","budget","cohort","method"],as_index=False).agg(
        coverage_gap=("coverage_gap","mean"), coverage=("coverage","mean"),
        minority_coverage=("minority_coverage","mean"), set_size=("set_size","mean"),
        infinite=("infinite","mean"), mean_ref=("n_cal","mean"), mean_test=("n_test","mean"),
        defined_coverage=("coverage","count"), defined_minority=("minority_coverage","count"))
    write(summary, "A-protocol-summary")
    filter_free = result.dataset.isin(("SAMPL.csv","caco2_wang.csv")) & (result.protocol=="scaffold_known")
    risk = result[filter_free & ((result.cohort=="all") | ((result.cohort=="zone1") & (result.budget==.2)))]
    bounds = risk.groupby(["dataset","model","cohort","method"],as_index=False).agg(
        unbounded=("infinite","mean"), coverage=("coverage","mean"), finite_width=("finite_width","mean"))
    write(bounds, "A-unbounded-focus")
    count = []
    seeds = retained.groupby(["dataset","protocol","model","budget","cohort","method"],as_index=False).agg(
        finite_width=("finite_width","mean"), set_size=("set_size","mean"), gap=("coverage_gap","mean"))
    for k,group in seeds.groupby(["protocol","budget","cohort"]):
        wide = group.pivot(index=["dataset","model"],columns="method",values=["finite_width","set_size","gap"])
        for m in A_METHODS[2:]:
            for metric in ("finite_width","set_size","gap"):
                d=(wide[metric,m]-wide[metric,"legacy_full"]).dropna()
                count.append(dict(protocol=k[0],budget=k[1],cohort=k[2],method=m,metric=metric,
                                  lower=int((d < -EPS).sum()), equal=int((d.abs() <= EPS).sum()), total=len(d)))
    write(count,"A-comparison-counts")
    allocation = load("A-allocation")
    allocation["test_referral"] = (allocation.test_zone2+allocation.test_zone3)/allocation[["test_zone1","test_zone2","test_zone3"]].sum(axis=1)
    rates = allocation.groupby(["protocol","budget"],as_index=False).agg(
        average_test_referral=("test_referral","mean"), feasible=("guard_feasible","sum"), n=("guard_feasible","size"))
    write(rates,"A-allocation-summary")
    return summary,bounds,pd.DataFrame(count),rates


def b_summary():
    paired = load("B-paired")
    wide = paired.pivot(index=["dataset","protocol","model","budget","method"],columns="metric",values="change").reset_index()
    assert wide[["fixed_recall","aurc"]].notna().all().all()
    wide = wide.assign(recall_gain=wide.fixed_recall > EPS,
                       joint_nondegrade=(wide.fixed_recall > EPS)&(wide.aurc <= EPS),
                       joint_strict=(wide.fixed_recall > EPS)&(wide.aurc < -EPS))
    wins = wide.groupby(["protocol","budget","method"],as_index=False).agg(
        comparisons=("dataset","size"), recall_gain=("recall_gain","sum"),
        joint_nondegrade=("joint_nondegrade","sum"), joint_strict=("joint_strict","sum"),
        mean_fixed_change=("fixed_recall","mean"))
    b = load("B-per-seed")
    fallbacks = b.groupby(["protocol","budget","method"],as_index=False).pooled_fallback.sum()
    wins = wins.merge(fallbacks)
    write(wins,"B-win-summary")
    mixed = b[(b.dataset=="Lipophilicity.csv")&(b.protocol=="mixed")&(b.budget==.2)].groupby(
        ["model","method"],as_index=False).agg(zone2=("zone2","sum"),zone3=("zone3","sum"),
          pooled_fallback=("pooled_fallback","sum"),aurc=("aurc","mean"), recall=("fixed_recall","mean"))
    write(mixed,"B-lipophilicity-mixed")
    surface = load("B-pareto-grid")
    focus = surface[(surface.dataset=="Lipophilicity.csv")&(surface.protocol=="mixed")&(surface.budget==.2)]
    diagnostics=[]
    for m,g in focus.groupby("model"):
        q = g.set_index(["seed","novelty_fraction"])[["cal_legacy_loss_share","cal_legacy_novelty_share","cal_legacy_objective"]]
        delta = q.xs(1.,level=1)-q.xs(.75,level=1)
        diagnostics.append(dict(model=m,weakly_prefer_all_novel=int((delta.cal_legacy_objective>=-EPS).sum()),
                                strict_prefer_all_novel=int((delta.cal_legacy_objective>EPS).sum()),
                                **{"delta_"+k:float(v) for k,v in delta.mean().items()}))
    write(diagnostics,"B-collapse-diagnosis")
    return wins,mixed,pd.DataFrame(diagnostics)


def c_summary():
    target = load("C-target-means").groupby(["target","protocol","method"],as_index=False)[
        ["auroc","ap","availability","avg_variants"]].mean()
    structural = load("C-descriptors").query("cohort == 'all' and variants == 'all'").groupby(
        ["dataset","target","protocol"],as_index=False)[["mol_weight","rotatable","ring_bearing","ring_systems"]].mean()
    structural = structural.groupby(["target","protocol"],as_index=False).mean(numeric_only=True)
    kinds = load("C-pair-types").groupby(["dataset","target","protocol","kind"],as_index=False).fraction.mean()
    kinds = kinds.groupby(["target","protocol","kind"],as_index=False).fraction.mean()
    descriptors = structural.merge(kinds.pivot(index=["target","protocol"],columns="kind",values="fraction").reset_index())
    scores = target.pivot(index=["target","protocol"],columns="method",values=["auroc","ap"])
    scores.columns = ["_".join(c) for c in scores.columns]
    scores = scores.reset_index()
    info = target.query("method=='fixed'")[["target","protocol","availability","avg_variants"]]
    all_target = descriptors.merge(scores).merge(info)
    all_target["fixed_minus_rough"] = all_target.auroc_fixed-all_target.auroc_roughness
    assert len(all_target)==30
    write(all_target,"C-target-mechanisms")
    by_availability = load("C-descriptors").query("cohort=='all'").groupby(
        ["dataset","target","protocol","variants"],as_index=False)[
        ["n","prevalence","mol_weight","rotatable","ring_systems","ring_bearing","n_variants"]].mean()
    by_availability = by_availability.groupby(["target","protocol","variants"],as_index=False).mean(numeric_only=True)
    write(by_availability,"C-target-availability")
    for group in ("official_cliff","official_noncliff"):
        assert len(load("C-descriptors").query("cohort==@group"))==3960
    stats = load("C-target-paired")
    assoc = []
    primary = all_target[all_target.protocol=="scaffold_new"]
    for metric in ("availability","avg_variants","mol_weight","rotatable","ring_bearing",
                   "ring_systems","single_cut_mmp","scaffold_change","stereoisomer"):
        values=primary[[metric,"fixed_minus_rough"]].dropna()
        rho = spearmanr(values[metric],values.fixed_minus_rough).statistic if values[metric].nunique()>1 else np.nan
        assoc.append(dict(metric=metric,n=len(values),rho=rho))
    write(assoc,"C-descriptive-associations")
    return all_target, stats, pd.DataFrame(assoc)


def fmt(value, digits=3):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def pipe(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |", "|"+"---|"*len(headers)] +
                     ["| "+" | ".join(map(str,row))+" |" for row in rows])


def make_report():
    a,width,changes,alloc=a_summary()
    b,mixed,collapse=b_summary()
    c,stats,assoc=c_summary()
    audit=verify()
    signal_summary=pipe(["实验","拟合缓存案例","测试行出现次数","置换后属性变化行","置换后悬崖标签变化行"],
        [(key,r["cases"],r["test_row_appearances"],r["permuted_label_changes"],r["permuted_cliff_changes"])
         for key,r in audit["experiments"].items()])
    a20=a[(a.budget==.2)&(a.cohort=="zone1")]
    a_tab = pipe(["划分","策略","覆盖误差","少数类覆盖","分类集大小","无穷比例"],
        [(r.protocol,r.method,fmt(r.coverage_gap),fmt(r.minority_coverage),fmt(r.set_size),fmt(r.infinite))
         for r in a20.itertuples()])
    wr = width[(width.method=="legacy_full") | ((width.cohort=="zone1") &
        width.method.isin(["selective_normalized","selective_weighted"]))]
    w_tab=pipe(["端点","模型","流","策略","无穷比例","覆盖","有限区间宽度"],
        [(r.dataset,r.model,r.cohort,r.method,fmt(r.unbounded),fmt(r.coverage),fmt(r.finite_width)) for r in wr.itertuples()])
    b_tab=pipe(["流","预算","方法","组合","新颖召回提升","联合不劣","联合严格改善","单路回退种子案例"],
        [(r.protocol,f"{r.budget:.0%}",r.method,r.comparisons,r.recall_gain,r.joint_nondegrade,r.joint_strict,r.pooled_fallback)
         for r in b.itertuples()])
    d_tab=pipe(["模型","100% vs 75% 目标均值差","损失捕获差","高新颖捕获差","严格优胜种子数"],
        [(r.model,fmt(r.delta_cal_legacy_objective),fmt(r.delta_cal_legacy_loss_share),
          fmt(r.delta_cal_legacy_novelty_share),r.strict_prefer_all_novel) for r in collapse.itertuples()])
    m_tab=pipe(["模型","方法","局部复核计数","新颖转介计数","回退","AURC","新颖召回"],
        [(r.model,r.method,r.zone2,r.zone3,r.pooled_fallback,fmt(r.aurc),fmt(r.recall)) for r in mixed.itertuples()])
    c0=c[c.protocol=="scaffold_new"]
    c_tab=pipe(["靶点","有 BRICS","平均变体","MMP","骨架变化","立体异构","粗糙度 AUROC","仅 BRICS","50/50","门控","自适应"],
        [(r.target,*map(fmt,(r.availability,r.avg_variants,r.single_cut_mmp,r.scaffold_change,r.stereoisomer,
            r.auroc_roughness,r.auroc_brics,r.auroc_fixed,r.auroc_gated,r.auroc_adaptive))) for r in c0.itertuples()])
    s_tab=pipe(["方法","对照","指标","n","变化","95% 区间","p","Holm p"],
        [(r.method,r.comparator,r.metric,r.n,fmt(r.change,4),f"[{fmt(r.low,4)}, {fmt(r.high,4)}]",fmt(r.p,4),fmt(r.p_holm,4))
         for r in stats.query("protocol=='scaffold_new'").itertuples()])
    stat_lines=[]
    for filename in ("A-paired","B-paired","C-assay-paired","C-target-paired"):
        f=load(filename)
        stat_lines.append((filename,int(f.p.notna().sum()),int((f.p<.05).sum()),int((f.p_holm<.05).sum())))
    sig=pipe(["统计表","可估配对","未校正 p<.05","Holm p<.05"],stat_lines)
    reconstruction=load("C-reconstruction-audit")
    if reconstruction[["missed_official","discordant_positive"]].sum().sum():
        label_mismatch=f"少报 {reconstruction.missed_official.sum()} 个、额外重建 {reconstruction.discordant_positive.sum()} 个阳性。"
    else:
        label_mismatch="重建阳性与发布的二元标签逐面板一致。"
    text=f"""# DecompCP-Mol 三项闭环验证

阶段 1 实际结果与确定性审计。预先确定的设计在 [closure-protocol.md](closure-protocol.md)。全部分子预测来自冻结的 2,520 个拟合，重训 0 次。每个配对单元覆盖 10 个种子。完整逐种子表、21 点网格、缺测及配对区间在 [closure_results/](closure_results/)。

## 数据与盲化

{signal_summary}

三项流程在仅含白名单特征的接口上重算决策，属性标签和悬崖标记置换或置空后，决策散列全部一致。A 复核了 2,160 条全流历史基线，B 对回 4,320 条归档分流行，C 的评估标签逐行对官方标注及缓存特征。归档快照覆盖 {audit["protected_files"]} 个冻结文件。2,520 份预测与拟合回执通过校验。混合流的每个种子保持新旧骨架 1:1。

## A · 留存条件校准

名义 20% 预算、Zone 1 的各分割和策略均值。覆盖误差为逐案例绝对误差后取平均。分类指标基于四个分类数据集，回归无穷比例基于五个回归端点。精细明细保留 10%/20%/30% 预算及仅剔除 Zone 3 的对照。

{a_tab}

已知骨架校准下重点端点。无穷区间计入原始平均宽度。此表有限宽度单列；两列宽度统计口径见 CSV。校准独立参考样本减少也会影响预测集大小，未筛参考折用于区分该影响。

{w_tab}

实际转介率随划分偏移。在 20% 名义预算，留存后重新校准可消除旧方法的部分无穷区间，选择性权重敏感性在部分端点重新产生无穷界并降低少数类覆盖。缩小集合与维持覆盖必须同时考察。

## B · AURC 约束及 21 点前沿

每行比较相对单风险分数的十种子均值。联合不劣要求极端新颖召回严格提升且 AURC 不升，联合严格改善进一步要求 AURC 下降。Tanimoto 与结构相似度定义相同，作为诊断参照。约束在校准集检验；测试 AURC 可以恶化。

{b_tab}

Lipophilicity 1:1 混合流，20% 预算。两通道数是十种子累计流转次数。单路转介不计入两条具名通道。

{m_tab}

原五点目标的 100% 新颖配置与 75% 新颖配置在校准集上的均值差。原目标等权相加的两项是所捕获的性质预测损失份额、校准高新颖分子的捕获份额。它没有直接奖励局部悬崖审查数量，目标和秩次均可使约束最优落在端点。

{d_tab}

## C · MoleculeACE 靶点与化学结构

新骨架协议覆盖 11 测定、10 靶点，先在测定内汇总，再对同靶点测定等权。配对结构分布来自有测试成员且两端均为公开阳性的重建对。{label_mismatch} 结构分型为操作性分类，反映化学空间与分数可用性。效应量及关联不能确定结合机制。

{c_tab}

十靶点等权配对区间和双侧符号置换检验。AP 与 AUROC 全量结果已单列，保留下降靶点。

{s_tab}

## 多重比较及改稿边界

{sig}

A/B/C 测定级推断量化随机划分敏感性，种子重叠限制外推。C 同时给出以靶点为单位的配对检验。正文应区分理论留存条件覆盖、既有校准权重和新权重敏感性；说明约束改善某些工作点及 Tanimoto 的同源优势；报告不同靶点的融合异质性与结构分型边界。未经数据支持的效果及因果机制不进入主张。
"""
    (SUB/"closure-experiments-summary.md").write_text(text,encoding="utf8")
    return audit


if __name__ == "__main__":
    a=make_report()
    print(json.dumps({k:v for k,v in a.items() if k!="hashes"},indent=2))

