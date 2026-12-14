"""Builds experiments/hardtemp_v1/notebooks/report.ipynb. Run from the repo root (results copied from the server)."""
import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md("""# hardtemp_v1:同题错误答案项用更低的温度

## 思路

objptr_geo_v1 能找到物体(指中率 71%),场景 token 里有物体深度(R² 0.56–0.70),但回答相对方向仍不依赖场景。剩下的解释是训练信号太弱:

- 同一道题的正确答案和错误答案,目标向量几乎相同(相似度约 0.98),差的长度约 0.2;不相关的两个答案约 1.4。
- 温度 0.07 时,即使预测恰好等于正确答案的向量,分数也只比错误答案高 0.02 / 0.07 = 0.29。
- objptr_geo_v1 训练结束时,同题错误答案项的 loss 约 0.93,正确率约 50%。

**做法**:同题错误答案的两项(长句、短答案)温度从 0.07 改为 0.02(`train.hard_temperature`),分数差放大 3.5 倍。InfoNCE 仍是 0.07。其余与 objptr_geo_v1 相同:数据、步数、模型、初始权重、每卡 16 行 × 6 张卡。

**判据**:VSI-Bench 相对方向的 真场景 − 换场景 是否大于 0。

## 结果

- **相对方向仍不依赖场景**:test 37.1(真)/ 36.5(换)。判据未达到。
- **同题错误答案项没有学得更好**:训练末段 loss 0.95 对 0.93,正确率 50.8% 对 50.5%;验证集曲线与 objptr_geo_v1 重合(第 4 节)。温度降了 3.5 倍而 loss 不变,说明模型给出的相似度差距相应变小了,而不是分得更清。
- **留出集持平**:长句 49.4 对 49.2,短答案 42.9 对 44.5。
- **VSI-Bench 4 任务平均下降**:test 34.0 对 41.0,debiased 31.2 对 39.3。下降来自相对距离(−7.6)、路线规划(−15.6,90 题)、出现顺序(−4.7)。留出集没有对应的下降,单个种子,原因未查。

换场景使用修正后的题目顺序(`experiments/scneg_v1/data`)。"""),
code("""import json
import pandas as pd
load = lambda path: json.load(open(path))
H, G = load("../results/eval_final.json"), load("../results/objptr_geo_v1.json")
RUNS = {"hardtemp_v1": H, "objptr_geo_v1": G}
MODES = {"real": "真场景", "shuffled": "换场景", "zero": "全零场景"}
MC = {"相对距离": ["object_rel_distance"],
      "相对方向": ["object_rel_direction_easy", "object_rel_direction_medium", "object_rel_direction_hard"],
      "路线规划": ["route_planning"], "出现顺序": ["obj_appearance_order"]}

def tasks(res, split):
    mc = res[f"vsibench_{split}_posed_f8"]
    out = {t: sum(100 * mc["type/" + k] for k in ks) / len(ks) for t, ks in MC.items()}
    return {**out, "4 任务平均": sum(out.values()) / 4}"""),
md("""## 1 VSI-Bench 选择题(按占位 token 读)

test 1,845 题,debiased 811 题。4 任务平均:"""),
code("""pd.DataFrame({f"{split} {label}": {name: tasks(r[mode], split)["4 任务平均"] for name, r in RUNS.items()}
              for split in ("test", "debiased") for mode, label in MODES.items()}).T.round(1)"""),
md("""按任务,test:"""),
code("""pd.DataFrame({f"{name} {MODES[m]}": tasks(r[m], "test") for name, r in RUNS.items() for m in MODES}).round(1)"""),
md("""按任务,debiased:"""),
code("""pd.DataFrame({f"{name} {MODES[m]}": tasks(r[m], "debiased") for name, r in RUNS.items() for m in MODES}).round(1)"""),
md("""## 2 留出集(6,786 题,训练没见过的场景)

长句按题目平均读,短答案按占位 token 读。"""),
code("""def holdout(res, reading):
    return {MODES[m]: 100 * res[m]["holdout"][f"{reading}/all"]["acc"] for m in MODES}
df = pd.DataFrame({f"{name} {label}": holdout(r, reading) for name, r in RUNS.items()
                   for reading, label in (("long", "长句"), ("short", "短答案"))}).T
df["真 − 换"] = df["真场景"] - df["换场景"]
df["随机"] = 100 * G["real"]["holdout"]["long/all"]["chance"]
df.round(1)"""),
md("""按题型,真场景 / 换场景(ht = hardtemp_v1,geo = objptr_geo_v1):"""),
code("""keys = [k.split("/", 1)[1] for k in G["real"]["holdout"] if k.startswith("long/") and k.count("/") == 2]
cell = lambda r, k: f'{100 * r["real"]["holdout"][k]["acc"]:.1f} / {100 * r["shuffled"]["holdout"][k]["acc"]:.1f}'
pd.DataFrame({"ht 长句": {k: cell(H, "long/" + k) for k in keys}, "geo 长句": {k: cell(G, "long/" + k) for k in keys},
              "ht 短答案": {k: cell(H, "short/" + k) for k in keys}, "geo 短答案": {k: cell(G, "short/" + k) for k in keys},
              "随机": {k: round(100 * G["real"]["holdout"]["long/" + k]["chance"], 1) for k in keys},
              "题数": {k: G["real"]["holdout"]["long/" + k]["rows"] for k in keys}})"""),
md("""## 3 训练时的同题错误答案项(最后 500 步的平均)"""),
code("""def rows(path):
    return [json.loads(l) for l in open(path)]
h, g = rows("../results/hardneg_log.jsonl"), rows("../results/objptr_geo_v1_hardneg_log.jsonl")
cols = {"hard_loss": "长句 loss", "hard_acc": "长句正确率", "short_hard_loss": "短答案 loss", "short_hard_acc": "短答案正确率", "ptr_l2_acc": "指中率"}
tail = lambda L: pd.DataFrame([r for r in L if "hard_loss" in r and r["step"] > 6370])[list(cols)].mean()
pd.DataFrame({"hardtemp_v1(温度 0.02)": tail(h), "objptr_geo_v1(温度 0.07)": tail(g)}).rename(index=cols).round(3)"""),
md("""## 4 验证集曲线

同题错误答案的正确率(%)和占位符指中率(%)。"""),
code("""val = lambda L: pd.DataFrame([r for r in L if "val_hard_acc" in r]).set_index("step")
names = {"val_hard_acc": "长句", "val_short_hard_acc": "短答案", "val_ptr_l2_acc": "指中率"}
(100 * pd.concat({"hardtemp_v1": val(h)[list(names)].rename(columns=names), "objptr_geo_v1": val(g)[list(names)].rename(columns=names)}, axis=1)).round(1).iloc[1::2]"""),
md("""## 5 结论

1. 只降低同题错误答案项的温度,没有让模型更好地区分同题的对错答案,相对方向仍不依赖场景。
2. loss 数值不变而温度降了 3.5 倍,意味着模型把预测与对错答案的相似度差距缩小了同样的倍数。放大分数的倍数不等于增加了有用的信号:在目标向量几乎重合的情况下,模型仍然没有学到用场景区分它们。
3. VSI-Bench 总分下降 7–8 个点而留出集持平。可能是低温度使预测更贴近训练题的答案分布、迁移变差,也可能是单个种子的波动;两者没有区分。
4. 目标端还没试的一条:让 Y-encoder 把同题的对错答案分开(提高它的学习率倍数),改变目标空间本身。

**文件**:分支 `hardtemp`(从 `objptr_geo` 分出);代码 `jepa3d/trainer.py`、`jepa3d/train.py`(`train.hard_temperature`);配置 `jepa3d/configs/hardtemp_v1.yaml`;服务器结果 `experiments/hardtemp_v1/results/eval_final.json`;checkpoint `experiments/hardtemp_v1/ckpt/final.pt`(14.9 GB)。过拟合作业 14428,训练作业 14429(5 小时 44 分,6 张卡,每卡约 63.5 GB)。"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "experiments/hardtemp_v1/notebooks/report.ipynb")
