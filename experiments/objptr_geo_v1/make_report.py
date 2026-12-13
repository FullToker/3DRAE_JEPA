"""Builds experiments/objptr_geo_v1/notebooks/report.ipynb. Run from the repo root (results copied from the server)."""
import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md("""# objptr_geo_v1:dino.txt 与 3DRAE 的场景 token 并用

## 思路

到目前为止,没有模型回答相对方向时依赖场景:换一个房间,答案不变。此前查到两件事,分别在两类模型上:

| | 编码器 | 能找到物体 | 场景 token 里有物体深度 |
|---|---|---|---|
| objptr_ans_v1 | dino.txt | 能,占位符指中率 71% | 几乎没有(探针 R² 0.22) |
| hardneg_v1、anstok_v1 | 3DRAE | 不能,token 没有格子可指 | 有(探针 R² 0.64–0.70) |

判断"A 在 B 的左前方"两样都要。按规则从占位符的指向计算方向:没有深度 60–63%,加真实深度 92%(tri_direction)。

**做法**:两种 token 一起送进 predictor(`jepa3d/x_encoder_both.py`)。前 712 个是 dino.txt 的(与 objptr_ans_v1 相同,占位符照旧指向它们),后 1,032 个是 3DRAE 的。其余与 objptr_ans_v1 相同:数据、步数、loss、初始权重。没有额外的深度输入。

**判据**:VSI-Bench 相对方向的 真场景 − 换场景 是否第一次大于 0。

**与 objptr_ans_v1 不同的一处设置**:1,744 个场景 token 在每卡 32 行时显存不够,改为每卡 16 行、6 张卡(原 32 行、3 张卡)。每步总行数(96)、步数、更新次数不变;短答案的 InfoNCE 在单卡内计算,从 32 行变为 16 行。

## 结果

- **相对方向仍不依赖场景**:test 37.4(真)/ 37.9(换)/ 36.7(零)。判据未达到。
- **4 任务平均**:test 41.0 对 39.7,debiased 39.3 对 37.3。每个任务 90–620 题,这个差在噪声范围内。
- **相对距离、出现顺序**各高约 3 个点,换场景后下降。
- **留出集**持平(长句 49.2 对 49.4,短答案 44.5 对 43.6);占位符指中率 71.3% 对 70.5%。
- **空间想象(相机视角)**在留出集上出现 4–6 个点的场景差距(objptr_ans_v1 上没有)。1,000 题,单个种子,只算迹象。
- **深度在新模型的场景 token 里**(第 3 节):探针中位误差 0.35–0.45 m,R² 0.56–0.70,与纯 3DRAE 的模型相同(objptr_ans_v1:0.56–0.59 m,R² 0.21–0.24)。信息给到了,模型没有用它回答方向。

换场景使用修正后的题目顺序(`experiments/scneg_v1/data`,每道题换到别的房间)。"""),
code("""import json
import pandas as pd
load = lambda path: json.load(open(path))
G, A, T = load("../results/eval_final.json"), load("../results/objptr_ans_v1.json"), load("../results/anstok_v1.json")
RUNS = {"objptr_geo_v1": G, "objptr_ans_v1": A, "anstok_v1": T}
MODES = {"real": "真场景", "shuffled": "换场景", "zero": "全零场景"}
MC = {"相对距离": ["object_rel_distance"],
      "相对方向": ["object_rel_direction_easy", "object_rel_direction_medium", "object_rel_direction_hard"],
      "路线规划": ["route_planning"], "出现顺序": ["obj_appearance_order"]}

def tasks(res, split):
    mc = res[f"vsibench_{split}_posed_f8"]
    out = {t: sum(100 * mc["type/" + k] for k in ks) / len(ks) for t, ks in MC.items()}
    return {**out, "4 任务平均": sum(out.values()) / 4}"""),
md("""## 1 VSI-Bench 选择题(按占位 token 读)

带位姿的 ScanNet / ScanNet++ 部分:test 1,845 题,debiased 811 题。4 任务平均:"""),
code("""pd.DataFrame({f"{split} {label}": {name: tasks(r[mode], split)["4 任务平均"] for name, r in RUNS.items()}
              for split in ("test", "debiased") for mode, label in MODES.items()}).T.round(1)"""),
md("""按任务,test:"""),
code("""pd.DataFrame({f"{name} {MODES[m]}": tasks(r[m], "test") for name, r in RUNS.items() if name != "anstok_v1" for m in MODES}).round(1)"""),
md("""按任务,debiased:"""),
code("""pd.DataFrame({f"{name} {MODES[m]}": tasks(r[m], "debiased") for name, r in RUNS.items() if name != "anstok_v1" for m in MODES}).round(1)"""),
md("""## 2 留出集(6,786 题,训练没见过的场景)

长句按题目平均读,短答案按占位 token 读。"""),
code("""def holdout(res, reading):
    return {MODES[m]: 100 * res[m]["holdout"][f"{reading}/all"]["acc"] for m in MODES}
df = pd.DataFrame({f"{name} {label}": holdout(r, reading) for name, r in RUNS.items()
                   for reading, label in (("long", "长句"), ("short", "短答案"))}).T
df["真 − 换"] = df["真场景"] - df["换场景"]
df["随机"] = 100 * G["real"]["holdout"]["long/all"]["chance"]
df.round(1)"""),
md("""按题型,真场景 / 换场景:"""),
code("""keys = [k.split("/", 1)[1] for k in G["real"]["holdout"] if k.startswith("long/") and k.count("/") == 2]
cell = lambda r, k: f'{100 * r["real"]["holdout"][k]["acc"]:.1f} / {100 * r["shuffled"]["holdout"][k]["acc"]:.1f}'
pd.DataFrame({"geo 长句": {k: cell(G, "long/" + k) for k in keys}, "ans 长句": {k: cell(A, "long/" + k) for k in keys},
              "geo 短答案": {k: cell(G, "short/" + k) for k in keys}, "ans 短答案": {k: cell(A, "short/" + k) for k in keys},
              "随机": {k: round(100 * G["real"]["holdout"]["long/" + k]["chance"], 1) for k in keys},
              "题数": {k: G["real"]["holdout"]["long/" + k]["rows"] for k in keys}})"""),
md("""占位符是否指中物体(留出集 8,439 个物体名;init 是未训练时 dino.txt 自己的选择):"""),
code("""pd.DataFrame({name: {"指中率 %": 100 * r["real"]["pointer"]["all"]["l2_acc"], "未训练 %": 100 * r["real"]["pointer"]["all"]["init_acc"],
                     "到物体中心的距离 m": r["real"]["pointer"]["all"]["l2_error_m"]} for name, r in RUNS.items() if "pointer" in r["real"]}).round(2)"""),
md("""## 3 深度探针:物体深度在不在场景 token 里

模型冻结。给定物体中心在某一视角里的射线,一个小的注意力模块读 predictor 某一层的场景 token,预测物体到相机的距离(`jepa3d/tools/depth_probe_ray.py`)。训练场景 1,591 个(21,188 个物体名),测试场景 96 个(8,439 个),无重叠。

- 表中为距离的中位误差(米)和 R²。第 0 层是编码器输出。
- 参照:只猜中位数 0.71 m;把场景 token 换成别的场景(只剩射线)0.67–0.70 m,R² 约 0。
- 限制:单个种子,探针训练 6 轮未做早停;射线来自物体的真实像素位置,不是模型自己的指向。"""),
code("""import os
probes = {n: load(f"../results/ray_{n}.json") for n in ("hardneg_v1", "anstok_v1", "objptr_ans_v1", "objptr_geo_v1")
          if os.path.exists(f"../results/ray_{n}.json")}
enc = {"hardneg_v1": "3DRAE", "anstok_v1": "3DRAE", "objptr_ans_v1": "dino.txt", "objptr_geo_v1": "dino.txt + 3DRAE"}
pd.DataFrame({f"{n}({enc[n]})": {f"第 {k} 层": f'{p["real"]["median_m"]:.2f} m / {p["real"]["r2"]:.2f}' for k, p in d["probes"].items()}
              | {"换场景对照": " – ".join(f"{x:.2f}" for x in (min(p["floor"]["median_m"] for p in d["probes"].values()),
                                                            max(p["floor"]["median_m"] for p in d["probes"].values()))) + " m"}
              for n, d in probes.items()})"""),
md("""## 4 训练过程

验证集上同题错误答案的准确率(%)和占位符指中率(%)。"""),
code("""def val(path):
    rows = [json.loads(l) for l in open(path)]
    return pd.DataFrame([r for r in rows if "val_hard_acc" in r]).set_index("step")
g, a = val("../results/hardneg_log.jsonl"), val("../results/objptr_ans_v1_hardneg_log.jsonl")
cols = {"val_hard_acc": "长句", "val_short_hard_acc": "短答案", "val_ptr_l2_acc": "指中率"}
(100 * pd.concat({"objptr_geo_v1": g[list(cols)].rename(columns=cols), "objptr_ans_v1": a[list(cols)].rename(columns=cols)}, axis=1)).round(1).iloc[1::2]"""),
md("""## 5 结论

1. 把 3DRAE 的 token 加进来,模型同时具备了"找到物体"(指中率 71%)和"场景 token 里有深度"(R² 0.56–0.70)两个条件,但相对方向的回答仍然不随场景变化。
2. 这与 E1 的结果一致(直接给真实 3D 位置,嵌入目标也学不会方向,分类目标能学会):方向题的瓶颈在训练目标,不在编码器提供的信息。"信息不在"这个解释现在可以排除。
3. 总分的小幅上升(test +1.3,debiased +2.0)来自相对距离和出现顺序,单个种子下不能确认。
4. 空间想象(相机视角)第一次出现场景差距,值得用第二个种子确认。

**未做**:第二个随机种子;MMSI-Bench;模型自己的指向作为探针输入。

**文件**:分支 `objptr_geo`;代码 `jepa3d/x_encoder_both.py`、`jepa3d/model.py`(`rae.encoder: dinotxt_3drae`);配置 `jepa3d/configs/objptr_geo_v1.yaml`;服务器结果 `experiments/objptr_geo_v1/results/eval_final.json`、`experiments/depth_probe/results/ray_objptr_geo_v1.json`;checkpoint `experiments/objptr_geo_v1/ckpt/final.pt`(14.9 GB)。训练作业 14418(5 小时 42 分,6 张卡,每卡约 63.5 GB)。"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "experiments/objptr_geo_v1/notebooks/report.ipynb")
