# 黄金三章 · Golden First Three

> **一个起点签约作家的开篇方法论，被蒸馏进了 27B 模型。**
> `217M 可训练参数` · `415MB LoRA adapter` · `只教一件事：怎么写出让人停不下来的开头`

**[⬇️ 模型下载（魔搭 ModelScope）](https://modelscope.cn/models/giaoimgiao/g3v2-step200)** · **[训练曲线](#训练曲线)** · **[快速开始](#快速开始)**

---

## 为什么是「黄金三章」

任何小说作者，只要会写三章，就会写长篇。

因为读者只给你三章的耐心。所有创意、所有最高笔力，几乎都压在这三章里——它们决定读者点不点进来、追不追下去、记不记得你。

这个模型**不学任何一本书的文风**。

一千本不同的书里，没有统一文风可学。它学的是**判断力**：

- 第一句话凭什么让人停下来
- 伏笔埋在哪里、什么时候收
- 世界观怎么在三章之内只露出冰山一角，却让人相信海面下还有整座山
- 主角怎么让读者在同一秒里既觉得陌生、又想跟着走下去

> 一个模型不可能背下 342 本书。
> 但如果它学会了判断「什么开头能留住人」，它就永远不需要背。

---

## 它做的不是续写，是构思

给定**剧情简介 + 人物关系**，模型先输出约 1200 token 的构思，再落笔三章正文。

| 步骤 | 要解决的问题 |
|---|---|
| **1. 注意力钩子** | 开篇第一句/第一个画面，凭什么让手指停下 |
| **2. 主角身份** | 把身份信息藏进窘境里，让读者跟着主角一起懵 |
| **3. 世界观** | 用冲突和对话露出规则，不用旁白背书 |
| **4. 短期冲突** | 前三章必须有一个「天亮之前」级别的具体危机 |
| **5. 长期期待** | 埋一条让人想追下去的长线，而不是一次性爽完 |

### 真实输出（think 片段）

> 首先第一步也是必须的，先吸引读者注意力——我要让开篇第一句话就带着那种"我已经死了但我还在动"的荒诞感和紧迫感，用主角刚咽气却被一巴掌拍醒的场景当钩子……这个注意力钩子就是**濒死后被仇人扇醒的屈辱瞬间**，因为反差太强烈了。
>
> 第二步快速交代主角身份。我准备用他醒来后脑子里那套混乱记忆来带出他是谁——原身是个魔教少主、爹妈早没了、从小被他姨母养大的小可怜。关键是要让这个身份信息藏在他对周围环境的陌生和恐惧里，不要干巴巴地介绍……
>
> 第三步快速铺垫世界观。这个世界观亮点我得抓住**魔教内部那种扭曲的亲情关系网**——姨妈不是亲娘却把他当儿子养大，结果养大了又恨得要死，这种拧巴的关系才是真正有意思的地方。

然后才写正文：

> 【第1章】开局就是地狱难度？
> "唔！"
> 陈青山猛地睁开眼睛，只觉得自己的脑袋一阵剧痛。
> 仿佛是被什么重物狠狠砸了一下似的。

---

## 训练配方（全公开）

| 项 | 值 |
|---|---|
| 基座 | Qwen3.8-27B（FP8，加载时反量化为 bf16） |
| 方法 | LoRA · PEFT |
| rank / alpha | 32 / 64（scale = 2.0） |
| target_modules | q/k/v/o_proj, gate/up/down_proj, in_proj_qkv, in_proj_z, out_proj（10 类，不含视觉塔） |
| 可训练参数 | **217,579,520**（占基座 0.789%） |
| 语料 | 342 部头部作品的开篇三章，结构化拆解为 `system / user / think / answer` |
| 序列长度 | 10300 |
| 轮数 / batch | 3 epoch，ACCUM=4，86 步/epoch，total_steps = 258 |
| 学习率 | 1e-4，OneCycleLR（pct_start=0.05，余弦退火至 0） |
| 优化器 | AdamW(betas=(0.9, 0.95), weight_decay=0.0) |
| 硬件 / 速度 | 单卡 RTX PRO 6000 Blackwell 95GB，约 95 s/step |

`think` 段 p50 = 1241 token，正文（三章）p50 = 7269 token。模型真正在学的是**「先想清楚，再动笔」**这条链路。

---

## 训练曲线

![loss](loss_compare_v2_vs_g3v2.png)

- 橙线：本次复刻（每步 4 条样本的平均 loss）
- 蓝线：上一代（每步只记最后 1 条样本，抖动天然是 4 条平均的约 2 倍：`stdev 0.3847 / 0.1965 ≈ √4`）
- 两条曲线在 step 100 之后基本重合，epoch1 均值只差 0.019

> 本仓库为 **checkpoint-200 / 258 步（77.5%）**。训练因算力机时中断在第 215 步——不是收敛问题，是钱的问题。就这 200 步，已经能稳定产出五步构思 + 三章正文。

---

## 快速开始

```bash
pip install modelscope peft transformers accelerate
```

```python
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
from transformers.utils.quantization_config import FineGrainedFP8Config
from peft import PeftModel
from modelscope import snapshot_download

BASE = "Qwen/Qwen3.8-27B-FP8"
ADAPTER = snapshot_download("giaoimgiao/g3v2-step200")

tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    BASE, quantization_config=FineGrainedFP8Config(dequantize=True),
    dtype=torch.bfloat16, device_map={"": "cuda:0"},
)
model = PeftModel.from_pretrained(model, ADAPTER).eval()
```

### 三个必须知道的坑

1. **`reasoning_effort="medium"` 必须显式传。**
基座官方模板在 `enable_thinking=True`（或不传）时默认走 `xhigh`，会往 system 里注入一段英文提示（*"Reasoning effort is set to xhigh…"*），而本 LoRA 训练时没有这段——不传就与训练分布不一致。`medium` 档恰好等价于「不注入」。

2. **`max_new_tokens` 至少 4096，建议 6000。**
think 约 1200 token，三章正文 p50 约 7269 token。给 1024 会直接把正文截断——很多人第一次试会觉得"没效果"，其实是长度不够。

3. **采样建议** `temperature=0.8, top_p=0.9, repetition_penalty=1.1~1.12`，可加 `no_repeat_ngram_size=4`。

显存：FP8 反量化后约 **51.8GB**。

---

## 已知局限

- 只训到 200 / 258 步（77.5%），未跑完第三轮。
- 学的是**构思框架**，不是任何特定作者的文风；训练分布外的题材（硬科幻、纯文学）构思质量会下降。
- 只训练文本通道，不含视觉塔，不适用多模态。
- 输出仍是「网文开篇」范式。它不是文学奖评委，它是一个懂读者在哪一行会划走的写手。

---

## 关于作者

起点签约作家。

做这个模型的出发点很朴素：**写作最难的不是文笔，是判断——判断读者会在哪一行失去耐心。**

大模型不缺文笔，缺的是这种判断力。所以我用 342 个已经被市场验证过的开头，去教它这件事。

只花了 217M 参数，和一次失败两次成功的训练。

---

**如果它帮你写出了第一章，欢迎点个 ⭐。**
