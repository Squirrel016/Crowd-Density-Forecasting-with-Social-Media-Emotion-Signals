# 情绪分析模型技术说明（论文参考文档）

> **文档目的**：本文件系统整理本研究中用于日语社交媒体情绪分析的两个预训练模型，
> 涵盖其技术谱系、架构、训练数据、微调方式、输出形式、评价与局限。内容按研究生学位论文
> 常见的写作维度组织，可直接作为「相关工作 / 方法 / 局限」章节的素材来源。
>
> ⚠️ **使用提醒**：文末第 11 节列出了**需要你在定稿前亲自核实的数字型细节**（参数量、语料规模、
> 精度指标等）。这些应以各模型的**官方 Model Card / 原始论文**为准，不要直接照抄本文的约数。

---

## 1. 在本研究中的定位

本研究探究「社交媒体上的情绪因素是否能提升人群拥挤度预测模型的性能」。技术路线为：

```
日语推文（Apify 采集）
     │
     ▼
[情绪分析模型]  ← 本文档对象
     │  逐条推文 → 情绪分数
     ▼
按 (站点, 小时) 聚合 → 情绪时序特征
     │
     ▼
并入基于 LSTM 的人群拥挤度预测基准模型 → 消融对比
```

情绪分析模型在此充当**特征抽取器（feature extractor）**：把非结构化的日语文本转换为可量化、可对齐到时间轴的情绪信号。本研究不训练新的情绪模型，而是采用**现成的、已在公开日语情绪语料上微调的预训练模型**，以保证可复现性并聚焦于「情绪→拥挤度」这一核心研究问题。

本研究刻意选用**两个互补的模型**，以对比不同情绪表示对预测性能的影响：

| 编号 | 模型 | 情绪表示 | 维度 |
|---|---|---|---|
| M1 | `llm-book/bert-base-japanese-v3-wrime-sentiment` | 情感极性（正/负） | 1 |
| M2 | `patrickramos/bert-base-japanese-v2-wrime-fine-tune` | Plutchik 8 情绪强度 | 8（writer） |

---

## 2. 技术谱系总览

两个模型同源，均为「日语 BERT 底座 + WRIME 情绪语料微调」，区别在于微调任务与输出：

```
Transformer 架构 (Vaswani et al., 2017)
        │
        ▼
BERT 预训练范式 (Devlin et al., 2019)
        │
        ▼
东北大学日语 BERT 预训练（cl-tohoku, 日语维基百科等语料）
   ├── bert-base-japanese-v2 ──► 微调(WRIME 16维回归) ──► M2  patrickramos
   └── bert-base-japanese-v3 ──► 微调(WRIME 极性2分类) ──► M1  llm-book
        │
        ▼
        微调所用标注数据：WRIME 数据集 (Kajiwara et al., 2021)
```

---

## 3. 基础架构

### 3.1 Transformer

- 出处：Vaswani et al., *Attention Is All You Need*, NeurIPS 2017。
- 核心机制：**自注意力（self-attention）**，让模型在编码每个词时动态地衡量句中所有其他词的相关性，从而捕捉长距离依赖，且高度并行化。
- 相比 RNN/LSTM（如本研究的预测主干），Transformer 不依赖顺序递归，训练更高效、更擅长建模全局语义关系——这正是它成为现代 NLP 预训练模型基石的原因。

### 3.2 BERT

- 出处：Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019。
- BERT = **Bidirectional Encoder Representations from Transformers**，只使用 Transformer 的**编码器（encoder）**部分。
- **双向性**：同时利用左右上下文理解每个词，区别于单向语言模型。
- **两阶段范式**：
  1. **预训练（pre-training）**：在大规模无标注文本上做自监督任务——
     - **MLM（Masked Language Modeling，掩码语言建模）**：随机遮盖部分词，让模型预测被遮盖的词；
     - **NSP（Next Sentence Prediction，下一句预测）**：判断两句是否相邻（后续研究表明 NSP 作用有限）。
  2. **微调（fine-tuning）**：在预训练权重基础上，针对下游任务（如情绪分类）用少量标注数据继续训练，通常只需新增一个任务专用的输出层（分类头/回归头）。
- **BERT-base 规模（参考值，需核实）**：约 12 层 Transformer 编码器、隐藏维度 768、12 个注意力头、约 **1.1 亿参数**。
- 本研究的两个情绪模型均基于 **BERT-base** 量级，而非更大的 large 版或生成式 LLM——原因见第 9 节。

---

## 4. 日语预训练底座：Tohoku University BERT（cl-tohoku）

两个模型的底座都来自日本**东北大学乾研究室（Tohoku NLP）**发布的日语 BERT，这是日语 NLP 社区的事实标准底座。

### 4.1 关键特点

- **预训练语料**：日语维基百科（v3 另加入更大规模网络语料 CC-100 等，**具体构成需核实官方说明**）。
- **分词（重要，日语特有）**：日语没有空格分词，需两级处理——
  1. **形态素解析（morphological analysis）**：用 **MeCab + UniDic 词典**（本项目安装的 `fugashi` + `unidic-lite` 即此用途）把句子切成词素；
  2. **子词切分（subword）**：再用 **WordPiece** 切成子词单元。
  - 这解释了为何运行这些模型必须安装 `fugashi`/`unidic-lite`，否则分词器无法工作。
- **词表规模**：约 32,000 子词（**需核实**）。

### 4.2 v2 与 v3 的差异

| | bert-base-japanese-v2（M2 底座） | bert-base-japanese-v3（M1 底座） |
|---|---|---|
| 分词词典 | UniDic (unidic-lite) | UniDic (unidic-lite) |
| 预训练语料 | 日语维基百科 | 维基百科 + 更大规模网络语料（更新、更大） |
| 发布时间 | 较早 | 较新 |

> 说明：两个情绪模型选用了不同版本的底座，这**并非本研究的刻意设计**，而是各自作者训练时的选择。
> 在论文中应如实说明，并注意这构成两模型对比时的一个**非受控变量**（见第 9 节局限）。

---

## 5. 微调数据集：WRIME

两个模型的「情绪判断能力」都来自在 **WRIME** 上的微调。理解 WRIME 对论文交代情绪标签的语义至关重要。

### 5.1 概述

- 出处：Kajiwara et al., *WRIME: A New Dataset for Emotional Intensity Estimation with Subjective and Objective Annotations*, NAACL 2021。项目主页：`https://github.com/ids-cv/wrime`。
- 语料来源：**日语社交媒体（SNS/Twitter）帖子**——与本研究采集的数据**同分布**，这是选用 WRIME 的核心理由。
- 规模（参考值，需核实）：Ver.1 约 **43,200** 条（80 名众包作者）；Ver.2 约 **35,000** 条（60 名作者）。

### 5.2 标注方案（论文中要讲清楚的部分）

- **情绪体系**：Plutchik 的**八种基本情绪**——
  喜悦(joy)、悲伤(sadness)、期待(anticipation)、惊讶(surprise)、愤怒(anger)、恐惧(fear)、厌恶(disgust)、信任(trust)。
- **强度分级**：每种情绪按 **4 级强度** 标注——0（无）、1（弱）、2（中）、3（强）。
- **主观 vs 客观（WRIME 的核心创新）**：
  - **主观标签（subjective / writer）**：由**发帖者本人**自报的情绪；
  - **客观标签（objective / reader）**：由**多名第三方读者**判断的情绪，取平均。
  - 二者可能不一致（如反讽），这一区分对「情绪如何影响他人行为/聚集」的研究尤具价值。
- **Ver.2 的情感极性扩展**：WRIME-2 在 8 情绪之外，追加了**主观/客观的情感极性（-2 ~ +2）**标注。M1（极性模型）即基于此类极性标签微调。
  - 对应文献：宮内ら,《主観と客観の感情極性分類のための日本語データセット》, 言語処理学会年次大会 (NLP2022)。

---

## 6. 本研究使用的两个模型

### 6.1 M1 · 情感极性模型 — `llm-book/bert-base-japanese-v3-wrime-sentiment`

| 项目 | 内容 |
|---|---|
| 底座 | `cl-tohoku/bert-base-japanese-v3` |
| 微调数据 | WRIME（情感极性标签） |
| 任务形式 | **二分类**（sequence classification） |
| 输出 | 2 个 logits → softmax → `{positive, negative}` 概率；`id2label = {0: positive, 1: negative}` |
| 特征用法 | 取 **P(positive) ∈ [0,1]** 作为单维情绪特征 |
| 来源/可信度 | 出自日语 NLP 教科书《大規模言語モデル入門》(山田ら, 2023) 配套模型，文档完整、社区使用广泛 |

- **优点**：简单、稳定、可解释性强；输出直接是「正面程度」，聚合后即「区域整体情绪基调」。
- **本研究验证**（样例）：对「渋谷めっちゃ楽しかった！最高の一日🎉」输出 P(positive)=0.9996；对「もう最悪…」输出 0.0007，方向正确。

### 6.2 M2 · 8 维情绪强度模型 — `patrickramos/bert-base-japanese-v2-wrime-fine-tune`

| 项目 | 内容 |
|---|---|
| 底座 | `cl-tohoku/bert-base-japanese-v2` |
| 微调数据 | WRIME（8 情绪 × 强度） |
| 任务形式 | **多输出回归**（regression，非分类） |
| 输出 | **16 个连续值** = writer 8 情绪 + reader 8 情绪的强度估计（约 0–3 量级） |
| 标签顺序 | `writer_{joy,sadness,anticipation,surprise,anger,fear,disgust,trust}` 后接 `reader_*` 同序 |
| 特征用法 | 取 **writer 的 8 维**作为情绪特征向量（代表发帖者情绪 = 关于该地点的社会情绪）；reader 8 维留作备用/敏感性分析 |
| 来源/可信度 | 社区贡献模型；**无正式论文与官方精度报告**，论文中需注明此点并谨慎表述 |

- **优点**：情绪粒度细，可分析**具体哪种情绪**（如 anticipation 对应活动预热、fear 对应风险规避）与人流的关系，最契合「情绪因素」主题。
- **本研究验证**（样例）：对「明日の新宿のライブ楽しみすぎる！！」，`writer_anticipation`=3.02 为最高，`joy`=2.25 次之；对「池袋で事故…怖い」，`writer_fear`=2.28 最高，方向均正确。
- **注意**：输出为回归 logits，可能略超 [0,3]，特征工程时可裁剪到 [0,3] 或做标准化（与预测主干的缩放策略保持一致）。

---

## 7. 在本研究中的应用方法（特征抽取管线）

1. **推理**：对每条推文的文本，分别用 M1、M2 前向推理，得到 P(positive)（1 维）与 writer 8 情绪强度（8 维）。
2. **聚合**：按 `(站点, 小时)`（或滚动小时窗）聚合，计算——
   - 情绪均值（各维度）；
   - **推文量 `post_volume`**（每桶推文数，作为一等特征——buzz/热度往往比极性更具预测力）。
3. **对齐**：将聚合后的情绪特征对齐到人群拥挤度数据的逐小时时间戳（注意推文 `createdAt` 为 UTC，需转 JST 后再分桶）。
4. **并入模型**：将情绪特征拼接进 LSTM 的输入序列，扩展输入维度。
5. **消融实验**：对比 ①纯基准 ②基准+M1 极性 ③基准+M2 八情绪，用多随机种子（复现现有实验框架）报告均值±标准差。

---

## 8. 评价指标与性能参考

- **情绪模型本身的评价**（若论文需报告）：
  - 分类（M1）：Accuracy、Macro-F1；
  - 回归（M2）：MSE、MAE、皮尔逊/斯皮尔曼相关系数（WRIME 原论文采用相关系数评价强度估计）。
- **本研究更关注的是下游效用**：情绪特征是否**降低拥挤度预测误差**（MAE/RMSE/MAPE），而非情绪模型的绝对精度。论文应明确区分这两层评价。
- **同类模型性能参考**：Suzuki 等 2025 年的评测（arXiv:2505.00013）在 WRIME 上比较 BERT/RoBERTa/DeBERTa，报告 **DeBERTa-v3-large** 在日语情绪分类上表现最佳，可作为「若追求更高精度可替换底座」的依据。

---

## 9. 局限性与效度威胁（thesis 必备章节）

1. **两模型底座版本不一致**：M1 用 v3、M2 用 v2，构成对比时的非受控变量；差异可能部分源于底座而非情绪表示本身。
2. **M2 缺乏正式评测**：为社区模型，无同行评审的精度报告，结论表述需保守。
3. **writer vs reader 情绪**：本研究默认用 writer 情绪，但「在场人群情绪」与「发帖者情绪」并不等同。
4. **域偏移（domain shift）**：WRIME 的标注文本与本研究采集的特定时段/地点推文在话题分布上可能不同，影响情绪估计的可靠性。
5. **反讽与口语**：BERT-base 对反讽、网络流行语、方言的理解有限，可能系统性误判。
6. **地理归属噪声**：以地名关键词（渋谷/新宿等）近似「与该地相关」，会混入「提及但不在场」的推文。
7. **样本稀疏**：深夜时段与推文量少的站点（如日本橋）情绪均值方差大、不稳定。
8. **时间跨度短**：数据仅约 33 天，限制了统计功效与季节性泛化。

---

## 10. 伦理与合规

- **数据来源合规**：推文经 Apify 采集，需遵守 X(Twitter) 服务条款与 Apify 使用条款；论文应说明采集方式与时间。
- **隐私**：帖子含个人用户内容；分析应在**聚合层面**进行，避免针对个体；发布数据/示例时应做匿名化处理。
- **偏见**：情绪模型可能对特定人群、话题存在标注偏见，解释结论时应审慎。
- **建议**：如所在机构有伦理审查（IRB/研究伦理委员会）要求，社交媒体数据研究通常需说明或申请。

---

## 11. 需你在定稿前核实/补充的清单

以下为本文中的**约数或不确定项**，请以官方 Model Card / 原始论文为准后再写入论文：

- [ ] BERT-base 精确参数量、层数、隐藏维度、注意力头数
- [ ] cl-tohoku v2 / v3 的**确切预训练语料构成**与规模、词表大小
- [ ] WRIME Ver.1 / Ver.2 的**确切条数、作者数、标注者数**
- [ ] M1（llm-book）微调的**具体极性标签定义**（是二分类还是从 -2~+2 极性映射而来）与官方报告精度
- [ ] M2（patrickramos）的**训练细节与输出取值范围**（是否已归一化到 0–3）
- [ ] 各模型的 HuggingFace Model Card 引用信息与版本/commit hash（用于可复现性）

---

## 12. 参考文献（BibTeX，供论文引用）

```bibtex
@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, Lukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2017}
}

@inproceedings{devlin2019bert,
  title     = {{BERT}: Pre-training of Deep Bidirectional Transformers for Language Understanding},
  author    = {Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina},
  booktitle = {Proceedings of NAACL-HLT},
  year      = {2019}
}

@inproceedings{kajiwara2021wrime,
  title     = {{WRIME}: A New Dataset for Emotional Intensity Estimation with Subjective and Objective Annotations},
  author    = {Kajiwara, Tomoyuki and Chu, Chenhui and Takemura, Noriko and Nakashima, Yuta and Nagahara, Hajime},
  booktitle = {Proceedings of NAACL-HLT},
  year      = {2021}
}

@inproceedings{miyauchi2022wrime2,
  title     = {主観と客観の感情極性分類のための日本語データセット},
  author    = {宮内 裕人 and 鈴木 陽也 and 秋山 和輝 and 梶原 智之 and 二宮 崇 and 武村 紀子 and 中島 悠太 and 長原 一},
  booktitle = {言語処理学会第28回年次大会 (NLP2022)},
  year      = {2022}
}

@book{yamada2023llm,
  title     = {大規模言語モデル入門},
  author    = {山田 育矢 and 鈴木 正敏 and 山田 康輔 and 李 凌寒},
  publisher = {技術評論社},
  year      = {2023},
  note      = {llm-book/bert-base-japanese-v3-wrime-sentiment の出典}
}

@misc{tohoku_bert,
  title        = {Pretrained Japanese BERT models (cl-tohoku)},
  author       = {Tohoku NLP Group},
  howpublished = {\url{https://huggingface.co/tohoku-nlp}},
  note         = {bert-base-japanese-v2 / v3}
}

@misc{patrickramos_wrime,
  title        = {bert-base-japanese-v2-wrime-fine-tune},
  author       = {Ramos, Patrick},
  howpublished = {\url{https://huggingface.co/patrickramos/bert-base-japanese-v2-wrime-fine-tune}},
  note         = {WRIME 8-emotion intensity regression model}
}

@article{suzuki2025emotion,
  title   = {Performance Evaluation of Emotion Classification in Japanese Using RoBERTa and DeBERTa},
  author  = {Suzuki, et al.},
  journal = {arXiv preprint arXiv:2505.00013},
  year    = {2025}
}
```

> BibTeX 中作者名、页码等请与官方来源核对后再使用。
