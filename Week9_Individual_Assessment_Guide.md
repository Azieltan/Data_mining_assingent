# Week 9 Individual Assessment 专属通关指南（CDS6314 Data Mining）

> **考核形式**：Week 9 Tutorial 课上 **40 分钟**，EBwise 作答，共 **5 题**（Exploration 1 题 + Preprocessing 2 题 + Data Mining 1 题 + Knowledge Evaluation 1 题）。  
> **规则**：可以打开你们自己提交的 Notebook 和课堂讲义，**禁止使用 AI / 联网搜索 / 与他人交流**。  
> **评分满分（5/5）秘诀**：必须**结合你们自己的数据、代码变量名和真实输出数值**回答，说明 **WHY（为什么这么做）** 以及 **EFFECT / LIMITATION（改了会怎样 / 局限性是什么）**，切忌背诵泛泛的教科书定义！

---

## 一、快速定位：Notebook 4 个阶段对应位置
打开 `TTXL_GroupXX_Autism_ARM.ipynb` 后，用 `Ctrl+F` 可以秒找关键变量：
- **Stage 1（探索）**：`raw_df`（2,551×25）、`audit_df`、`all_empty_mask`、`near_dup_ids`、`corr_r`（`Recovery_Minutes` vs `Recovery_Hours` = 1.0000）。
- **Stage 2（清洗与双预处理）**：`clean_df`（2,400×28）、`PROFILE_COLS`、`ohe_A`（81 列，Fine/Quantile）、`ohe_B`（67 列，Hierarchy/Domain）。
- **Stage 3（关联规则挖掘）**：`bench_df`（Apriori vs FP-Growth 基准表）、`filter_actionable()`、`rules_A_act`（1,160 条）、`rules_B_act`（1,744 条）、`rules_B_L1_act`。
- **Stage 4（知识评估与可视化）**：`fig5`–`fig8`、`piv_settled`、`piv_rating`。

---

## 二、5 道必考题型与满分答题模板（含“现场改代码”操作）

### 题型 1：Data Exploration（1 题，权重 1）
**高频问法**：*“你们在探索阶段发现了哪些关键数据异常？哪些列适合/不适合关联规则挖掘，为什么？”*

**结合我们 Notebook 的满分答法**：
1. **为什么要先用 `dtype=str, keep_default_na=False` 读取？**  
   如果让 `pandas` 默认解析，带单位的数值（如 `65.9dB`, `13 yrs`, `52,5`）和文本占位符（`unknown`, `?`, `-`）会被静默混成 `object` 或漏检。用纯字符串读取后，我们在 `audit_df` 中精确统计出了：
   - **5 行完全空白**（索引 346, 915, 1707, 1871, 2100）；
   - **143 个重复 `Episode_ID`**（多出 146 行，含 74 行完全重复 + 71 个格式不同或互补缺失的近似重复，例如 `E0121`）；
   - **`Person_ID` 205 个原始值 → 标准化后正好 160 人**；
   - **不可能/哨兵值**：`Noise_dB=0`（54 次，传感器未开启占位）、`Recovery_Minutes=999/1440/-10`、`Age=150/210/-5`、`Caregiver_Rating=0/6/7/10`。
2. **哪些列被剔除？**  
   剔除 6 列：`Episode_ID`/`Person_ID`/`Date`（标识符/时间戳，无泛化模式）、`Recovery_Hours`（与 `Recovery_Minutes` 完全共线 `r = 1.0000`，保留会产生 100% 冗余规则）、`Centre`（全为 `Centre A`，零方差，支持度 100% 会污染所有频繁项集）、`Staff_Notes`（97.09% 为空自由文本）。

---

### 题型 2 & 3：Data Preprocessing（2 题，权重 2 — 占考核 40%，最关键！）

#### 高频问法 A：*“你们如何处理缺失值、重复记录或个体档案冲突？为什么这么做？如果不这样会有什么后果？”*
**满分答法**：
- **重复 `Episode_ID` 处理（Coalescing 合并而非直接 `drop_duplicates`）**：  
  在 `clean_df = df.groupby("Episode_ID", as_index=False).first()` 之前，我们先标准化格式并把占位符/不可能值转为 `NaN`。这样对像 `E0121` 这种**两行分别缺失不同列**的近似重复，`.first()` 会自动取每列的第一个非空值，把缺失信息“拼”回来（2,546 → 2,400 唯一记录）。如果直接按原始字符串 `drop_duplicates()`，不仅删不掉格式不同的 71 个近似重复，还会丢失互补的有效数据。
- **个体档案冲突与缺失（Person-level Modal Reconciliation）**：  
  同一人在 1 年内的性别、沟通方式、感官敏感、共病几乎不变（标准化后 0 冲突），仅 `Age`（18 人）和 `Support_Level`（22 人）各有偶发单条录入错误。因此我们按 `Person_ID` 取众数（mode）统一覆盖并填补缺失，实现 **6 个 Profile 字段 0% 缺失**，比用全局众数/中位数准确得多。
- **事件级缺失值（Context-Aware Imputation）**：  
  `Noise_dB` 按 `Setting` 中位数填补（家里 ~50 dB vs 商场 ~80 dB，差异巨大）；`Recovery_Minutes` 和 `Caregiver_Rating` 按 `Outcome` 中位数填补（`Settled` 恢复 ~5 分钟 vs `Shutdown` >30 分钟）。*局限性*：按组中位数填补会略微压缩组内方差，可能轻微抬高高频分箱的支持度。

#### 高频问法 B：*“对比你们的两种预处理策略（Strategy A vs Strategy B），它们对关联规则产生了什么具体影响？”*
**满分答法（直接报出我们 `bench_df` 的真实数字！）**：
- **Strategy A（`ohe_A`，81 列）**：保留 `Trigger` 最细粒度 Level 3 Specific（21 类）+ 等频分箱 `pd.qcut(q=3)` + 原始 1–5 评分。
- **Strategy B（`ohe_B`，67 列）**：利用 `Trigger` 概念层级上卷至 Level 2 Subcategory（9 类）+ 领域阈值离散化（噪音 `<55 / 55–70 / >70 dB`，恢复 `<=10 / 11–30 / >30 min`，评分合并为 `Low 1-2 / Neutral 3 / High 4-5`）。
- **实测影响**：
  - 在 `min_support = 0.03` 下，**Strategy A 挖出的含 Trigger 可操作规则数量为 `0` 条**（因为 21 个细分触发器平均支持度只有 4.8%，再与策略和结果组合后全部低于 3%）；
  - **Strategy B 挖出 `63` 条含 Trigger 的可操作规则**，且在 `min_support = 0.025` 下，可操作规则总数从 **1,160 条提升到 1,744 条（+50.3%）**，最高 Lift 从 1.99 提升到 **2.35**！
  - *局限性*：概念上卷会丢失极细粒度特征（例如无法单独区分 `Fire alarm` 与 `Hand dryer`，因为都归入 `Sensory/Auditory`）。

---

### 题型 4：Data Mining（1 题，权重 1）
**高频问法**：*“为什么选这个 `min_support`？Apriori 和 FP-Growth 的对比结果如何？如果把 `min_support` 改高/改低会发生什么？”*

**满分答法**：
1. **为什么选 `min_support = 0.025`（60 条记录）和 `max_len = 4`？**  
   - 少数类结果 `Outcome=Shutdown` 基础占比仅 19.3%，特定 `Trigger + Strategy + Outcome` 组合天然在 2.5%–4.5% 之间。若把 `min_support` 设到 0.05 或 0.10（看 `bench_df`），`Trigger` 规则几乎归零（0.05 时仅 3 条，0.10 时 0 条），`Shutdown` 规则完全消失。
   - `max_len = 4` 限制规则最多 3 个前件 + 1 个后件，防止组合爆炸并保证规则对一线老师可读。
2. **Apriori vs FP-Growth 实测发现（超级加分点！）**：  
   - 两者在全部 10 组测试中 `Identical_Itemsets == True`（数学上 100% 等价）。
   - 但在我们的 2,400 × 67 紧凑稠密矩阵上，`apriori(low_memory=True)`（0.11–1.73s）反而比 `fpgrowth`（0.99–7.21s）快 4–6 倍！原因是 `mlxtend` 的 `apriori` 用了向量化 NumPy 矩阵运算，而 `fpgrowth` 是纯 Python 递归构建 FP-Tree 对象。但在超大规模稀疏交易库上，FP-Growth 无需生成候选集的优势才会体现。
3. **为什么要过滤 `filter_actionable()`？**  
   如果不限制前件只能包含事件前特征（Profile/Environment/Trigger/Strategy），85% 以上的规则都是事后同义反复（如 `Recov=Quick => Outcome=Settled`，conf=1.00），毫无决策价值。

#### 如果老师要求“现场改代码并解释结果”怎么办？
- **改 `PRIMARY_MIN_SUP`**：在 Stage 3 单元格把 `PRIMARY_MIN_SUP = 0.025` 改成 `0.05` 或 `0.015`，重新运行该单元格：
  - 调高到 `0.05` → 频繁项集和规则骤减，只剩高频通用规则，丢失 `Shutdown` 和 `Visual schedule + Change/Schedule` 等关键临床规则。
  - 调低到 `0.015` → 规则暴增，计算变慢，出现大量小样本偶然噪声（overfitting / 低支持度伪相关）。
- **改 `min_conf` 或 `min_lift`**：在 `filter_actionable(..., min_conf=0.45, min_lift=1.25)` 中调高 `min_conf` 到 `0.60` → `Outcome=Shutdown` 规则会消失（因为它的最高 conf 是 `0.453`，尽管 lift 高达 `2.35`！这是解释 **为什么不能只看 Confidence 而必须结合 Lift** 的绝佳例子！）。

---

### 题型 5：Knowledge Evaluation（1 题，权重 1）
**高频问法**：*“挑一条你们最有意义的规则，解释它的 Support、Confidence、Lift 和 Conviction，并说明一线人员能如何落地，以及有什么注意事项？”*

**背熟这 2 条王牌规则（直接满分）**：
1. **正向支持规则（Q1）**：`{Strategy=Noise-cancelling headphones, TrigSub=Sensory/Auditory} => {Outcome=Settled}`
   - `Support = 0.038`（90 次发作，占全部 2,400 次的 3.8%）
   - `Confidence = 0.796`（听觉触发且使用降噪耳机时，79.6% 成功平复，远高于 43.0% 的总体平复率）
   - `Lift = 1.85`（平复概率是随机基线的 1.85 倍；`Zhang = 0.483` 强正相关）
   - **落地建议**：为听觉敏感个体在教室、商场等高噪场所随身配备降噪耳机，在早期 distress 信号出现时立即提供。
2. **风险预警/反直觉规则（Q3 / Q4 任选其一）**：
   - **Q3**：`{Noise=Loud(>70dB), Sensory=Sound, Strategy=Verbal reassurance} => {Recov=Long(>30m)}`（`sup = 0.038, conf = 0.517, lift = 2.20`）——说明虽然口头安抚最常用（24.1%），但在高噪音环境下会增加听觉与认知负担，使长恢复风险翻倍！应改用安静空间或视觉提示。
   - **Q4**：`{Crowd=High, RoutineChg=No, Sensory=Touch} => {Outcome=Shutdown}`（`sup = 0.026, conf = 0.453, lift = 2.35`）——虽然 confidence 只有 45.3%，但因为 `Shutdown` 基线仅 19.3%，所以 Lift 高达 **2.35**！且 `Shutdown + Low Rating => Recov=Long(>30m)` 的置信度高达 **70.1%（Lift = 2.99）**。
   - **关键严谨性声明（Limitation）**：关联规则反映的是**相关性（Association）而非因果性（Causation）**，且本数据集为教学合成数据，实际支持计划仍须结合个体偏好与专业评估。
