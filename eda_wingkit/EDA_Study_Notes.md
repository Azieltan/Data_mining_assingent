# CDS6314 Data Mining — Data Exploration (EDA) 大白话速查笔记

> **对应代码文件**：`data_mining_assignment_eda.ipynb`（TT4L — Group 10）  
> **适用场景**：和队友对接汇报、写 Technical Report 第 3–4 节、以及 **Week 9 个人开卷考核（40 分钟，禁 AI/联网，可开自己的 Notebook 和这份笔记）**。

---

## 一、先用 30 秒记住整份 EDA 的主线逻辑

我们把 Data Exploration 分成 **两段式** 来做，逻辑非常顺：
1. **Part 1 看原始脏数据（`Autism_Support_Episodes.csv`，2551 行 × 25 列）**：不改原数据，先把所有“脏问题”抓出来（空白行、伪装缺失、拼写不统一、带单位的文本数字、不可能的数值、重复行、零方差列）→ **证明为什么要交给朋友做 Data Cleaning**。
2. **Part 2 看朋友清洗后的数据（`Autism_Support_Episodes_Cleaned.csv`，2400 行 × 28 列）**：数据干净了，再算统计量（Mean/Median/Skewness）、画 5 组图（直方图、柱状图、箱线图、相关性热力图、策略对比图）→ **看懂真实分布，并提前预览 4 个 Exploratory Questions 的苗头**。
3. **Part 3 总结哪些列能进 Association Rule Mining**：明确哪 6 列要删、哪几列直接 One-Hot、哪 6 个数值列必须先分箱（Discretization）。

---

## 二、逐格（Cell-by-Cell）拆解：代码干嘛 + 对应课本哪个概念

### Cell 0 & Cell 1：开场与 4 个研究问题 + 导包
- **用了什么包**：`pandas`、`numpy`、`matplotlib.pyplot`、`seaborn` —— 跟 **Tutorial 2 (`KnowYourData.ipynb`)** 完全一样。
- **伦理用词（Assignment PDF 第 1 页强调）**：这是合成教学数据，报告和答题时用 **support / distress / needs**，说明 Meltdown 和 Shutdown 是过载后的非自愿反应，**绝不说** cure / bad behaviour / suffering from autism。
- **4 个研究问题（大白话版）**：
  - **Q1**：遇到声音刺激（Auditory）或日程变动（Schedule）时，哪种方法最容易让人平静（`Settled`）且拿高分（4–5 分）？
  - **Q2**：大噪音（>70 dB）+ 日程变动 + 切换活动（`Transition`）一起发生时，是不是特别容易 `Meltdown`？
  - **Q3**：口头安抚（`Verbal reassurance`）用在不太说话的人、焦虑或吵闹环境时，是不是反而容易低分（1–2 分）+ 恢复超过 30 分钟？
  - **Q4**：什么组合（比如人多 + 触觉敏感）容易引发安静但容易被忽略的 `Shutdown`，且恢复更慢？

---

### Cell 3 & Cell 4：加载原始数据 + 25 列属性分类
- **关键代码**：`raw_data = pd.read_csv("Autism_Support_Episodes.csv", dtype=str, keep_default_na=False)`
- **为什么加 `dtype=str, keep_default_na=False`？（高频考点！）**
  - 如果不加，`pandas` 会自己猜类型、把 `"NA"` 偷偷转成 `NaN`，而 `"65.9dB"`、`"unknown"`、`"-"` 会混成字符串，导致你分不清哪些是真空白、哪些是人工填的占位符。
  - 全按纯文字读进来，才能完整抓出脏数据。
- **对应 Lecture 2 知识点（5 种属性类型）**：
  - **Nominal（无顺序分类）**：`Episode_ID`, `Person_ID`, `Gender`, `Communication`, `Setting`, `Strategy`, `Outcome`, `Centre`
  - **Binary（二元 Yes/No）**：`Routine_Change`, `Transition`
  - **Ordinal（有顺序，但差值不可量化）**：`Support_Level` (Level 1/2/3), `Time_of_Day` (Morning/Afternoon/Evening), `Crowd_Level` (Low/Medium/High), `Caregiver_Rating` (1–5)
  - **Interval（数值可算差，但无绝对零点）**：`Noise_dB`（0 dB 不代表“没有声音”，不能说 80 dB 是 40 dB 的两倍吵）
  - **Ratio（数值有绝对零点，可算倍数）**：`Age`, `Sleep_Hours`, `Hours_Since_Meal`, `Recovery_Minutes`, `Recovery_Hours`

---

### Cell 5：空白行 + 伪装缺失值（Disguised Missing Data）
- **对应 Lecture 3 知识点**：**Disguised Missing Data**（不是空白格子，而是填了 `NA`、`N/A`、`null`、`unknown`、`-`、`?` 等占位词）。
- **我们数据跑出来的真实数字**：
  - **5 行完全空白**（`empty_rows = 5`）。
  - 除去自由文本 `Staff_Notes`（97.10% 为空），缺失最多的列是：`Noise_dB`（216 条，8.47%）、`Co_occurring`（208 条，8.15%，其中 192 条是伪装缺失！）、`Sleep_Hours`（198 条，7.76%）、`Caregiver_Rating`（175 条，6.86%）、`Hours_Since_Meal`（158 条，6.19%）。
- **怎么解释给老师听**：“如果只用 `df.isna().sum()`，像 `Co_occurring` 里 192 个 `?` 或 `unknown` 会被当成正常类别，后面挖关联规则就会挖出 `Co_occurring=?` 这种垃圾规则。”

---

### Cell 6：类别拼写不统一（Inconsistent Labels）
- **关键代码**：`raw_data[col].value_counts()`
- **真实数字举例**：
  - `Gender` 原本应该只有 3 类，结果有 **19 种写法**（`Male`, `M`, `male`, `MALE`, `' Male'` 带空格等）。
  - `Support_Level` 有 **21 种写法**（`Level 1`, `level 1`, `Level1`, `1`, `L3`, `Level two`）。
  - `Outcome` 有 **15 种写法**（`Settled`, `SETTLED`, `Calm`, `Melt down`, `MELTDOWN`）。
  - `Routine_Change` 有 **17 种写法**（`No`, `N`, `0`, `FALSE`, `no`）。
- **不清洗的后果**：Apriori/FP-Growth 会把 `Male`、`MALE`、`M` 当成 3 个完全不同的 item，支持度（support）被拆散，真实规律直接漏掉。

---

### Cell 7：文本格式数字 + 不可能的异常值（Noisy Data）
- **关键代码**：`pd.to_numeric(raw_data[col], errors="coerce")`（**Tutorial 2 原装写法！** `errors="coerce"` 会把转不成数字的字符串变成 `NaN`）。
- **真实数字举例**：
  - 带单位/逗号小数导致直接转数字失败：`Age`（238 条，如 `'13 yrs'`, `'11y'`）、`Noise_dB`（232 条，如 `'65.9dB'`, `'52,5'` 欧洲逗号小数）、`Hours_Since_Meal`（247 条，如 `'1.1h'`, `'3.3 hr'`）、`Caregiver_Rating`（206 条，如 `'4 stars'`, `'5/5'`）。
  - 不可能值（Outliers / Sentinel values）：`Age` 出现 `-5` 和 `210`、`Noise_dB` 出现 `-20` 和 `999`、`Sleep_Hours` 出现 `-2` 和 `30`、`Recovery_Minutes` 出现 `-10` 和 `1440`、`Caregiver_Rating` 出现 `0` 和 `10`。

---

### Cell 8：重复行、ID 冲突与零方差列
- **真实数字**：
  - 完全重复行（`exact_dups`）：**78 行**。
  - 重复 `Episode_ID` 多出来的行数：**146 行**（说明除了完全重复，还有格式不同或缺失互补的“近似重复”，所以朋友清洗时用 `groupby("Episode_ID").first()` 合并，而不是简单 `drop_duplicates()`）。
  - `Person_ID`：原始有 **205 个**不同写法 → 去掉空格/大小写后正好是题目说的 **160 人**！其中有 **35 人**在原始记录里出现过多个不同的数字年龄（说明有录入冲突，清洗时按每人众数统一）。
  - `Centre`：全都是 `'Centre A'`（2546 条，另 5 条是空行）→ **零方差（Zero Variance）**。

---

### Cell 11 & Cell 12：清洗后数据概览 + 统计描述（Mean vs Median）
- **数据规模**：清洗后 `clean_data.shape = (2400, 28)`（2400 条唯一记录，多了 `Trigger_Category`、`Trigger_Subcategory`、`Trigger_Specific` 3 个层级列）。
- **对应 Lecture 2 知识点（偏态 Skewness）**：
  - **右偏/正偏（Mean > Median）**：
    - `Recovery_Minutes`：Mean = **19.99 min** > Median = **15.00 min**，Skewness = **+1.33**（大部分人恢复较快，但少数人拖到 60–135 分钟，把平均值拉高了 → 所以用 Median 描述典型恢复时间更准）。
    - `Hours_Since_Meal`：Mean = **2.87** > Median = **2.50**，Skewness = **+1.13**。
  - **近似对称（Mean ≈ Median）**：
    - `Noise_dB`：Mean = **65.02** ≈ Median = **66.00**（Skewness = -0.19）。
    - `Sleep_Hours`：Mean = **7.38** ≈ Median = **7.40**（Skewness = -0.12）。
- **注意一个小细节（防止被老师问懵）**：
  - 你在 Cell 11/12 会看到 `Recovery_Hours` 还有 72 个缺失值、且范围是 `-0.17` 到 `24.0`——这是因为它在后面挖掘时**本来就要整列删掉**（和 `Recovery_Minutes` 完全冗余），所以清洗阶段重点洗了 `Recovery_Minutes`（1.0–135.0 min，0 缺失）。

---

### Cell 13 – Cell 17：5 组核心图表怎么讲？
1. **Cell 13（直方图 Histograms）**：展示 6 个数值列的分布形状，红虚线是 Mean、绿实线是 Median，肉眼一眼就能看出 `Recovery_Minutes` 和 `Hours_Since_Meal` 右偏。
2. **Cell 14（柱状图 Bar Charts）**：对应 Lecture 2 **Histogram vs Bar Chart**（直方图画连续数值不能乱排，柱状图画离散类别按频次排）。能看到 `Settled` / `Meltdown` / `Shutdown` 的占比、以及 `Verbal reassurance` 用得非常频繁。
3. **Cell 15（箱线图 Boxplots + IQR 异常值公式）**：
   - 对应 Lecture 2 公式：**$\text{IQR} = Q_3 - Q_1$**，上界异常阈值 = **$Q_3 + 1.5 \times \text{IQR}$**。
   - 我们的真实数据：`Recovery_Minutes` 的 $Q_1 = 6.0$、$Q_3 = 30.0$、$\text{IQR} = 24.0$、上界 = **$66.0\text{ min}$**，共有 **45 个**超过 66 分钟的极端长恢复点（大多集中在 Meltdown 和 Shutdown，Settled 恢复很快且噪音更低）。
4. **Cell 16（相关性热力图 Correlation Heatmap）**：
   - 对应 Lecture 3 **Pearson Correlation ($r$)**，用来抓数值列的冗余。
   - `Recovery_Minutes` 与 `Caregiver_Rating` 呈明显负相关（恢复越久，评分越低）；且 `Recovery_Hours` 与 `Recovery_Minutes` 概念上完全线性重复，因此剔除 `Recovery_Hours`。
5. **Cell 17（交叉表预览 Q1–Q4）**：
   - 用 `pd.crosstab(..., normalize="index") * 100` 算每种策略的结局百分比，直接印证 Q1 和 Q3：
     - **`Noise-cancelling headphones`**：**55.4% Settled**（最高！）
     - **`Visual schedule`**：**54.3% Settled**（第二高！）
     - **`Quiet space`**：**50.2% Settled**
     - **`Verbal reassurance`**：**仅 29.5% Settled，高达 48.2% Meltdown**（效果最差！）

---

### Part 3（Cell 18）：哪些列适合 / 不适合做 Association Rule Mining？
- **剔除 6 列**：
  1. `Episode_ID`、`Person_ID`、`Date`（唯一编号/日期，挖不出通用规律）
  2. `Recovery_Hours`（与 `Recovery_Minutes` 冗余，留着会产生 100% 废话规则）
  3. `Centre`（全是 `Centre A`，零方差，support = 100%，会污染每条频繁项集）
  4. `Staff_Notes`（97.1% 为空自由文本，无法直接做项集挖掘）
- **必须先离散化（Discretization / Binning）的 6 个数值列**：
  - Apriori / FP-Growth 只能吃离散类别（items），不能直接吃连续小数，所以 `Age`、`Noise_dB`、`Sleep_Hours`、`Hours_Since_Meal`、`Recovery_Minutes`、`Caregiver_Rating` 必须在预处理阶段分箱（例如 `Noise_dB > 70` 分成高噪音，`Recovery_Minutes > 30` 分成长恢复）。

---

## 三、Week 9 个人开卷考核“现场改代码”速查（最可能考的 4 种小改动）

考核时老师可能会让你在自己的 Notebook 里改 1–2 行代码并解释结果，提前记熟这 4 招就不慌：

1. **“帮我看另一个类别列（比如 `Setting` 或 `Strategy`）在原始数据里有哪些拼写不统一？”**
   - 去 **Cell 6**，在 `check_cat_cols` 列表里加上 `"Setting"` 或 `"Strategy"` 重新运行即可。
2. **“如果把 `Recovery_Minutes` 的 IQR 异常值倍数从 `1.5` 改成 `3.0`（极端异常值），还有几个 outlier？”**
   - 去 **Cell 15**，把 `upper_fence = q3 + 1.5 * iqr` 改成 `q3 + 3.0 * iqr`，运行看 `Outliers=` 变少了多少，并解释：阈值变宽，只有最极端的恢复时间会被标成异常值。
3. **“帮我看看 `Sleep_Hours` 按 `Outcome` 分组的箱线图。”**
   - 去 **Cell 15**，把 `y="Noise_dB"` 改成 `y="Sleep_Hours"` 并改一下标题，运行后看三组的中位数有没有明显差别。
4. **“如果想知道 `Time_of_Day`（早上/下午/晚上）跟 `Outcome` 的百分比关系怎么改？”**
   - 去 **Cell 17**，把 `pd.crosstab(clean_data["Crowd_Level"], ...)` 里的 `"Crowd_Level"` 改成 `"Time_of_Day"`（记得把 `crowd_order` 改成 `["Morning", "Afternoon", "Evening"]`），运行就能看到晚上是不是更容易 Meltdown/Shutdown。
