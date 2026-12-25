# Aziel's Python Study Note — CDS6314 Data Mining Assignment (Autism ARM)

> 对应 Notebook：`TT4L_G10_Autism_ARM.ipynb`  
> 目标：吃透每一行 Python 代码的**写法、原因、例子与避坑点**，做到能够独立编写并轻松应对 Week 9 Individual Assessment。

---

## 学习进度总览

- [x] **模块 1**：导入库、安全读入数据 & 数据体检（Cells 1, 3, 4）
- [x] **模块 1 尾声**：常量列、极稀疏列 & 半重复抽查（Cell 5）
- [ ] **模块 2**：数据清洗、合并重复行 & 缺失值填补（Cells 8–11）
- [ ] **模块 3**：特征离散化（`qcut` vs `cut`）与 One-Hot 交易矩阵（Cell 14）
- [ ] **模块 4**：关联规则挖掘（Apriori / FP-Growth）与过滤（Cells 16–19）
- [ ] **模块 5**：可视化画图（Cells 6, 12, 21, 22）

---

## 全局核心概念：整份代码的数据变身路线 & `ohe_A` / `ohe_B`

> **`raw_df`（无损原片不动） → `df`（复制出来动刀清洗） → `clean_df`（2,400 行干净表） → `ohe_A / ohe_B`（True/False 打勾表）**

- **什么是 `ohe`（One-Hot Encoding）？**
  - 可以理解为把原本的“填空题”（例如 `Setting = "Classroom"`）变成关联规则算法能看懂的 **`True / False` 打勾表**（例如 `Setting=Classroom: True`, `Setting=Home: False`）。
- **`ohe_A` vs `ohe_B`（两种预处理策略对比）**：
  - **`ohe_A`（81 列，对照组）**：触发器太细碎（保留 21 个最底层具体触发器）+ 机器机械等分（`qcut`）→ 在 3% 支持度下挖出 **0 条** trigger 规则。
  - **`ohe_B`（67 列，主力版）**：触发器向上归类（合并成 9 个有临床意义的大类）+ 临床/领域门槛切分（`cut`）→ 3% 下解锁 **63 条** trigger 规则，2.5% 下共挖出 **1,744 条** actionable rules！

---

## 模块 1：导入库、安全读入数据 & 数据体检（Cells 1, 3, 4）

### 一、Cell 1：导入库、全局设置与路径常量

```python
import time                                   # Measure Apriori vs FP-Growth runtime
import warnings
import numpy as np                            # Numerical operations & NaN
import pandas as pd                           # Data loading, cleaning, tables
import matplotlib.pyplot as plt               # Plotting
import seaborn as sns                         # Statistical charts (boxplots, heatmaps)
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

warnings.filterwarnings("ignore")             # Keep notebook output clean
sns.set_theme(style="whitegrid")              # Clean chart background

# File paths
CSV_PATH = r"c:/Users/aziel/Downloads/Assigment_Materials/Assignment_Materials/Autism_Support_Episodes.csv"
FIG_DIR  = r"c:/Users/aziel/Downloads/Project/Project/assignment/figures"
OUT_DIR  = r"c:/Users/aziel/Downloads/Project/Project/assignment/outputs"

print("Libraries imported successfully!")
```

#### 逐行详解 + 问答与例子

1. **常用库速记口诀**：
   - `pd` 管表格，`np` 管数学和真正空值（`np.nan`），`plt` / `sns` 管画图，`time` 管掐表测速，`mlxtend` 管关联规则。

2. **Q：`mlxtend.frequent_patterns` 是什么？它会自动帮我选最快的算法吗？**
   - **是什么**：专门做**关联规则挖掘（Association Rule Mining）**的第三方扩展包，就像一台“专用计算器”，省去手写复杂算法的麻烦。
   - **调用的 3 个核心工具**：
     - `apriori`、`fpgrowth`：找出频繁项集（frequent itemsets）。
     - `association_rules`：根据频繁项集生成 `IF -> THEN` 规则并计算 `support`、`confidence`、`lift` 等指标。
   - **怎么选算法的**：`mlxtend` **不会**自动帮你挑最快的！而是我们在 Cell 17 自己用 `time.perf_counter()` 掐表对比 Apriori 和 FP-Growth；验证两者结果 **100% 数学一致**后，我们主动选择了更快的 **FP-Growth**（因为它建 FP-Tree 只扫表 2 次，不像 Apriori 需要反复扫表 + 生成海量候选集）。
   - **加分考点**：关联规则挖出来的是**关联性（Association）**，不是绝对因果（Causation）。

3. **Q：`warnings.filterwarnings("ignore")` 是干嘛的？删掉会报错吗？**
   - **作用**：屏蔽 `pandas`、`seaborn`、`mlxtend` 版本更新时弹出的粉红色非致命警告（例如 `FutureWarning`、`DeprecationWarning`），让 Notebook 报告界面干净整洁。
   - **关键区分**：它**只隐藏警告（Warning），绝不会隐藏真正的报错（Error）**！代码写错了依然会报错停下来。
   - **能不能删**：纯“美容代码”，**完全可以删除**，对算法和运行结果 100% 没影响（自己练手时可以删，交作业想干净就留着）。

4. **`sns.set_theme(style="whitegrid")`**
   - **作用**：给整份 Notebook 设置一次全局画图主题——**白色背景 + 淡灰色网格线**（比光秃秃白底更容易对齐刻度看数值，适合学术报告）。
   - **好处**：在开头写一次，后面所有 `plt` 和 `sns` 图表都会自动生效，不用每张图重复写。

5. **Q：文件路径为什么全大写？字符串前面为什么要加 `r`（`r"..."`）？**
   - **变量名全大写（`CSV_PATH`、`FIG_DIR`、`OUT_DIR`）**：Python 规范（PEP 8）里表示**常量（Constant）**，统一放顶部配置。以后换电脑或改文件夹路径，只需改 Cell 1 这一处，不用满篇翻找。
   - **为什么加 `r`（Raw String 原始字符串）？举个踩坑例子**：
     - 如果在 Windows 上直接写普通字符串 `"C:\Users\aziel\new_file\test.csv"`，Python 会把 `\n` 当成**换行符**、把 `\t` 当成**制表符（Tab）**，导致路径直接报错！
     - 加上 `r"..."` 就是告诉 Python：“里面的字符原封不动当普通文本，不要做转义处理”。即使已经改用正斜杠 `/`，加 `r` 也是极好的防错习惯。
   - **`FIG_DIR` 和 `OUT_DIR` 怎么用？例子**：
     - 以后想把图存到硬盘时可以写：`plt.savefig(f"{FIG_DIR}/fig1.png")`
     - 想把规则表导出成 CSV 时可以写：`rules_B.to_csv(f"{OUT_DIR}/rules.csv")`

6. **`print("Libraries imported successfully!")`**
   - `import` 和变量赋值正常跑完默认**没有任何屏幕输出**。加这句 `print` 当作“完成信号”，看到它打印出来就确认所有库（特别是 `mlxtend`）都装好且无报错。

---

### 二、Cell 3：加载原始数据（为什么 CSV 要读两次？）

```python
# Default read: useful to quickly see pandas default dtypes & non-null counts
df_default = pd.read_csv(CSV_PATH)
print("Default read shape:", df_default.shape)
df_default.info()

# String read (keep_default_na=False): keeps hidden placeholders like '?', '-', 'unknown' visible!
raw_df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
raw_df.head(5)
```

#### 逐行详解 + 问答与例子

1. **`df_default = pd.read_csv(CSV_PATH)`**
   - 用 Pandas 把 CSV 读成二维表格（DataFrame），存进 `df_default`。

2. **看表必备两个指令：`shape` & `info()`**
   - **`df_default.shape`**：输出 `(2551, 25)` → 顺序永远是 **`(行数 Row, 列数 Column)`**。注意 `.shape` **没有括号**（它是属性，像直接看盒子的长宽，不是动作）。
   - **`df_default.info()`**：第一眼结构体检报告（有括号），立刻帮你抓出 **3 个实锤问题**：
     1. 存在 **5 条全空行**（总行数 `2551` - 大部分列非空数 `2546` = `5`）；
     2. 除了 `Recovery_Hours`，像 `Age`、`Noise_dB`、`Sleep_Hours` 这些明明应该是数字的列，Dtype 居然全是 `object`（文本）——证明里面混入了 `"65.9dB"`、`"?"`、`"unknown"` 等脏字符！
     3. `Staff_Notes` 只有 `74 non-null`（超过 97% 为空，后面可以直接删）。

3. **Q：既然已经读了 `df_default`，为什么还要再读一次 `raw_df`？**
   - **`df_default` 是“半吊子”**：默认读取时，Pandas 会偷偷把 `"N/A"`、`"NA"`、`"null"` 变成 `NaN`，却把 `"?"`、`"-"`、`"unknown"` 留着当正常文字——导致缺失值标准不统一，后面审计根本数不准！
   - **`raw_df` 是“无损原片读取”**：
     - **`dtype=str`**：强制所有 25 列全当纯文本读进来，不让 Pandas 擅自猜类型（避免把 `"01"` 变成 `1`，或混合类型报错）。
     - **`keep_default_na=False`**：关掉默认 `NaN` 转换，文件里原本写啥就保留啥（空格子就是 `""`，`"N/A"` 就是 `"N/A"`，`"?"` 就是 `"?"`）。
     - **最大好处**：整张表 100% 都是字符串，后面 Cell 4 才能放心统一调用 `.str.strip()` 和 `.str.lower()` 抓脏数据而绝不报错。

4. **Q：为什么最后一行写 `raw_df.head(5)` 而不写 `print(raw_df.head(5))`？**
   - `.head(5)` 查看前 5 行（不填数字默认也是 5；看后 5 行用 `.tail(5)`）。
   - 在 Jupyter Notebook 里，Cell **最后一行**直接写 DataFrame 变量/表达式，Jupyter 会自动把它渲染成**带边框、有斑马纹的漂亮 HTML 表格**；如果套上 `print()`，反而会变成歪歪扭扭的纯文本！

---

### 三、Cell 4：数据质量三大体检（全空行、重复行、隐藏占位符）

```python
# 1) Check completely empty rows (all 25 cells are blank)
empty_rows = (raw_df.apply(lambda col: col.str.strip() == "")).all(axis=1)
print("Completely empty rows:", empty_rows.sum())

# Remove empty rows just for auditing the remaining 2,546 records
df_audit = raw_df[~empty_rows].copy()

# 2) Check duplicate rows & duplicate Episode_IDs
print("Exact duplicate rows:         ", df_audit.duplicated().sum())
print("Duplicate Episode_ID (extra): ", df_audit["Episode_ID"].duplicated().sum())
print("Raw unique Person_IDs:        ", df_audit["Person_ID"].nunique(), "(should be 160)")

# 3) Check hidden missing placeholders in each column
BAD_MISSING = ["", "n/a", "na", "null", "unknown", "?", "-", "none"]

audit_list = []
for col in df_audit.columns:
    s = df_audit[col].str.strip()                      # Remove leading/trailing spaces
    n_blank = (s == "").sum()                          # Truly empty cells
    n_text_na = s.str.lower().isin(BAD_MISSING[1:]).sum()  # Text placeholders like '?', 'unknown'
    audit_list.append({
        "Column": col,
        "Raw_Unique": s.nunique(),
        "Blank": int(n_blank),
        "Text_Placeholder": int(n_text_na),
        "Total_Missing": int(n_blank + n_text_na),
    })

audit_table = pd.DataFrame(audit_list)
audit_table
```

#### 第 1 块逐行拆解：找全空行 & 布尔过滤（3 行迷你表格推演）

假设 `raw_df` 只有 3 行（目标是**只踢掉第 1 行全空行，保留第 2 行半空行**）：

| 行号 | Episode_ID | Setting | Noise_dB |
| :--- | :--- | :--- | :--- |
| 0 | `"E001"` | `"Home"` | `"60"` |
| 1 | `"   "`（全是空格） | `""` | `" "` |
| 2 | `"E002"` | `""`（只缺这一格） | `"55"` |

1. **`empty_rows = (raw_df.apply(lambda col: col.str.strip() == "")).all(axis=1)`**（从里往外 3 步）：
   - **Step 1：`lambda col: col.str.strip() == ""`**
     - `lambda` 是匿名小函数（懒得写 `def` 时的简写），意思：“给我一列 `col`，先用 `.str.strip()` 砍掉前后空格，再判断是不是等于 `""`”，得到一列 `True/False`。
     - **苹果箱比喻（为什么必须写 `.str`？）**：`col` 是一整箱苹果（一整列 2,551 个文字），不能直接拿刀削纸箱（`col.strip()` 会报错）；加上 **`.str`** = 打开箱子，指代里面的每一个苹果；**`.strip()`** = 给每个苹果削皮（**只砍头尾多余空格，不动单词中间空格**，如 `"  Shopping mall  "` → `"Shopping mall"`）。
   - **Step 2：`raw_df.apply(...)`**
     - `.apply()` 默认按列循环，跑遍全部 25 列 → 迷你表变成一张纯 `True/False` 表：
       - 第 0 行：`False | False | False`
       - 第 1 行：**`True | True | True`**
       - 第 2 行：`False | True | False`
   - **Step 3：`.all(axis=1)`**
     - `.all()` = “是不是**全部**都为 `True`？”
     - **`axis=1` = 横向按行看**（一行里全部列都空才返回 `True`，所以只有第 1 行是 `True`，第 2 行半空被放过）；对比：**`axis=0` = 纵向按列看**。

2. **Q：`empty_rows.sum()` 的 `.sum()` 是从哪里来的？为什么 `True/False` 能相加？**
   - **`.sum()` 从哪里来**：它是 Pandas **Series 对象生下来就自带的内置技能（方法 Method）**，不是我们自己写的！只要是 Pandas Series，就自带 `.sum()`、`.mean()`、`.max()`、`.nunique()` 等统计技能。
   - **记住 Python 的“点号规律”**：看到 **`A.B()`**，意思永远是 **“让 A 使用它自带的技能 B”**：
     - `raw_df.head(5)` → 表格自带的看前 5 行技能
     - `s.str.strip()` → 文字自带的去空格技能
     - `audit_list.append(...)` → 列表自带的往末尾塞东西技能
     - `empty_rows.sum()` → Pandas 这一列数据自带的求和技能
   - **为什么 `True/False` 能加**：Python 底层 **`True = 1, False = 0`**。例如 `[False, True, False]` 相加 `0 + 1 + 0 = 1`，正好等于“有几个 `True`”（真实数据里是 5 行）！

3. **Q：`df_audit = raw_df[~empty_rows].copy()` 里的 `~` 是什么？为什么不写英文 `not`？**
   - **`~`（波浪号）**：键盘左上角 `Esc` 下方（`Shift + \``），意思就是 **“全部反过来 / 不是”**（`True` 变 `False`，`False` 变 `True`）。
   - **为什么不用 `not empty_rows`？** Python 的英文 `not` 一次只能翻 **1 个**开关；`empty_rows` 有 **2,551 个**开关，写 `not` 会直接报错！
   - **Pandas 批量布尔运算三剑客**（后面写筛选必用）：
     - **`~`** = 批量“不是”（代替 `not`）
     - **`&`** = 批量“并且”（代替 `and`）
     - **`|`** = 批量“或者”（代替 `or`）
   - **布尔筛选 `raw_df[...]` 的规则**：对应 `True` 的行**留下 ✅**，对应 `False` 的行**踢掉 ❌**。
     - **反面例子**：如果忘写 `~` 直接写 `raw_df[empty_rows]`，挑出来的反而全是那 5 条空白垃圾行！

4. **Q：为什么末尾一定要加 `.copy()`？（借原书 vs 复印件比喻）**
   - 把 `raw_df` 想象成图书馆里的**绝版原书**：
     - **不写 `.copy()`**：相当于只夹了书签（View），没真正复印。后面拿红笔改 `df_audit` 时，可能会误伤原书，Pandas 会立刻报警弹出 `SettingWithCopyWarning`！
     - **写了 `.copy()`**：相当于用复印机老老实实**独立复印了一份带回家**。随便怎么改 `df_audit`，原片 `raw_df` 都 100% 安全，也不会报警告！
   - **一句话翻译整行**：`df_audit = raw_df[~empty_rows].copy()` = “从 `raw_df` 里挑出【不是全空行】的记录，独立复印一份，存进 `df_audit`。”

#### 第 2 块逐行拆解：查重 & 唯一值（抓出隐藏问题！）

- **`df_audit.duplicated().sum()`**：检查整行 25 列**一字不差完全重复**的行有几条（74 条）。
- **`df_audit["Episode_ID"].duplicated().sum()`**：
  - `df_audit["列名"]` 表示**从整张表里单独抽出这一列**。
  - 只查 `Episode_ID` 重复了几次（146 条）。
  - **关键发现（`146 > 74`）**：多出来的 72 条说明存在**“同一个事件 ID 出现了两行，但各自填了不同格子（互补的半重复 / near-duplicate，比如 `E0121`）”**！后面绝对不能粗暴 `drop_duplicates()`，必须合并互补信息。
  - **Q：只按 `Episode_ID` 用 `groupby("Episode_ID").first()` 互补合并，不怕数据错乱吗？**
    - **不会错乱**，有 3 重保障：
      1. **先抽查验证**：确认同一个 `Episode_ID`（如 `E0121`）确实是**同一件事被重复录了两次**（同人同日同事件，只是各自漏填不同格子），而不是不同事件“撞号”。
      2. **先洗成 `NaN` 再合并**：`.first()` 会**自动跳过 `NaN`**，逐列取第一个非空值——正好把两行“缺啥补啥”拼回一条完整记录。
      3. **按 `Person_ID` 众数兜底**：Cell 11 紧接着还会对人物固有属性（`Age`、`Gender`、`Support_Level` 等）按 `Person_ID` 取出现最多的值（mode）统一覆盖，保证同一人的资料绝不前后打架。
- **`df_audit["Person_ID"].nunique()`**：`n` = number of `unique`（去重后数一数有几个不同值）。
  - **具体例子**：如果一列里有 `["P001", "P001", "P002", "p001"]`，`.nunique()` 会返回 **`3`**（大写 `"P001"` 和小写 `"p001"` 被当成两个人！）。
  - 题目明明只有 160 人，这里查出 205 个，立刻暴露出 `" p067"` 与 `"P067"` 大小写/空格不统一！

#### 第 3 块逐行拆解：逐列扫描缺失占位符

- **`BAD_MISSING = ["", "n/a", "na", "null", "unknown", "?", "-", "none"]`**：全小写黑名单列表；Python 列表**从下标 `0` 开始编号**（`0` 是 `""`，`1` 是 `"n/a"` …… `7` 是 `"none"`）。
- **`audit_list = []`**：先准备一个**空篮子**，每查完一列往里放一张体检卡片。
- **`for col in df_audit.columns:`**：遍历全部 25 个列名，把下面缩进的代码一共跑 25 遍（第 1 遍 `col="Episode_ID"`，第 2 遍 `col="Date"`……）。
- **拿一个脏格子 `" N/A "` 演练 3 行计算**：
  1. `s = df_audit[col].str.strip()`：`" N/A "` 擦掉前后空格 → `"N/A"`；`"   "` → `""`。
  2. `n_blank = (s == "").sum()`：数出真正空白单元格 `""` 的个数。
  3. `n_text_na = s.str.lower().isin(BAD_MISSING[1:]).sum()`：
     - `.str.lower()`：`"N/A"` → `"n/a"`（这样 `"N/A"`、`"n/a"`、`"Unknown"`、`"NULL"` 一次全命中）。
     - **Q：为什么写 `BAD_MISSING[1:]` 而不是 `BAD_MISSING`？** 列表切片 `[1:]` 从索引 `1` 取到末尾，**故意跳过索引 `0` 的 `""`**，因为 `""` 上一行 `n_blank` 已经数过了，不跳过就会被重复算两次！
     - `.isin(...)`：判断每个格子**在不在**黑名单里 → `True/False` → `.sum()` 计数。
- **`audit_list.append({ ... })`**：
  - 花括号 `{ "键": 值 }` 是 Python **字典（`dict`）**，像一张体检卡片：左边的 `"Column"`、`"Blank"` 将来变成新表列名，右边是数值。
  - `int(n_blank)`：把 Pandas 的 `np.int64` 转成普通 Python `int`，更清爽。
- **循环外（顶格写、不缩进）`audit_table = pd.DataFrame(audit_list)` + `audit_table`**：
  - 25 轮循环全部跑完后，把篮子里的 25 张字典卡片一次性拼成 25 行 × 5 列的漂亮表格（比在循环里反复拼接 DataFrame 快得多也简洁得多），最后一行直接写变量名让 Jupyter 渲染成 HTML 表格。

---

### 四、Cell 5：常量列、极稀疏列与半重复抽查

```python
# Constant column: Centre has only 1 value ('Centre A') -> zero variance, useless for ARM
print("Centre values:", df_audit["Centre"].value_counts().to_dict())

# Ultra-sparse free text: Staff_Notes is >97% empty
non_empty_notes = (df_audit["Staff_Notes"].str.strip() != "").sum()
print(f"Staff_Notes filled: {non_empty_notes} / {len(df_audit)} ({100*non_empty_notes/len(df_audit):.2f}%)")

# Near-duplicate example: E0121 has 2 rows where each row fills in what the other is missing!
print("\nExample of near-duplicate Episode_ID (E0121):")
df_audit[df_audit["Episode_ID"] == "E0121"][
    ["Episode_ID", "Co_occurring", "Setting", "Noise_dB", "Crowd_Level", "Outcome", "Caregiver_Rating"]
]
```

#### 逐行详解 + 问答与例子

1. **`print("Centre values:", df_audit["Centre"].value_counts().to_dict())`**
   - **`df_audit["Centre"]`**：抽出 `Centre` 整列。
   - **`.value_counts()`**：统计这一列里**每种值各出现了几次**。
   - **`.to_dict()`**：把竖着的统计结果转成一行紧凑字典方便打印 → 输出 `Centre values: {'Centre A': 2546}`。
   - **Data Mining 意义（取证）**：证明全部 2,546 行里**100% 只有 `'Centre A'`**（常量列 / 零方差 Zero Variance），没有任何区分度，留着只会生成废话规则并拖慢算法，因此后面（Cell 11）直接删掉。

2. **`non_empty_notes = (df_audit["Staff_Notes"].str.strip() != "").sum()`**
   - `!=` 是**“不等于”**。抽出 `Staff_Notes` → 去头尾空格 → 如果**不是空的 `""`**（即有写字）就返回 `True`（算 1）→ `.sum()` 加起来，得到填了备注的总行数（`74`）。

3. **`print(f"Staff_Notes filled: {non_empty_notes} / {len(df_audit)} ({100*non_empty_notes/len(df_audit):.2f}%)")`**
   - **`f"..."`（f-string，格式化字符串）**：只要引号前加了 `f`，Python 就会把 `{ }` 里面的**任何变量或算式**自动算出真实结果填进去（如 `{non_empty_notes}` → `74`，`{len(df_audit)}` → `2546`）。
   - **`:.2f`**：**保留小数点后 2 位**（`.2` = 两位小数，`f` = float 小数），把 `2.90652...` 四舍五入成 **`2.91`**。
   - **最终输出**：`Staff_Notes filled: 74 / 2546 (2.91%)` —— 超过 97% 都是空的，后面直接删掉！

4. **`df_audit[df_audit["Episode_ID"] == "E0121"][[...]]`**
   - **条件筛选万能公式**：`表格[筛选条件][要看的列名列表]`。专门把 `E0121` 的两行抽出来肉眼验证，证实它们确实是同一事件的互补半重复记录。

---

### 模块 1 可直接抄用的 4 个万能代码模板

```python
# 模板 1：无损读入脏 CSV
raw_df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)

# 模板 2：统计满足某条件的行数（利用 True=1, False=0）
count = (df["列名"].str.strip().str.lower() == "目标值").sum()

# 模板 3：按条件过滤并复制新表（取反加 ~）
sub_df = df[~条件].copy()

# 模板 4：循环生成汇总表
rows = []
for col in df.columns:
    rows.append({"Column": col, "Unique": df[col].nunique()})
summary_df = pd.DataFrame(rows)
```

### 模块 1 自测小练习
1. 统计 `df_audit` 中 `Setting` 这一列里，值为 `"Home"`（忽略大小写和前后空格）一共有多少行，用一行 Pandas 代码怎么写？
   - 参考答案：`(df_audit["Setting"].str.strip().str.lower() == "home").sum()`
2. 为什么算 `n_text_na` 时写 `BAD_MISSING[1:]` 而不是 `BAD_MISSING`？
   - 参考答案：跳过索引 `0` 的 `""`，防止空白单元格在 `n_blank` 和 `n_text_na` 中被重复计算两次。
