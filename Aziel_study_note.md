# Aziel's Python Study Note — CDS6314 Data Mining Assignment (Autism ARM)

> 对应 Notebook：`TTXL_GroupXX_Autism_ARM.ipynb`  
> 目标：吃透每一行 Python 代码的写法与原理，做到能够独立编写并应对 Week 9 Individual Assessment。

---

## 学习进度总览

- [x] **模块 1**：导入库、安全读入数据 & 数据体检（Cells 1, 3, 4）
- [ ] **模块 1 尾声**：常量列 & 半重复抽查（Cell 5）
- [ ] **模块 2**：数据清洗、合并重复行 & 缺失值填补（Cells 8–11）
- [ ] **模块 3**：特征离散化（`qcut` vs `cut`）与 One-Hot 交易矩阵（Cell 14）
- [ ] **模块 4**：关联规则挖掘（Apriori / FP-Growth）与过滤（Cells 16–19）
- [ ] **模块 5**：可视化画图（Cells 6, 12, 21, 22）

---

## 模块 1：导入库、安全读入数据 & 数据体检（Cells 1, 3, 4）

### 1. 常用库与 `mlxtend.frequent_patterns`（Cell 1）

```python
import time                      # 计时：对比 Apriori 与 FP-Growth 运行速度
import warnings                  # 控制警告信息显示
import numpy as np               # 数值运算 & 真正的缺失值 np.nan
import pandas as pd              # 表格处理核心（DataFrame）
import matplotlib.pyplot as plt  # 基础画图
import seaborn as sns            # 统计图表（箱线图、热力图）
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
```

- **`mlxtend.frequent_patterns`**：专门做**关联规则挖掘（Association Rule Mining）**的第三方工具箱，省去手写算法。
  - `apriori`、`fpgrowth`：找出频繁项集（frequent itemsets）。
  - `association_rules`：根据频繁项集生成 `IF -> THEN` 规则并计算 `support`、`confidence`、`lift` 等指标。
- **为什么选 FP-Growth 而不是 Apriori**：`mlxtend` 不会自动帮你挑最快的，是我们在 Cell 17 用 `time.perf_counter()` 亲自掐表对比，确认两者结果 **100% 一致**后，选择了更快的 **FP-Growth**（建 FP-Tree 只扫表 2 次，避免 Apriori 反复扫表与生成海量候选集）。
- **核心概念提醒**：关联规则挖掘出来的是**关联性（Association）**，不是绝对因果（Causation）。

### 2. 环境设置与路径常量（Cell 1）

```python
warnings.filterwarnings("ignore")             # Keep notebook output clean
sns.set_theme(style="whitegrid")              # Clean chart background

CSV_PATH = r"c:/Users/aziel/Downloads/Assigment_Materials/Assignment_Materials/Autism_Support_Episodes.csv"
FIG_DIR  = r"c:/Users/aziel/Downloads/Project/Project/assignment/figures"
OUT_DIR  = r"c:/Users/aziel/Downloads/Project/Project/assignment/outputs"

print("Libraries imported successfully!")
```

- **`warnings.filterwarnings("ignore")`**：只隐藏粉红色版本警告（`Warning`），**不会隐藏真正的报错（`Error`）**；属于纯“美容代码”，删除对算法和结果 100% 无影响。
- **`sns.set_theme(style="whitegrid")`**：全局设置一次“白底 + 淡灰网格线”，后续整份 Notebook 的图表都会自动套用。
- **全大写变量名（`CSV_PATH` 等）**：Python 规范里表示顶部配置**常量（Constant）**，以后换路径只需改这一处。
- **字符串前的 `r`（`r"..."`）**：Raw String（原始字符串），防止 Windows 路径中的反斜杠被误判为转义字符（如 `\n`、`\t`）。
- **`print(...)`**：`import` 与赋值默认无输出，加一句打印当作运行成功的视觉确认信号。

### 3. 为什么 CSV 要读两次：`df_default` vs `raw_df`（Cell 3）

```python
df_default = pd.read_csv(CSV_PATH)
print("Default read shape:", df_default.shape)
df_default.info()

raw_df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
raw_df.head(5)
```

- **`df.shape`**：返回 `(行数 Row, 列数 Column)`，如 `(2551, 25)`（属性，**没有括号**）。
- **`df.info()`**：第一眼体检报告，迅速发现 3 个问题：
  1. 有 5 条全空行（`2551 - 2546`）；
  2. 除 `Recovery_Hours` 外，其余数字列都被脏字符污染成了 `object`/字符串；
  3. `Staff_Notes` 只有 74 条非空（97%+ 为空，后续直接删除）。
- **默认读取 `df_default` 的缺点**：只做了一半——偷偷把 `N/A`/`null` 转成 `NaN`，却把 `?`/`-`/`unknown` 留成普通文本，导致缺失值标准不统一。
- **无损原片读取 `raw_df`**：
  - `dtype=str`：强制所有 25 列都按纯文本读入。
  - `keep_default_na=False`：关闭默认 `NaN` 转换，保留所有原始字符，方便后面用统一黑名单 `BAD_MISSING` 精准审计并清洗。
- **`raw_df.head(5)`**：查看前 5 行；放在 Cell 最后一行不用 `print()`，Jupyter 会自动渲染成漂亮表格。

### 4. 整份代码的数据变身路线 & `ohe_A` vs `ohe_B`

> **`raw_df`（原片不动） → `df`（复制出来动刀清洗） → `clean_df`（2,400 行干净表） → `ohe_A / ohe_B`（True/False 打勾表）**

- **`ohe`（One-Hot 编码）**：把分类“填空题”转换成算法能看懂的 **`True / False` 打勾表**。
- **`ohe_A`（81 列，对照组）**：触发器太细碎（21 个叶子节点）+ 机器等分（`qcut`）→ 3% 支持度下 **0 条** trigger 规则。
- **`ohe_B`（67 列，主力版）**：触发器向上归类（9 个子类）+ 临床/领域门槛切分（`cut`）→ 3% 下 **63 条** trigger 规则，2.5% 下 **1,744 条** actionable rules。

### 5. 数据质量体检：全空行、重复行与隐藏占位符（Cell 4）

```python
# 1) 找出全空行并暂时过滤
empty_rows = (raw_df.apply(lambda col: col.str.strip() == "")).all(axis=1)
print("Completely empty rows:", empty_rows.sum())
df_audit = raw_df[~empty_rows].copy()

# 2) 查重与唯一值计数
print("Exact duplicate rows:         ", df_audit.duplicated().sum())
print("Duplicate Episode_ID (extra): ", df_audit["Episode_ID"].duplicated().sum())
print("Raw unique Person_IDs:        ", df_audit["Person_ID"].nunique(), "(should be 160)")

# 3) 逐列统计空白与文本占位符
BAD_MISSING = ["", "n/a", "na", "null", "unknown", "?", "-", "none"]

audit_list = []
for col in df_audit.columns:
    s = df_audit[col].str.strip()
    n_blank = (s == "").sum()
    n_text_na = s.str.lower().isin(BAD_MISSING[1:]).sum()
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

- **`lambda col: col.str.strip() == ""`**：匿名小函数，去掉每列前后空格后判断是否为空字符串。
- **`.apply(...)` + `.all(axis=1)`**：对每列执行判断后，按**行方向（`axis=1`）**检查是不是 25 列全空。
- **`~empty_rows` & `.copy()`**：`~` 表示布尔取反（保留非空行）；`.copy()` 避免后续修改触发 `SettingWithCopyWarning`。
- **查重与计数三件套**：
  - `(条件).sum()`：利用 `True=1, False=0` 统计满足条件的行数。
  - `df.duplicated().sum()`（整行完全重复）、`df["列"].duplicated().sum()`（某列重复，用来发现半重复 near-duplicate）、`df["列"].nunique()`（唯一值个数）。
- **切片 `BAD_MISSING[1:]`**：跳过索引 0 的 `""`，避免与 `n_blank` 重复计数；配合 `.str.lower().isin(...)` 一次性抓出大小写混合的占位符。
- **造汇总表万能套路**：`audit_list = []` → `for` 循环中 `audit_list.append({字典})` → 循环外 `pd.DataFrame(audit_list)`。
