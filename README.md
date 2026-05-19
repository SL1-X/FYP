# 智能问答系统 项目

一个基于 Flask 和 LangChain 的轻量级 RAG（检索增强生成）应用，支持文档上传、知识库管理、智能问答等功能。

## 功能特性

- 📄 支持多种文档格式上传（PDF、DOCX、XLSX、PPTX、TXT、MD、CSV）
- 🗄️ 支持本地存储和 MinIO 对象存储
- 🔍 支持多种向量数据库（Chroma、Milvus）
- 🤖 支持多种 LLM 模型（DeepSeek、OpenAI、Ollama）
- 💬 智能问答和对话管理
- 🔐 用户认证和权限管理
- 📊 知识库管理和文档检索

## 环境要求

- Python 3.13 或更高版本
- MySQL 5.7+ 或 8.0+
- uv 包管理器（推荐）
- Docker 和 Docker Compose（可选，用于 Milvus）

## 快速启动

### 1. 安装依赖

#### 使用 uv（推荐）

```bash
# 安装 uv（如果尚未安装）
pip install uv

# 使用 uv 安装依赖
uv sync

# 确保mysql数据库已运行且已创建rag数据库
# 使用 uv 启动项目
uv run main.py
```

### 2. 配置数据库

#### 方式一：使用本地 MySQL

```bash
# 登录 MySQL
mysql -u root -p

# 创建数据库
CREATE DATABASE rag CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

# 创建用户（可选）
CREATE USER 'rag_user'@'localhost' IDENTIFIED BY 'your_password';
GRANT ALL PRIVILEGES ON rag.* TO 'rag_user'@'localhost';
FLUSH PRIVILEGES;
```

#### 方式二：使用 Docker 快速启动 MySQL

```bash
docker run --name rag-mysql \
  -e MYSQL_ROOT_PASSWORD=123456 \
  -e MYSQL_DATABASE=rag \
  -p 3306:3306 \
  -d mysql:8.0
```

### 3. 启动向量数据库

#### 使用 Chroma（默认，无需额外配置）

Chroma 会自动在本地创建，无需额外配置。

#### 使用 Milvus（可选）

```bash
# 启动 Milvus 及其依赖服务
docker-compose up -d

# 检查服务状态
docker-compose ps
```

### 4. 启动应用

```bash
# 激活虚拟环境
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# 启动应用
uv run main.py
```

启动成功后，你会看到类似以下的输出：

```
INFO - 正在启动RAG服务器在0.0.0.0:5000
 * Running on http://0.0.0.0:5000
```

### 5. 访问应用

在浏览器中打开：`http://localhost:5000`

## 项目结构

```
├── app/                    # 应用主目录
│   ├── blueprints/        # Flask 蓝图
│   │   ├── auth.py       # 认证相关路由
│   │   ├── chat.py       # 聊天相关路由
│   │   ├── document.py   # 文档相关路由
│   │   ├── knowledgebase.py  # 知识库相关路由
│   │   ├── settings.py   # 设置相关路由
│   │   └── utils.py      # 工具路由
│   ├── models/           # 数据模型
│   ├── services/         # 业务逻辑层
│   ├── templates/        # HTML 模板
│   └── utils/           # 工具函数
├── chroma_db/           # Chroma 向量数据库存储
├── logs/               # 日志文件
├── storages/           # 文件存储目录
├── main.py            # 应用入口
├── pyproject.toml     # 项目配置
└── docker-compose.yml # Docker Compose 配置
```

## GitHub 上传建议

为避免仓库臃肿，以下目录默认仅本地保留（已在 `.gitignore` 中忽略）：

- `logs/`
- `chroma_db/`
- `storages/`
- `cache/`
- `exports/`
- `Embedding/`
- `Reranker/`
- `.venv/`
- `.uv_cache/`
- `docs/reports/`

敏感配置请放在 `.env`，仓库只保留 `.env.example` 模板。

## 开发说明

### 添加新的依赖

```bash
uv add package-name
```

## Judge 训练

项目里已经补好了基于评测集训练 judge / evaluator 的最小流程，适合训练一个二分类交叉编码器，用来判断回答是否被证据支持、是否应该拒答。

### 1. 构建训练样本

```bash
uv run python scripts/build_judge_train_dataset.py \
  --dataset eval_dataset_ca942_5docs_advanced.json \
  --output exports/judge_train_ca942_5docs_advanced.jsonl
```

### 2. 训练 CrossEncoder Judge

```bash
uv run python scripts/train_judge_cross_encoder.py \
  --dataset exports/judge_train_ca942_5docs_advanced.jsonl \
  --output-dir exports/models/judge_ca942_5docs_advanced_minilm \
  --epochs 5 \
  --batch-size 8
```

训练脚本会输出 `train/val/test` 样本数、每轮 loss，以及验证集和测试集上的二分类指标。

### 3. 在离线评测里启用 Judge

```bash
uv run python scripts/run_eval_v2.py \
  --dataset eval_dataset_ca942_5docs_advanced.json \
  --kb-id ca942ba72cf847abae4a2311d52663d4 \
  --judge-model-dir exports/models/judge_ca942_5docs_advanced_minilm \
  --judge-threshold 0.5
```

启用后，评测报告会额外输出每题的 `judge_eval`，以及 summary 里的 `judge.avg_score` 和 `judge.pass_rate`，方便你比较不同检索参数的整体支撑质量。

## Reranker Parquet 训练

如果你已经有类似 `Reranker/train-00000-of-00005.parquet` 这种分片数据（字段包含 `query`、`pos_text`、`negs_text`、`negs_score`），可以直接训练本地 CrossEncoder reranker。

### 0. 安装 Parquet 依赖

```bash
uv add pyarrow
```

### 1. 先跑 20% 冒烟训练（推荐）

```bash
uv run python scripts/train_reranker_from_parquet.py \
  --parquet-glob "Reranker/*.parquet" \
  --output-dir exports/models/reranker_smoke_bge_m3 \
  --model-name BAAI/bge-reranker-v2-m3 \
  --sample-ratio 0.2 \
  --max-negatives-per-query 6 \
  --epochs 1 \
  --batch-size 8 \
  --learning-rate 2e-5
```

### 2. 全量训练

```bash
uv run python scripts/train_reranker_from_parquet.py \
  --parquet-glob "Reranker/*.parquet" \
  --output-dir exports/models/reranker_full_bge_m3 \
  --model-name BAAI/bge-reranker-v2-m3 \
  --sample-ratio 1.0 \
  --max-negatives-per-query 6 \
  --epochs 1 \
  --batch-size 8 \
  --learning-rate 2e-5
```

脚本会自动按 `query` 做确定性 `train/val/test` 切分，避免同 query 泄漏；并输出每轮 loss、二分类指标以及 `MRR@10 / NDCG@10`。

## Embedding Triplet 训练数据

如果你要为英文问句和英文源文档构建 embedding triplet 训练集，可以先导出带正文的 chunk，再基于评测集生成 `query / positive / negative` 样本。这个 workflow 当前是为 English questions over English source documents 设计的。

### 1. 导出 chunk（包含正文）

```bash
uv run python scripts/export_chunks.py \
  --kb-id ca942ba72cf847abae4a2311d52663d4 \
  --output exports/chunks_ca942_full.json \
  --include-content
```

### 2. 构建 embedding triplets

```bash
uv run python scripts/build_embedding_train_dataset.py \
  --dataset eval_dataset_ca942_5docs_advanced.json \
  --chunks exports/chunks_ca942_full.json \
  --output exports/embedding_triplets_ca942.jsonl \
  --embedding-model sentence-transformers/all-MiniLM-L6-v2
```

导出的每条 triplet 至少会包含 `query`、`positive`、`negative` 和 `split`。后续训练脚本要求 `split` 必须是 `train`、`val` 或 `test` 之一。

### 3. 清洗 embedding triplets

如果你想在训练前再做一次保守的规则清洗，可以对导出的 triplets 跑一个 English-only 的清洗 pass。这个步骤会尽量只处理明显异常或不自然的英文 triplets，避免过度修改样本。

```bash
uv run python scripts/clean_embedding_triplets.py \
  --input exports/embedding_triplets_ca942.jsonl \
  --output exports/embedding_triplets_ca942_clean.jsonl \
  --report exports/embedding_triplets_ca942_clean_report.json
```

如果你要训练 embedding 模型，默认应该使用清洗后的 `exports/embedding_triplets_ca942_clean.jsonl`，把原始 `embedding_triplets_ca942.jsonl` 视为清洗前的中间产物即可。清洗报告 `exports/embedding_triplets_ca942_clean_report.json` 会列出保留条数和删除原因，方便你先检查数据质量再开训。

### 4. 训练本地 embedding 模型

清洗后的 triplets 可以直接喂给本地 `SentenceTransformer` 双塔训练脚本。这个训练流程默认面向英文问句和英文源文档，训练时使用 `MultipleNegativesRankingLoss`，会输出一个本地模型目录，并在 stdout 打印 JSON summary，其中包含 `train/val/test` 样本数、每轮训练 loss，以及轻量的 positive-vs-negative 相似度指标。

```bash
uv run python scripts/train_embedding_model.py \
  --dataset exports/embedding_triplets_ca942_clean.jsonl \
  --output-dir exports/models/embedding_ca942_minilm \
  --model-name sentence-transformers/all-MiniLM-L6-v2 \
  --epochs 3 \
  --batch-size 8 \
  --learning-rate 2e-5
```

## Eval Annotation Drafts

如果你已经上传了新的英文文档，但还没有对应的英文评测集，可以先直接从知识库生成一个待人工标注的 eval draft。

```bash
uv run python scripts/build_eval_annotation_draft.py \
  --kb-id 6e149b78cd22477ead4b1661032c364f \
  --output exports/eval_annotation_draft_6e149b78.json \
  --questions-per-doc 2 \
  --min-chars 200 \
  --include-content-preview 240
```

这个输出会尽量贴近现有 `eval_dataset` schema，所以你补完英文 `question`、`claim`、`ideal_answer` 之后，就能继续接后面的 retrieval eval 和 embedding triplet workflow。具体怎么填写可以看 [docs/annotation_guide_eval_draft.md](/Users/sherlock/Desktop/RAG/smart_rag_v4_settings/docs/annotation_guide_eval_draft.md)。

## 许可证

MIT License
