# English Pronunciation Scoring API

英语发音评分系统 —— 基于 OpenAI Whisper 的语音识别与自定义评分算法。

## 功能特性

- 🎤 **语音识别**：使用 OpenAI Whisper 模型进行高精度英语语音识别
- 📊 **多维评分**：从准确度、流畅度、完整度三个维度进行评分
- 🔤 **逐词评分**：提供每个单词的发音准确度和 IPA 音标对比
- 💡 **智能反馈**：针对发音问题给出具体改善建议
- 🎵 **音频分析**：分析语速、停顿等流畅度指标
- 📝 **题目管理**：管理员可以录入英语题目（英文+中文），支持 CRUD 操作
- 🎯 **答题练习**：用户浏览题目列表，选择题目后录音提交，自动评分

## 技术栈

- **后端框架**: FastAPI
- **语音识别**: OpenAI Whisper
- **数据库**: PostgreSQL + SQLAlchemy (async)
- **音频处理**: librosa, soundfile
- **文本对齐**: 动态规划 + IPA 音标对比
- **评分指标**: WER (Word Error Rate), 字符相似度, IPA 相似度

## 快速开始

### 1. 环境准备

确保已安装 Python 3.10/3.11、ffmpeg 和 PostgreSQL：

```bash
# macOS
brew install ffmpeg postgresql

# Ubuntu
sudo apt update && sudo apt install ffmpeg postgresql
```

创建数据库：

```bash
createdb say_hi
```

### 2. 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # macOS/Linux

# 安装依赖
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，根据需要调整 Whisper 模型大小
```

### 4. 启动服务

```bash
# 开发模式（自动重载）
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 或者
python run.py
```

### 5. 访问 API 文档

启动后访问 http://localhost:8000/docs 查看交互式 API 文档 (Swagger UI)。

## API 接口

### POST `/api/v1/score` - 发音评分

上传录音文件和参考文本，获取发音评分。

**请求参数** (multipart/form-data):

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `audio` | File | ✅ | 录音文件 (支持 wav, mp3, m4a, flac, ogg, webm) |
| `reference_text` | String | ✅ | 参考英文文本 |

**curl 示例**:

```bash
curl -X POST http://localhost:8000/api/v1/score \
  -F "audio=@recording.wav" \
  -F "reference_text=Hello, how are you today?"
```

**响应示例**:

```json
{
  "overall_score": 82.5,
  "accuracy_score": 85.0,
  "fluency_score": 78.3,
  "completeness_score": 90.0,
  "reference_text": "Hello, how are you today?",
  "recognized_text": "Hello, how are you today?",
  "word_scores": [
    {
      "word": "hello",
      "recognized_word": "hello",
      "ipa_reference": "hɛˈloʊ",
      "ipa_recognized": "hɛˈloʊ",
      "accuracy_score": 100.0,
      "is_correct": true,
      "feedback": "发音正确 ✓"
    }
  ],
  "feedback": "👍 发音不错，还有一些可以改善的地方。"
}
```

### 题目管理 API

#### POST `/api/v1/questions` - 创建题目

```bash
curl -X POST http://localhost:8000/api/v1/questions \
  -H "Content-Type: application/json" \
  -d '{"english_content": "Hello, how are you today?", "chinese_content": "你好，你今天怎么样？"}'
```

#### GET `/api/v1/questions` - 获取题目列表

```bash
# 分页查询
curl "http://localhost:8000/api/v1/questions?page=1&page_size=20"

# 关键字搜索
curl "http://localhost:8000/api/v1/questions?keyword=hello"
```

#### GET `/api/v1/questions/{id}` - 获取题目详情

```bash
curl http://localhost:8000/api/v1/questions/{question_id}
```

#### PUT `/api/v1/questions/{id}` - 更新题目

```bash
curl -X PUT http://localhost:8000/api/v1/questions/{question_id} \
  -H "Content-Type: application/json" \
  -d '{"english_content": "Hi, how are you doing?"}'
```

#### DELETE `/api/v1/questions/{id}` - 删除题目

```bash
curl -X DELETE http://localhost:8000/api/v1/questions/{question_id}
```

### 用户答题 API

#### POST `/api/v1/practice/{question_id}/score` - 答题评分

用户选择一道题目后，上传录音进行评分。系统自动使用题目的英文内容作为参考文本。

```bash
curl -X POST http://localhost:8000/api/v1/practice/{question_id}/score \
  -F "audio=@recording.wav"
```

**响应**（在原有评分基础上额外包含题目信息）：

```json
{
  "question_id": "uuid-here",
  "chinese_content": "你好，你今天怎么样？",
  "overall_score": 82.5,
  "accuracy_score": 85.0,
  "fluency_score": 78.3,
  "completeness_score": 90.0,
  "reference_text": "Hello, how are you today?",
  "recognized_text": "Hello, how are you today?",
  "word_scores": [...],
  "feedback": "👍 发音不错，还有一些可以改善的地方。"
}
```

### GET `/api/v1/health` - 健康检查

```bash
curl http://localhost:8000/api/v1/health
```

## 评分算法说明

### 整体评分 (Overall Score)
加权平均：`准确度 × 50% + 流畅度 × 25% + 完整度 × 25%`

### 准确度 (Accuracy Score)
- 使用动态规划对齐参考文本和识别文本的单词
- 每个单词通过字符相似度 (40%) + IPA 音标相似度 (60%) 综合评分
- 所有单词准确度的平均值即为整体准确度

### 流畅度 (Fluency Score)
- **Whisper 置信度**：模型对识别结果的置信度
- **语速分析**：评估是否在合理的语速范围内 (100-200 词/分钟)
- **停顿分析**：检测不自然的长停顿

### 完整度 (Completeness Score)
- 基于 WER (Word Error Rate) 计算
- 衡量用户是否完整朗读了所有单词

## Whisper 模型选择

| 模型 | 参数量 | 速度 | 精度 | 推荐场景 |
|------|--------|------|------|----------|
| tiny | ~39M | ⚡⚡⚡⚡ | ⭐ | 快速测试 |
| base | ~74M | ⚡⚡⚡ | ⭐⭐ | 开发环境 |
| small | ~244M | ⚡⚡ | ⭐⭐⭐ | 生产环境 (推荐) |
| medium | ~769M | ⚡ | ⭐⭐⭐⭐ | 高精度需求 |
| large | ~1550M | 🐢 | ⭐⭐⭐⭐⭐ | 最高精度 |

## 项目结构

```
say-hi/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI 应用入口
│   ├── database.py             # 数据库连接配置
│   ├── models/
│   │   ├── __init__.py
│   │   ├── schemas.py          # Pydantic 数据模型
│   │   └── question.py         # SQLAlchemy 题目模型
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── questions.py        # 题目管理 CRUD 路由
│   │   └── practice.py         # 用户答题评分路由
│   └── services/
│       ├── __init__.py
│       ├── whisper_service.py   # Whisper 语音识别服务
│       └── scoring_service.py   # 发音评分服务
├── tests/
│   └── test_scoring.py         # 单元测试
├── .env                        # 环境变量配置
├── .env.example                # 环境变量示例
├── requirements.txt            # Python 依赖
├── run.py                      # 启动脚本
└── README.md                   # 项目说明
```

## License

MIT