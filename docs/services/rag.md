# 模型服务内网接口文档
> 适用范围：K8s集群内部Pod访问，Pod内网IP仅集群内互通，公网不可直接访问。

## 1. Embedding 向量模型
**服务地址**：`[http://10.42.0.233:8080](http://10.42.0.233:8080)`
**接口路径**：`POST /v1/embeddings`
**模型名称**：`bge-m3`
**请求头**：`Content-Type: application/json`

### 请求体
```json
{
  "input": "hello world",
  "model": "bge-m3"
}
```
- `input`：待向量化文本，支持字符串；如需批量传入，可使用数组 `["文本1","文本2"]`
- `model`：固定填 `bge-m3`

### curl 示例
```bash
curl -X POST [http://10.42.0.233:8080/v1/embeddings](http://10.42.0.233:8080/v1/embeddings) \
  -H "Content-Type: application/json" \
  -d '{
    "input": "hello world",
    "model": "bge-m3"
  }'
```

### 返回结构（OpenAI兼容格式）
```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "embedding": [0.01,0.02,...],
      "index": 0
    }
  ],
  "model": "bge-m3",
  "usage": {
    "prompt_tokens": 2
  }
}
```
- `embedding`：向量浮点数数组，用于向量库检索
- `index`：对应输入文本下标

---

## 2. Rerank 重排模型
**服务地址**：`[http://10.42.0.71:8080](http://10.42.0.71:8080)`
**接口路径**：`POST /v1/rerank`
**模型名称**：`bge-reranker-v2-m3`
**请求头**：`Content-Type: application/json`

### 请求体
```json
{
  "query": "什么是向量数据库",
  "documents": [
    "向量数据库用来存储embedding向量",
    "大模型可以做文本生成",
    "Reranker用来重排检索结果"
  ]
}
```
- `query`：用户原始查询问题
- `documents`：候选文档片段数组，待重排的文本列表

### curl 示例
```bash
curl -X POST [http://10.42.0.71:8080/v1/rerank](http://10.42.0.71:8080/v1/rerank) \
  -H "Content-Type: application/json" \
  -d '{
    "query": "什么是向量数据库",
    "documents": [
      "向量数据库用来存储embedding向量",
      "大模型可以做文本生成",
      "Reranker用来重排检索结果"
    ]
  }'
```

### 返回结构
```json
{
  "id":"rerank-xxxx",
  "object":"rerank",
  "model":"bge-reranker-v2-m3",
  "results":[
    {
      "index":0,
      "document":{"text":"向量数据库用来存储embedding向量"},
      "relevance_score":0.997498
    },
    {
      "index":1,
      "document":{"text":"大模型可以做文本生成"},
      "relevance_score":0.007846
    }
  ],
  "usage":{"prompt_tokens":0,"total_tokens":0}
}
```
- `results`：重排结果列表
- `index`：对应输入`documents`数组原始下标
- `relevance_score`：相关性分数，取值`[0,1]`，**分数越高代表越相关**

---
