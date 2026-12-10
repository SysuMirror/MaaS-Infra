# 人脸录入 / 识别服务（face-service）

对外提供 **人脸注册（1:N 底库）**、**人脸识别（1:N）**、**人脸比对（1:1）** 的生产级 HTTP API。
使用开源 **InsightFace** 模型（SCRFD 检测 + ArcFace ResNet-50 识别），ONNX Runtime **CUDA** 推理
（借 GPU 2，CPU 自动兜底），并内置 **被动防伪（MiniFASNetV2）+ 动态挑战活体** 与 **不存原图** 的隐私模式。

- 唯一公网出口：**`https://ai.ssemarket.cn/face/...`**（Pod 8080 → 网关 `rag-proxy` → 本服务 `127.0.0.1:8095`）
- 数据：本地 SQLite 索引 + 每人 `person.json` 源文件（**只存 512 维特征，不存人脸照片**）+ **MinIO 对象存储备份**（桶 `qwen-3.8-flash`，前缀 `face/`）
- 多租户：每个 API key 的人脸底库 **严格隔离**（所有查询按 `key_id` 过滤，对象前缀也按 key 命名）
- 进程守护：supervisor `[program:face-service]`，Pod 重建后自动拉起

```
客户端 ──HTTPS──> ai.ssemarket.cn:443 ──frps/nginx──> Pod:8080 rag-proxy
                                                     └─ /face/* ──> 127.0.0.1:8095 face-service
                                                                     ├─ ONNX Runtime (CUDA, GPU 2; CPU fallback)
                                                                     ├─ data/  (SQLite + person.json, embeddings only)
                                                                     └─ MinIO qwen-3.8-flash/face/...
```

> **模型许可提示**：InsightFace 的代码是 MIT，但官方发布的 `buffalo_l` 模型权重声明为
> **仅限非商业研究用途**。对外商业生产前请向 InsightFace 申请商业授权，或替换为自有授权权重
> （替换方式见 §8）。

---

## 1. 接入流程总览（给应用方）

```
① 申请 key           POST /face/v1/keys/apply            → 拿到 request_id + request_secret
② 等管理员审批       GET  /face/v1/keys/apply/{id}       → status: pending / approved / rejected
③ 领取 key（仅一次） POST /face/v1/keys/apply/{id}/retrieve → 拿到 face_sk_...
④ 调业务接口         X-API-Key: face_sk_...
```

- `request_secret` 只在申请时返回一次，**不会**出现在审批/查询接口里。丢了只能重新申请。
- `api_key` 只在审批（管理员侧）或领取（应用侧）时各显示一次；服务端只存 **SHA-256 哈希**。
- 管理员默认**人工审批**（`api_keys.auto_approve=false`）。审批入口见 §7。

### 1.1 申请 API key

```bash
curl -s https://ai.ssemarket.cn/face/v1/keys/apply \
  -H 'Content-Type: application/json' \
  -d '{
    "app_name": "gate-access",
    "contact": "ops@example.com",
    "purpose": "办公楼门禁刷脸，底库约 500 人",
    "requested_scopes": ["read", "write"]
  }'
```

```json
{
  "ok": true,
  "request_id": "req_3ea1c58b2d04429fb2f9",
  "data": {
    "request_id": "req_...",
    "request_secret": "reqsec_...",
    "status": "pending",
    "expires_at": "2026-11-24T..."
  }
}
```

**保存好 `request_secret`**。之后轮询状态：

```bash
curl -s https://ai.ssemarket.cn/face/v1/keys/apply/req_xxx
```

审批通过后领取 key（只能成功领取一次；第二次返回 `410 already_delivered`）：

```bash
curl -s -X POST https://ai.ssemarket.cn/face/v1/keys/apply/req_xxx/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"request_secret": "reqsec_..."}'
```

```json
{"ok": true, "data": {"api_key": "face_sk_...", "key_id": "key_...", "scopes": ["read","write"], ...}}
```

key 的安全存放：只放服务端环境变量 / 密钥管理系统，**不要**写进前端代码、git、日志。

---

## 2. 认证与租户隔离

- 请求头：`X-API-Key: face_sk_...`，或 `Authorization: Bearer face_sk_...`
- scope：`read`（识别/查询/取图）、`write`（注册/加脸/删除）
- 每个 key 有独立的：人员表、人脸向量、对象前缀、速率限制、配额（默认 1000 人）
- 识别/比对/查询 **永远不会** 返回其它 key 的底库；跨 key 访问 `person_id` 返回 `404`
- 管理接口：`X-Admin-Key: <secrets/admin.key 内容>`（与 API key 完全分离）

查看自己的 key 信息与用量：

```bash
curl -s https://ai.ssemarket.cn/face/v1/me -H "X-API-Key: $FACE_KEY"
```

默认限流 **10 req/s/key**（按令牌桶；管理员可在审批时调整），超限返回 `429` + `Retry-After`。

---

## 3. 注册人员

一个人员 = 一个 `external_id`（业务侧主键，如工号/学号）+ 1~10 张人脸。注册时可以一次带多张图
（多角度更好），也可以先建人再逐张加脸。

### 3.1 创建人员（multipart 上传，推荐）

```bash
curl -s https://ai.ssemarket.cn/face/v1/persons \
  -H "X-API-Key: $FACE_KEY" \
  -F 'external_id=employee-42' \
  -F 'name=张三' \
  -F 'metadata={"dept":"R&D"}' \
  -F 'images=@face1.jpg' \
  -F 'images=@face2.jpg'
```

### 3.2 创建人员（JSON base64）

```bash
curl -s https://ai.ssemarket.cn/face/v1/persons \
  -H "X-API-Key: $FACE_KEY" -H 'Content-Type: application/json' \
  -d "{\"external_id\":\"employee-42\",\"name\":\"张三\",\"image_b64\":\"$(base64 -w0 face1.jpg)\"}"
```

支持字段：

| 字段 | 必填 | 说明 |
|---|---|---|
| `external_id` | 否 | 业务主键，同一 key 内唯一（建议必填，便于后续按业务 ID 找人） |
| `name` | 否 | 显示名 |
| `metadata` | 否 | 任意 JSON 对象（≤16 KB），原样返回，可存部门/标签等 |
| `choose_largest` | 否 | 图里有多张脸时取最大的一张（默认报 `multiple_faces`） |
| `idempotency-key` 请求头 | 否 | 同 key 下重复提交同内容会返回首次结果（24h），避免重试造成重复人员 |

图片要求：JPEG/PNG/WebP，单张 ≤10 MB，最长边自动缩到 ≤4096，EXIF 会自动剥离（含 GPS）。
建议正脸、清晰、脸部 ≥100×100 像素；戴墨镜/口罩/大角度侧脸会显著降低识别率。

响应（`201`）：返回 `person_id`、`external_id`、`faces[]`（每张脸的 `face_id/bbox/det_score/quality`）。
列表接口返回的每个人员带 `face_count`。

### 3.3 给已有人员加脸

```bash
curl -s https://ai.ssemarket.cn/face/v1/persons/per_xxx/faces \
  -H "X-API-Key: $FACE_KEY" \
  -F 'images=@another-angle.jpg'
```

默认最多 **10 张脸/人**（`limits.max_faces_per_person`），超出返回 `400 too_many_faces`。
建议每人 2~3 张不同角度/光照的图。

### 3.4 删除 / 解绑

按 `person_id` 删除整人：

```bash
curl -s -X DELETE https://ai.ssemarket.cn/face/v1/persons/per_xxx -H "X-API-Key: $FACE_KEY"
```

按业务方自己的账号 id（`external_id`）解绑，**幂等**：

```bash
# 默认 ignore_missing=true：未注册/已解绑也返回 200 {"deleted": false, "reason": "not_found"}
curl -s -X DELETE 'https://ai.ssemarket.cn/face/v1/persons?external_id=account_123' \
  -H "X-API-Key: $FACE_KEY"

# 需要严格语义时加 ignore_missing=false：找不到返回 404
curl -s -X DELETE 'https://ai.ssemarket.cn/face/v1/persons?external_id=account_123&ignore_missing=false' \
  -H "X-API-Key: $FACE_KEY"
```

只删其中一张模板（例如换脸时替换某一张，保留其余）：

```bash
curl -s -X DELETE https://ai.ssemarket.cn/face/v1/persons/per_xxx/faces/fac_xxx \
  -H "X-API-Key: $FACE_KEY"
# → {"person_id": "...", "face_id": "...", "deleted": true,
#    "person_deleted": false, "face_count": 2}
```

删掉最后一张模板时该 person 会被自动删除（`person_deleted: true`），不会留下空 person。
删除会同时删除本地记录、特征与 MinIO 对象（异步删除队列，最终一致）。本服务默认不存人脸图片。
**删除不可恢复**；如需合规留痕，请先导出台账。

> 账号 ↔ 人脸 的绑定关系由调用方（如 UniSSO 的 `user_faces`）维护。
> 解绑某个账号 = 删掉自己的绑定行；**仅当该 person 不再被任何账号绑定时**才调用上面的 Face 删除接口。

---

## 4. 识别（1:N）

```bash
curl -s https://ai.ssemarket.cn/face/v1/recognize \
  -H "X-API-Key: $FACE_KEY" \
  -F 'image=@probe.jpg' \
  -F 'min_score=0.5' \
  -F 'top_k=1'
```

```json
{
  "ok": true,
  "data": {
    "threshold": 0.5,
    "top_k": 1,
    "width": 1280, "height": 720,
    "faces": [{
      "bbox": [412.1, 130.5, 512.7, 256.3],
      "det_score": 0.91,
      "quality": 182.4,
      "match": {
        "score": 0.87,
        "person": {"person_id": "per_...", "external_id": "employee-42", "name": "张三", "metadata": {}},
        "face_id": "fac_..."
      },
      "candidates": [ ... top_k ... ]
    }],
    "total_ms": 268.3
  }
}
```

- 图内多张脸会逐个返回；`match=null` 表示该脸在底库中无匹配（低于阈值或库为空）。
- `score` 是余弦相似度（0~1）。经验值：同一人 >0.6，不同人 <0.3；`0.5` 是保守默认阈值。
- 批量：一次最多 **8 张图**（`images` 重复字段），响应 `data.images[]` 按顺序返回。
- `max_faces` 可限制每图最多处理几张脸（默认 20，上限 50）。
- 每张脸还会返回 `pad_score`（被动防伪，0~1，越高越像活体）。传 `require_live=true` 时低于阈值会直接 400 `spoof_suspected`。
- **单张照片可被复制/翻拍**；登录场景请使用 §4.1 的动态活体接口，不要只依赖单图识别。

### 4.1 动态活体（挑战帧）——登录/注册推荐

```
① POST /face/v1/liveness/session   {"purpose":"login"}  → session_id + 随机动作 challenge
② 浏览器按 challenge 采集 3~8 帧（建议 8~12 fps，2~3 秒）
③ POST /face/v1/recognize/live     多帧 + session_id    → 活体判定 + 1:N 结果
```

```bash
# 1) 取会话（challenge ∈ turn_left / turn_right / look_up / look_down）
curl -s -X POST https://ai.ssemarket.cn/face/v1/liveness/session \
  -H "X-API-Key: $FACE_KEY" -H 'Content-Type: application/json' \
  -d '{"purpose":"login"}'

# 2) 回传连续帧（multipart，重复字段 frames；至少 3 帧、最多 8 帧）
curl -s -X POST https://ai.ssemarket.cn/face/v1/recognize/live \
  -H "X-API-Key: $FACE_KEY" \
  -F 'session_id=live_xxx' -F 'min_score=0.6' \
  -F 'frames=@f1.jpg' -F 'frames=@f2.jpg' -F 'frames=@f3.jpg'
```

判定同时要求：

1. **动作完成**：5 点关键点算出的头部姿态在指定轴上的变化量 ≥ 阈值（`yaw_delta=0.08` / `pitch_delta=0.03`）；
2. **同一人**：各帧特征与**中心帧（medoid）**的余弦相似度中位数 ≥ `min_identity_score=0.45`，
   且不一致帧最多 1 帧；默认 **`identity_enforce=false`（只观测、不拦截）**——真人做大幅度
   抬头/转头时 ArcFace 相似度会明显下降（实测同一人最低 0.15），强制拦截会误拒。
3. **被动防伪**：每帧算出 `pad_score`，多帧取中位数（`pad.aggregate=median`）；
   默认 `pad.enforce=false`（**只观测、不拦截**），因为 PAD 尚未用真实摄像头标定。静态照片依然过不了第 1 条。

任一不满足 → 400，`error.code` 为 `challenge_not_completed` / `identity_mismatch` / `spoof_suspected` / `too_few_usable_frames`，
`error.details` 给出实测值（含逐帧 `frames_detail`：yaw/pitch/pad/det/quality）。会话 **一次性**（用后即废）、
默认 120 秒过期；失败后重新申请会话。

**单帧容错**：某一帧糊了、过曝、或只有半张脸，只跳过该帧（`skipped_frames`），不会整单拒绝；
只有可用帧少于 `min_frames` 才返回 `too_few_usable_frames`。

1:N 会**用全部可用帧分别检索、取分数最高的一帧**（`match_frame` 为命中的上传帧序号），
避免动作过程中最清晰的那帧反而不是最佳 probe；阈值仍按 `login_threshold=0.6`。

注册用 `POST /face/v1/persons/live`（字段同注册接口 + `session_id`，purpose=`enroll`），只保存最佳帧的特征。

> PAD 模型（MiniFASNetV2）尚未用真实手机/摄像头样本标定；公开数据集照片通常会被判为 replay。
> 需要严格防翻拍时再设 `liveness.pad.enforce=true`，并先用真实设备样本校准 `pad.threshold`。

**1:1 比对**（不建底库，直接比两张脸）：

```bash
# 与已注册人员比（person_id 或 external_id 二选一）
curl -s https://ai.ssemarket.cn/face/v1/verify -H "X-API-Key: $FACE_KEY" \
  -F 'image=@probe.jpg' -F 'external_id=employee-42'

# 两张图直接比（第一张 probe，第二张 reference）
curl -s https://ai.ssemarket.cn/face/v1/verify -H "X-API-Key: $FACE_KEY" \
  -F 'images=@probe.jpg' -F 'images=@reference.jpg' -F 'min_score=0.5'
```

---

## 5. 查询与取图

```bash
GET /face/v1/persons?q=张&limit=50&offset=0      # 按 external_id / name / metadata 模糊搜
GET /face/v1/persons/{person_id}                  # 人员详情（含 face 列表）
GET /face/v1/persons/{person_id}/faces/{face_id}/image   # 默认 404 image_not_stored（不存原图）
DELETE /face/v1/persons/{person_id}                 # 删除整人
DELETE /face/v1/persons/{person_id}/faces/{face_id} # 删除单张模板（最后一张则连人删除）
DELETE /face/v1/persons?external_id=...             # 按业务账号 id 解绑（默认幂等）
```

`GET` 接口需要 `read` scope，且只能访问本 key 的数据。
本服务 `storage.store_face_images=false`：**原始照片不落盘、不进 MinIO、不可回取**，只保留 512 维特征。
如确有需要（例如客户要求留档），改成 `true` 并重启后，新注册的图才会保存；已注册人员不会补图。

---

## 6. 错误格式与错误码

所有错误统一信封：

```json
{"ok": false, "error": {"code": "invalid_api_key", "message": "..."}, "request_id": "req_..."}
```

| HTTP | code | 含义 / 处理 |
|---|---|---|
| 400 | `invalid_field` / `invalid_json` / `invalid_image` / `invalid_metadata` | 参数问题，按 message 修正 |
| 400 | `no_face` | 图里没有可用人脸（太小/太糊/遮挡） |
| 400 | `multiple_faces` | 注册图有多张脸；裁剪或传 `choose_largest=true` |
| 400 | `missing_image` / `missing_reference` / `too_many_faces` | 少了图片/比对参照 / 单人脸数超限 |
| 401 | `missing_api_key` / `invalid_api_key` | 没带/带错 key |
| 403 | `insufficient_scope` / `key_revoked` / `key_expired` / `quota_exceeded` | scope 不足 / key 被吊销 / 过期 / 超人数配额 |
| 400 | `challenge_not_completed` / `identity_mismatch` / `spoof_suspected` | 活体失败（未做动作 / 帧间不是同一人 / 疑似翻拍）；后两者需显式开启 `identity_enforce` / `pad.enforce` |
| 400 | `too_few_usable_frames` | 上传的帧里能用的不足 `min_frames`（糊/遮挡/多脸/无人脸），按 `error.details.skipped_frames` 重拍 |
| 400 | `missing_session` / `too_few_frames` / `session_expired` | 没带 session_id / 帧数不足 / 会话过期 |
| 404 | `not_found` | 人员、脸、申请单不存在（或不属于本 key） |
| 404 | `image_not_stored` | 本服务只存特征，不存原图（设计如此） |
| 409 | `conflict` | external_id 重复 / 申请单已审批 |
| 410 | `already_delivered` | key 已领取过（需管理员轮换） |
| 413 | `payload_too_large` / `too_many_images` | 单图 >10MB / 请求 >64MB / 批量超限 |
| 429 | `rate_limited` | 超过每 key 速率限制（看 `Retry-After`） |
| 503 | `not_ready` / `model_not_ready` | 服务启动中（模型加载约 2s），稍后重试 |

`request_id` 在响应体与 `X-Request-Id` 头里都有，排障时提供给管理员。

---

## 7. 运维手册（管理员）

### 7.1 服务管理

```bash
supervisorctl -c /home/cloud/deploy/supervisord.conf status face-service
supervisorctl -c /home/cloud/deploy/supervisord.conf restart face-service
tail -f /home/cloud/deploy/logs/face-service.out.log
curl -s http://127.0.0.1:8095/face/health | python3 -m json.tool
```

> 重启 face-service 不影响网关和推理引擎；但**改网关（rag-proxy）属于停服操作，需用户同意**。

### 7.2 审批 API key

管理员密钥文件：`/home/cloud/face-service/secrets/admin.key`（`umask 077`，**不要外传/写入文档**）。

```bash
cd /home/cloud/face-service
./facectl requests --status pending
./facectl approve req_xxx --scopes read,write --rps 10 --max-persons 1000 --expires-days 365
./facectl reject req_xxx --note "用途说明不足"
./facectl keys                      # 所有 key（不含明文）
./facectl revoke key_xxx --reason "泄露"
./facectl stats
./facectl audit --limit 50
./facectl backup                    # 手动触发一次 DB 快照
```

`facectl` 默认连本机 `127.0.0.1:8095/face`；也可以 `--url https://ai.ssemarket.cn/face`
（需把 admin key 放进 `FACE_ADMIN_KEY` 环境变量，仍然不要落到磁盘/git）。

审批后 key 明文会显示一次 → 通过安全渠道交付申请方；申请方也可凭 `request_secret` 自行领取。

### 7.3 数据与备份

| 内容 | 本地（持久盘） | MinIO（`qwen-3.8-flash`） |
|---|---|---|
| 人员源文件（含特征） | `data/keys/<key_id>/persons/<person_id>/person.json` | `face/keys/.../person.json` |
| 人脸原图 | **不保存**（`store_face_images=false`） | **不保存** |
| SQLite 索引 | `data/face.db`（WAL） | `face/db/face.db`（每 5 分钟快照） |
| 审计 | `data/audit/audit-YYYY-MM-DD.jsonl` | `face/audit/audit-YYYY-MM-DD.jsonl` |

- 上传/删除是**异步队列**，失败会留在 `backup_state` / `pending_deletes` 里由维护线程重试；
  `face/health` 的 `backup.pending_uploads` / `pending_deletes` 是积压数，正常应为 0。
- 重启时若本地数据目录为空 → 自动从 MinIO 下载 `face/keys/**`，并用 `person.json` 重建 SQLite 索引；
  若 `face.db` 快照存在也会下载（保留 key 记录）。
- 已实测：注册 → 停服 → `rm -rf data` → 重启 → `restored_files=2, reindexed=1`，人员与 1.0 匹配恢复正常。

> 注意：`face.db` 是索引快照，`person.json` 才是人员数据的 source of truth；恢复时以文件为准重建。
> MinIO 里的 `face/db/face.db` 含 API key 哈希与审计索引，**桶权限视为敏感数据**。

### 7.4 配置

`/home/cloud/face-service/config.json`（改完 `supervisorctl restart face-service` 生效）：

| 键 | 当前值 | 说明 |
|---|---|---|
| `listen_host` / `listen_port` | `127.0.0.1` / `8095` | 只绑回环，公网走网关 |
| `model.workers` | `4` | 推理线程数（并发处理数） |
| `model.ort_threads` | `4` | 每会话 ONNX 线程数 |
| `model.det_size` | `640` | 检测输入尺寸；小脸多可提到 1024（更慢） |
| `recognition.threshold` | `0.5` | 通用判定阈值（绑定/检索） |
| `recognition.login_threshold` | `0.6` | 登录场景默认阈值（`/recognize/live`） |
| `recognition.bind_threshold` | `0.5` | 绑定场景建议阈值 |
| `model.providers` | `["CUDAExecutionProvider","CPUExecutionProvider"]` | 首选 GPU 2，失败自动落 CPU |
| `model.provider_options` | 2GB 显存上限等 | CUDA provider 参数（`gpu_mem_limit`） |
| `storage.store_face_images` | `false` | **不存原图**，只存特征 |
| `liveness.*` | 见 config.json | 动态活体：帧数/过期/姿态阈值/PAD |
| `recognition.min_face_px` | `32` | 小于该边长的人脸忽略 |
| `limits.*` | 10MB/64MB/5/10/8/4096 | 单图/请求/注册图数/每人脸数/批图数/最长边 |
| `api_keys.default_rate_limit_rps` | `10` | 新 key 默认限流 |
| `api_keys.requests_per_ip_per_hour` | `3` | 申请接口防刷 |
| `minio.prefix` | `face` | 对象前缀 |
| `minio.restore_on_start` | `true` | 空目录时自动从 MinIO 恢复 |

### 7.4.1 GPU 运行时（`.ort-gpu/`）

```bash
cd /home/cloud/face-service && ./tools/install_gpu_runtime.sh   # 可重复执行
```

装的是 `onnxruntime-gpu==1.23.2` + CUDA 12 的 cuDNN/cuBLAS/cudart wheels（宿主机只有 CUDA toolkit，没有 cuDNN）。
`run.sh` 会设置 `CUDA_VISIBLE_DEVICES=${FACE_GPU:-2}`、`PYTHONPATH=.ort-gpu`、
`LD_LIBRARY_PATH=.ort-gpu/nvidia/*/lib:/usr/local/cuda/lib64`。缺库时 ORT 自动退回 CPU。
换卡：`FACE_GPU=1 supervisorctl ...` 不适用（受管进程读不到临时环境），改 `run.sh` 默认值或 config 后重启。

### 7.5 性能（本机实测，buffalo_l）

| 后端 | 单请求推理（p50） | p95 | 12 并发 p95 | 备注 |
|---|---|---|---|---|
| CPU 4 workers × 4 ORT 线程 | ~197 ms | ~221 ms | ~1.15 s | 原配置，仍作兜底 |
| **GPU 2（CUDA，当前）** | **~8 ms** | ~9 ms | 未单独压测 | 首次调用 ~200 ms（图优化）；显存约 0.9 GB |

GPU 用 `CUDA_VISIBLE_DEVICES=2`（GPU 0/1 已被推理服务占满），`gpu_mem_limit=2 GiB` 上限；
模型加载后常驻约 0.9 GB。若 GPU 2 显存吃紧，把 `model.providers` 改回 `["CPUExecutionProvider"]` 即可。
向量与 CPU 完全一致（同一 ONNX 模型），可无缝切换。

---

## 8. 安全、隐私与合规

- **生物特征数据属于敏感个人信息**。上线前确认：告知同意、最小必要、保存期限、删除渠道（`DELETE /persons`）。
- 本服务不存姓名以外的额外身份信息；`metadata` 由应用方自填，请勿写入身份证号等强敏感字段。
- **默认不存原始照片**：只保存 512 维人脸特征；注册/识别请求中的图片在内存中处理完即丢弃，
  不写磁盘、不进 MinIO、不写日志；取图接口固定 404。
- 活体：被动防伪（MiniFASNetV2）对翻拍/屏幕重放给出 `pad_score`；动态接口还要求随机动作 + 多帧同一人。
  这是**增强手段而非绝对保证**，高安全场景（管理员、资金操作）仍应叠加密码/验证码/硬件密钥。
- 若开启 `store_face_images=true`，图片会剥离 EXIF/GPS 后存储；本地文件权限 `umask 077`；MinIO 桶按平台权限隔离。
- API key 只存哈希；admin key 在 `secrets/admin.key`（600）。任何 key 都不要进代码/git/文档/日志。
- 审计：申请、审批、注册、识别、删除、管理操作都会落 `audit` 表与 JSONL，可按 `key_id` 追溯。
- 替换模型：把新模型放到 `models-root/models/<pack>/`，改 `config.json` 的 `model.name`/`det_size`，
  重启服务；向量维度必须仍为 512，否则需清库重建（不同模型的向量不可混用）。

---

## 9. 本地开发 / 测试

```bash
cd /home/cloud/face-service
FACE_CONFIG=/tmp/dev-face.json .venv/bin/python app.py     # 可复制 config.json 改端口/数据目录
python3 test_face_service.py --url http://127.0.0.1:8095/face --admin-key-file secrets/admin.key
python3 test_unbind.py    --url http://127.0.0.1:8095/face --admin-key-file secrets/admin.key
```

`test_face_service.py` 覆盖：申请→审批→领取、注册、识别、1:1 比对、跨 key 隔离、幂等、限流、删除。
`test_liveness.py` 覆盖：不存原图、`pad_score`、`require_live`、活体会话/静态照片拒绝/一次性。
`test_unbind.py` 覆盖：单张模板删除、最后一张自动删人、按 `external_id` 幂等解绑、删后识别不再命中；
申请 key 受 IP 限流时可用 `--api-key` 复用已有 key。
两个测试都会创建 `selftest-*` / `livetest-*` 临时 key/人员并清理；**不要在生产底库上跑**。
对已有 key 跑可加 `--api-key` 跳过申请（避开每 IP 每小时 3 次的申请限流）。

---

## 10. 已知限制

- 单实例 GPU 推理约 100+ QPS 量级（8 ms/帧），实际受 4 个推理 worker 与 30 rps/租户限流约束；更高吞吐需加副本。
- 动态活体依赖客户端**连续采集**（浏览器 `getUserMedia` 需 HTTPS）；手机前摄可用，但要求帧间确有头部转动。
- PAD 阈值需用真实设备样本标定；未标定前不要把 `spoof_suspected` 当作绝对结论。
- `data/` 必须只由一个进程写（SQLite + 文件队列）；不要起两个 face-service 指向同一目录。
- 识别是内存内暴力余弦检索：单 key 万人级仍可接受（~10ms），十万人级需换 ANN 索引。
- 人脸质量阈值（`min_det_score`、`min_face_px`）偏保守，低质量监控画面可能检不出。
- MinIO 故障时服务继续可写（本地为准），恢复后自动补传；但**恢复过程中**新增数据要以本地为准。