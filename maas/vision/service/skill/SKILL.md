---
name: face-api
description: 接入 SSE-Strata Pod 的人脸录入/识别服务（/face）。当用户要求「加人脸登录/刷脸门禁/人脸考勤/人脸比对」「接入人脸识别」「申请 face API key」「注册人脸底库」时使用：先引导用户申请 API key（申请→管理员审批→一次性领取），再做人员注册、1:N 识别、1:1 比对，并落实按 key 隔离、隐私告知与密钥安全。
---

# 接入人脸服务（face-api）

本 Pod 对外提供一个多租户人脸服务：**人脸注册（1:N 底库）、人脸识别（1:N）、人脸比对（1:1）**，
并支持**动态挑战活体**与**不存原图**的隐私模式。唯一入口是网关 `https://ai.ssemarket.cn/face`（Pod 8080）。
人脸数据按 **API key 严格隔离**，特征自动备份到 MinIO。

**本 skill 的纪律**：
1. 没有 API key 不许直接调业务接口 —— 先走 §2 的申请流程。
2. `request_secret` / `api_key` / admin key 都是密钥：只放服务端环境变量或密钥管理系统，
   **绝不写进前端代码、git、日志、文档、聊天记录**。
3. 人脸是敏感个人信息：接入前必须让用户确认已获得被采集人的**知情同意**、明确用途与保存期限。

---

## 1. 前置检查（先做，别急着写业务代码）

1. **网络**：应用能访问 `https://ai.ssemarket.cn`（HTTPS 443）。
2. **服务健康**：
   ```bash
   curl -s https://ai.ssemarket.cn/face/health
   # {"ok":true,"data":{"status":"ok","model_ready":true,...}}
   ```
   `model_ready=false` 说明服务刚重启（模型约 2 秒加载完），稍等重试。
3. **确认用户角色**：
   - **应用方**（要用服务）：走 §2 申请 key。
   - **服务管理员**（本 Pod 的维护者，持有 `face-service/secrets/admin.key`）：审批申请，见 §2.3。
4. **收集接入信息**（问用户，不要自己编）：
   - `app_name`：应用名（2–64 字符）
   - `contact`：联系方式（邮箱/群，用于审批沟通）
   - `purpose`：用途与预期底库规模（如「办公楼门禁，约 500 人」）
   - 需要的 scope：只做识别 → `read`；要注册/删除人员 → `read,write`

---

## 2. 获取 API key（引导用户完成）

### 2.1 应用方：提交申请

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

返回 `202`：

```json
{"ok": true, "data": {
  "request_id": "req_...",
  "request_secret": "reqsec_...",
  "status": "pending"
}}
```

**必须做**：
- 把 `request_secret` 存到安全位置（密码管理器/服务端 secret），它只在这次响应里出现。
- 把 `request_id` 交给用户/管理员去审批（管理员在 Pod 内跑 `facectl`）。
- 提示用户：**审批是人工的，需要等待**；用 §2.2 轮询。

### 2.2 应用方：等待审批并领取 key

```bash
# 轮询状态：pending / approved / rejected
curl -s https://ai.ssemarket.cn/face/v1/keys/apply/req_xxx

# approved 后领取（只能成功一次）
curl -s -X POST https://ai.ssemarket.cn/face/v1/keys/apply/req_xxx/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"request_secret": "reqsec_..."}'
```

```json
{"ok": true, "data": {
  "status": "approved",
  "api_key": "face_sk_...",
  "key_id": "key_...",
  "scopes": ["read", "write"],
  "expires_at": "2027-10-25T..."
}}
```

第二次领取返回 `410 already_delivered`。`rejected` 时看 `note`，改用途后重新申请。
拿到 key 后立刻写入服务端环境变量（如 `FACE_API_KEY`）或密钥管理系统，然后自检：

```bash
curl -s https://ai.ssemarket.cn/face/v1/me -H "X-API-Key: $FACE_API_KEY"
```

### 2.3 管理员：审批（仅在用户明确是服务维护者时）

在 Pod `/home/cloud/face-service` 下：

```bash
./facectl requests --status pending
./facectl approve req_xxx --scopes read,write --rps 10 --max-persons 1000 --expires-days 365
# 或
./facectl reject req_xxx --note "用途说明不足"
```

`approve` 会显示一次明文 key；**通过安全渠道**交给申请方（对方也可凭 `request_secret` 自行领取）。
管理员 key 在 `secrets/admin.key`，只在本机使用，不要复制到别处。

> 若用户只是要用人脸功能、并没有本 Pod 的管理权限，**不要**让用户去找 `admin.key`；
> 正确做法是把 `request_id` 和用途发给本 Pod 的维护者审批。

---

## 3. 业务接入

所有业务请求带 `X-API-Key: face_sk_...`（或 `Authorization: Bearer face_sk_...`）。

### 3.1 注册人员（建立底库）

一个人员 = 业务主键 `external_id` + 1~10 张人脸照片。推荐首次就传 2~3 张不同角度。

```bash
curl -s https://ai.ssemarket.cn/face/v1/persons \
  -H "X-API-Key: $FACE_API_KEY" \
  -F 'external_id=employee-42' \
  -F 'name=张三' \
  -F 'metadata={"dept":"R&D"}' \
  -F 'images=@face1.jpg' \
  -F 'images=@face2.jpg'
```

- `201` 返回 `person_id`、`faces[]`（`face_id/bbox/det_score/quality`）。
- 同一 key 内 `external_id` 重复 → `409 conflict`；要追加照片用
  `POST /face/v1/persons/{person_id}/faces`。
- 网络重试务必带 `Idempotency-Key` 请求头，避免重复建人。
- 图片：JPEG/PNG/WebP，≤10MB；正脸、清晰、脸部 ≥100px；会剥 EXIF/GPS。

### 3.2 识别（1:N）

```bash
curl -s https://ai.ssemarket.cn/face/v1/recognize \
  -H "X-API-Key: $FACE_API_KEY" \
  -F 'image=@probe.jpg' -F 'min_score=0.5' -F 'top_k=1'
```

```json
{"ok": true, "data": {"threshold": 0.5, "faces": [{
  "bbox": [...], "det_score": 0.91,
  "match": {"score": 0.87,
            "person": {"person_id": "per_...", "external_id": "employee-42", "name": "张三"}},
  "candidates": [...]
}], "total_ms": 268}}
```

- `match=null`：图里这张脸在底库无匹配。
- 阈值 0.5 偏保守；同一人通常 >0.6，不同人 <0.3。门禁类建议 0.5~0.6，
  高风险场景提高阈值并加二次验证。
- 一张图多张脸会逐个返回；批量一次最多 8 张（重复 `images` 字段）。

### 3.2.1 动态活体登录（推荐用于登录/门禁）

单张照片可以被翻拍/复制，**登录场景不要只用 `/recognize`**。用挑战帧接口：

```bash
# 1) 取一次性会话（challenge 由服务端随机下发）
curl -s -X POST https://ai.ssemarket.cn/face/v1/liveness/session \
  -H "X-API-Key: $FACE_API_KEY" -H 'Content-Type: application/json' \
  -d '{"purpose":"login"}'
# -> {"data":{"session_id":"live_...","challenge":"turn_left","expires_in_s":120,...}}

# 2) 按提示转头/抬头/低头，采集 3~8 帧后回传
curl -s -X POST https://ai.ssemarket.cn/face/v1/recognize/live \
  -H "X-API-Key: $FACE_API_KEY" \
  -F 'session_id=live_...' -F 'min_score=0.6' \
  -F 'frames=@f1.jpg' -F 'frames=@f2.jpg' -F 'frames=@f3.jpg'
```

- 服务端校验动作幅度（yaw 0.08 / pitch 0.03）；帧间同一人（medoid 中位数 ≥0.45）和
  被动防伪 `pad_score` **默认只观测不拦截**（`identity_enforce=false` / `pad.enforce=false`），
  因为真人做大动作时 ArcFace 相似度会掉到 0.15，PAD 也未标定。
- 单帧糊/过曝/多脸只跳过该帧，不会整单失败；可用帧不足才报 `too_few_usable_frames`。
- 失败 400，`code` = `challenge_not_completed` / `identity_mismatch` / `spoof_suspected` /
  `too_few_usable_frames`；`error.details.frames_detail` 有逐帧 yaw/pitch/pad/det/quality。
  会话一次性且 120 秒过期，失败后**重新取会话**。
- 注册活体：`POST /face/v1/persons/live`（同注册字段 + `session_id`，purpose=`enroll`）。
- 浏览器采集：HTTPS 页面 + `getUserMedia`，8~12 fps、2~3 秒、JPEG；前置摄像头不要镜像，
  否则左右动作方向会反（方向校验默认关闭，但动作幅度仍要够）。

### 3.3 比对（1:1）

```bash
# 与已注册人员比
curl -s https://ai.ssemarket.cn/face/v1/verify -H "X-API-Key: $FACE_API_KEY" \
  -F 'image=@probe.jpg' -F 'external_id=employee-42' -F 'min_score=0.5'

# 两张图直接比（probe + reference）
curl -s https://ai.ssemarket.cn/face/v1/verify -H "X-API-Key: $FACE_API_KEY" \
  -F 'images=@probe.jpg' -F 'images=@reference.jpg'
```

### 3.4 查询与删除

```bash
GET    /face/v1/persons?q=张&limit=50&offset=0
GET    /face/v1/persons/{person_id}
DELETE /face/v1/persons/{person_id}      # 同时删除特征与 MinIO 备份，不可恢复
DELETE /face/v1/persons?external_id=...  # 按业务账号解绑，默认幂等（ignore_missing=true）
DELETE /face/v1/persons/{person_id}/faces/{face_id}  # 删单张模板；删最后一张会自动删人
GET    /face/v1/persons/{person_id}/faces/{face_id}/image  # 默认 404：本服务不存原图
```

本服务默认 `store_face_images=false`：**不保存原始照片**，只保存 512 维特征。
请求里的图片在内存中处理完即丢弃，不写磁盘/MinIO/日志。不要把“能取回原图”写进业务假设。

---

## 4. 推荐集成方式（给应用代码）

**服务端调用，不要让浏览器/App 直连并携带 key。** 典型流程：

1. 用户在应用里注册/入职 → 应用后端收图 → `POST /v1/persons` 建底库。
2. 用户在终端刷脸 → 终端把图发给应用后端 → 后端 `POST /v1/recognize`
   → 按 `match.person.external_id` 查业务库 → 放行/记录。
3. 所有调用走服务端，key 从环境变量读取；日志里打 `request_id`，**不要打 key 和图片**。

Python 示例（标准库也可，这里用 requests）：

```python
import os, requests

BASE = "https://ai.ssemarket.cn/face"
HEAD = {"X-API-Key": os.environ["FACE_API_KEY"]}

def enroll(external_id: str, name: str, images: list[bytes]):
    files = [("images", ("face.jpg", b, "image/jpeg")) for b in images]
    r = requests.post(f"{BASE}/v1/persons",
                      headers=HEAD,
                      data={"external_id": external_id, "name": name},
                      files=files, timeout=30)
    r.raise_for_status()
    return r.json()["data"]

def recognize(image: bytes, threshold: float = 0.5):
    r = requests.post(f"{BASE}/v1/recognize", headers=HEAD,
                      files={"image": ("probe.jpg", image, "image/jpeg")},
                      data={"min_score": threshold, "top_k": 1}, timeout=30)
    r.raise_for_status()
    faces = r.json()["data"]["faces"]
    return faces[0]["match"]["person"] if faces and faces[0]["match"] else None
```

错误处理：
- `401/403`：key 错/失效/scope 不足 → 停下，走轮换或申请新 key，**不要重试轰炸**。
- `429`：看 `Retry-After`，指数退避；不要并发重试。
- `503`：服务启动中，等 2~5 秒重试。
- `400 no_face`：让用户重拍（正脸、光线足、别遮脸）；`multiple_faces`：裁剪或传 `choose_largest=true`。
- 响应头/响应体里的 `request_id` 是排障凭据，记入业务日志。

---

## 5. 隐私与合规清单（接入前逐条确认）

- [ ] 已向被采集人告知：采集什么、用于什么、保存多久、如何删除，并取得同意。
- [ ] 只采集完成业务所必需的人脸，不额外存身份证号等强敏感信息到 `metadata`。
- [ ] 有删除渠道：人员离职/撤回同意时调用 `DELETE /v1/persons/{id}`；按账号解绑用
      `DELETE /v1/persons?external_id=...`（幂等）；账号↔人脸的绑定关系要在自己库里维护，
      仅当该 person 不再被任何账号绑定时才删 Face 数据。
- [ ] key 只存服务端；前端/移动端不含 key；日志不打印 key、`request_secret`、图片 base64。
- [ ] 明确保存期限；到期清理无用人脸数据。
- [ ] 已告知用户“只存特征、不存照片”，并说明备份存放于平台 MinIO。
- [ ] 登录/门禁使用动态活体（§3.2.1），高价值操作叠加密码/验证码/硬件密钥。
- [ ] 人脸识别结果**不做**自动化重大决策（如无人工复核的处罚/拒绝服务），必要时提供替代方式。

---

## 6. 限制与容量（当前部署）

| 项 | 值 |
|---|---|
| 单图大小 | ≤10 MB；最长边自动缩到 4096 |
| 请求体 | ≤64 MB |
| 批量识别 | ≤8 张/次 |
| 单人照片 | ≤10 张 |
| 默认限流 | 10 req/s/key（管理员可调） |
| 默认配额 | 1000 人/key（可调） |
| 单请求延迟 | ~8 ms（GPU 2，CUDA）；CPU 兜底 ~200 ms |
| 并发 | 12 并发 p95 ≈1.1 s（CPU 旧数据；GPU 更快） |
| 活体 | 3–8 帧/次，会话 120 s，一次性 |

更大底库/更高吞吐：联系服务维护者调整配额或加副本。

---

## 7. 排障

| 现象 | 排查 |
|---|---|
| `401 missing_api_key` | 没带 `X-API-Key`，或网关前把 header 吃掉了 |
| `401 invalid_api_key` | key 复制错/被 revoke/过期；`GET /v1/me` 验证 |
| `403 insufficient_scope` | 申请时只给了 `read`，注册需要 `write` |
| `404` 访问 person | `person_id` 属于别的 key（隔离生效），或已删除 |
| `429 rate_limited` | 降并发/退避；需要更高 rps 让管理员调整 |
| `410 already_delivered` | key 已领取过；联系管理员轮换新 key |
| 申请返回 `429` | 同一 IP 每小时最多 3 次申请；等一小时或换网络 |
| `no_face` | 图太小/太糊/遮挡/侧脸/光线不足；换清晰正脸图 |
| `challenge_not_completed` | 没按要求转头/抬头；重新取会话并放慢动作 |
| `spoof_suspected` | 疑似照片/屏幕翻拍；用真实摄像头，勿对屏幕 |
| `identity_mismatch` | 多帧不是同一人（换人/遮挡）；重新采集 |
| `too_few_usable_frames` | 可用帧不足：糊/遮挡/多脸/没人脸；看 `skipped_frames` 后重拍 |
| 识别率低 | 底库照片与现场差异大；给每人补 2~3 张不同角度/光照照片 |
| 服务不可达 | `curl /face/health`；确认 `https://ai.ssemarket.cn` 正常 |

服务健康与备份状态：`GET /face/health`（`backup.pending_uploads=0` 表示已同步到 MinIO）。

---

## 8. 参考

- 完整 API 文档：`https://ai.ssemarket.cn/face/docs`（OpenAPI：`/face/openapi.json`）
- 服务实现与运维手册：`/home/cloud/face-service/README.md`
- UniSSO 接入答复（安全模式/隐私/多账号/活体 9 问）：`/home/cloud/face-service/docs/unisso-integration.md`
- 一致性测试：`python3 /home/cloud/face-service/test_face_service.py --url ... --admin-key-file ...`