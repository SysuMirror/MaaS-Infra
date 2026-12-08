# UniSSO 接入人脸服务：配置结果与答复

> 面向 UniSSO 接入 agent。密钥值不在本文档、聊天或 git 中；只给出 `key_id` 与文件位置。
> 服务端版本：2026-10-25（GPU + 动态活体 + 不存原图）。

## 0. 已经配好的东西

| 项目 | 值 |
|---|---|
| 应用名 | `unisso` |
| key_id | `key_c2fd966e495170548271` |
| scopes | `read`, `write` |
| 速率限制 | **30 rps**（登录峰值 20–50 rps 区间内） |
| 人数配额 | **20 000 persons**（≈10 000 用户 × 2 张脸，再留一倍余量；一个物理人 = 一个 person） |
| 有效期 | 365 天（2027-10-25 到期） |
| 密钥文件 | `/home/cloud/deploy/unisso-v2/backend/secrets/face-api.key` |
| 文件权限 | 目录 700 / 文件 600 |
| 公网入口 | `https://ai.ssemarket.cn/face` |
| 认证头 | `X-API-Key: face_sk_...`（也接受 `Authorization: Bearer`） |

**注意**：本 Pod 原先没有 `deploy/unisso-v2/`，该目录是本次新建的。若 UniSSO 后端跑在别的 Pod/机器，
请由 UniSSO 运维把该文件内容复制到它自己的 secret 存储（K8s Secret / 环境变量），
**不要**把明文发到聊天、日志、前端 bundle 或 git。轮换时用管理员接口 revoke 后重新申请。

配额口径：`max_persons` 是 **person 数**，不是账号数。一个物理人无论关联几个 UniSSO 账号都只占 1 个 person。
按“1000 用户、平均 2 张脸”估算需 2000，当前 20000 足够增长到约 1 万用户。

---

## 1. 安全强度：建议 B（人脸 + 密码/邮箱验证码）

| 方案 | 评价 | 建议 |
|---|---|---|
| A 纯人脸登录 | 最方便，但一次性照片/视频重放、双胞胎、深度伪造风险都由人脸单独承担 | 仅用于低风险普通用户，且必须走动态活体 |
| **B 人脸 + 密码或邮箱验证码** | **推荐**：人脸负责“你是这张脸”，第二因子负责“你知道/拥有什么” | 默认方案 |
| C 纯人脸 + 厂商活体 SDK | 安全性最高，但引入商业 SDK、费用与移动端集成成本 | 管理员/高价值账号可选 |

**管理员、超级管理员一律不允许纯人脸登录**：至少“人脸 + 密码”，更推荐“人脸 + TOTP/硬件密钥”。
人脸识别只作为**登录因子之一**，不作为唯一身份凭证。

---

## 2. 隐私与合规材料（可直接改用）

### 2.1 角色

- **数据控制者**：UniSSO 运营主体（需填写公司全称、注册地址）。
- **处理者**：本 Pod 的人脸服务（仅提供特征提取与比对，不存原图）。
- **联系方式**：需填写隐私负责人邮箱/工单入口（当前占位 `ops@ssemarket.cn`，请替换为正式渠道）。
- **隐私政策 URL**：需填写正式链接（例如 `https://ssemarket.cn/privacy`）。

### 2.2 告知同意文案（建议）

> 为使用人脸登录，我们需要采集你主动提交的人脸图像，并在你的设备/我们的服务端提取人脸特征
> （512 维数学向量）。**我们不会保存你的人脸照片**，只保存该特征向量，用于与你账号的绑定和登录比对。
> 人脸特征属于敏感个人信息，我们仅在提供登录服务所必需的范围内处理，不用于广告、画像或向第三方出售。
> 你可以在账号设置中随时解绑人脸；解绑或注销账号后，若该人脸未关联其他账号，我们会在 24 小时内删除对应特征。
> 处理者位于中国境内；数据备份存储于本平台的对象存储（MinIO），访问受权限控制与审计。
> 详细规则见《隐私政策》。

### 2.3 保留与删除

| 数据 | 保留期 | 删除方式 |
|---|---|---|
| 人脸特征（person.json / SQLite） | 直至解绑或注销 | `DELETE /face/v1/persons/{id}`，立即从索引删除；MinIO 异步删除（最终一致，通常秒级） |
| 原始照片 | **不保存** | 无需删除 |
| 登录审计（不含图像/特征） | 建议 180 天 | 按合规要求定期清理 |
| 备份中的特征 | 随 MinIO 删除队列清理 | 服务端维护线程重试，`pending_deletes` 可在 health 查看 |

**注销/解绑规则**：先删除 `user_faces` 关联；若该 person 已无任何关联账号，立即调用 Face `DELETE`。
若仍有其他账号关联，保留 person 并只解除当前账号绑定。

### 2.4 需要 UniSSO 拍板/补充

1. 数据控制者全称、地址、隐私负责人联系方式；
2. 正式隐私政策 URL 与同意文案版本号；
3. 审计日志保留期（建议 180 天）；
4. 是否接受特征备份存放在平台 MinIO（桶 `qwen-3.8-flash`，前缀 `face/`，仅平台内网可达）。

---

## 3. 多账号共用一张脸的登录行为（确认）

数据模型：`person` = 一个物理人（一张脸）；`user_faces` = 账号 ↔ person 多对多。因此一张脸可以关联多个账号。

| 识别结果 | 行为 |
|---|---|
| 命中 1 个关联账号 | 直接进入该账号（仍按 §1 要求第二因子） |
| 命中多个关联账号 | 弹出**账号选择器**，只显示脱敏邮箱/用户名（如 `a***@example.com`、`张*`） |
| 未命中（0 个） | 回退到密码/验证码登录，并提示“未找到人脸绑定，可用密码登录或先绑定人脸” |
| 可选 | 允许用户设置“默认账号”，多账号时默认选中，但仍展示选择器 |

不建议“多账号时自动登录最近使用账号”，容易被共享设备误登。

---

## 4. 建议的数据模型（UniSSO 侧）

```sql
-- 一个物理人 = 一个 Face person
face_persons(
  person_id      VARCHAR(64) PRIMARY KEY,   -- Face 返回的 per_...
  external_id    VARCHAR(128) UNIQUE,       -- unisso_face_<uuid>，随机生成
  created_at     DATETIME,
  status         VARCHAR(16)                -- active / deleted
);

-- 账号 ↔ 脸（多对多）
user_faces(
  user_id        BIGINT,
  person_id      VARCHAR(64),
  is_primary     BOOLEAN DEFAULT FALSE,
  bound_at       DATETIME,
  UNIQUE(user_id, person_id),
  INDEX(person_id)
);

-- 登录审计：不存图像、不存特征
face_login_audits(
  id             BIGINT AUTO_INCREMENT PRIMARY KEY,
  user_id        BIGINT NULL,
  person_id      VARCHAR(64) NULL,
  result         VARCHAR(32),               -- success / no_match / multiple / liveness_failed
  score          DECIMAL(6,4),
  liveness       JSON,                       -- 只存判定结果与分数
  ip             VARCHAR(64),
  created_at     DATETIME
);
```

绑定流程：`probe → recognize(1:N) → 确认是本人 → 新建 person（或复用已存在 person）→ 写 user_faces`。
登录流程：`liveness session → recognize/live → person → 查 user_faces → 选账号 → 第二因子`。
解绑流程：删 `user_faces` → 若该 person 无其他关联则调 Face 删除。三种接口（均 `write` scope）：

```bash
DELETE /face/v1/persons?external_id=<账号id>             # 推荐：按业务账号解绑，默认幂等
DELETE /face/v1/persons?external_id=<账号id>&ignore_missing=false   # 严格：找不到返回 404
DELETE /face/v1/persons/{person_id}                       # 已知 person_id 时删整人
DELETE /face/v1/persons/{person_id}/faces/{face_id}       # 只删一张模板，最后一张会自动删人
```

- 「账号 ↔ 人脸」的绑定语义在 UniSSO 侧（`user_faces`），Face 不理解账号；
  一个 person 被多个账号绑定时，解绑单个账号**不应**删 person。
- 幂等：重复解绑返回 `200 {"deleted": false, "reason": "not_found"}`，不需要前端做存在性预判。
- 删最后一张模板会自动删除 person（`person_deleted: true`），不会留空 person。

---

## 5. 参数（已按你的建议落地）

| 场景 | 阈值 | 接口 |
|---|---|---|
| 登录 1:N | **0.6**（`recognition.login_threshold`） | `POST /face/v1/recognize/live` |
| 绑定/检索 | **0.5**（`recognition.bind_threshold`） | `POST /face/v1/recognize` / `verify` |
| 一张图多张脸 | **拒绝**，不自动取最大脸 | 所有单人脸接口默认 `require_single=true` |
| 活体会话 | 3–8 帧，120 秒，一次性 | `/liveness/session` → `/recognize/live` |

`/recognize/live` 的 `match=null` 或候选为空 → 前端提示“未识别到已绑定人脸，请重试或改用密码”。

---

## 6. 接入形态（确认）

- **Web 浏览器摄像头**：`getUserMedia` 采集，必须在 **HTTPS** 页面（`https://ssemarket.cn:23004` 满足）。
  采集 8–12 fps、2–3 秒、3–8 帧 JPEG，按 challenge 做转头/抬头/低头。
- **其它客户端**（桌面/小程序/原生 App）：相机权限与采集 API 不同，需要各自实现采集，
  服务端接口不变（HTTP multipart/JSON）。小程序需处理其相机帧格式并转 JPEG。
- 不支持 RTSP/ONVIF 摄像头直连；不支持视频文件上传（只收帧）。

---

## 7. 你提出的 9 个问题：逐条回答

### 7.1 纯 HTTP 还是必须 SDK？

**纯 HTTP**，无需任何 SDK。浏览器端用标准 `getUserMedia + canvas.toBlob` 采集即可。
如果上游活体厂商提供的是 SDK（WASM/JS/原生），我们也可以把它作为“前端采集 + 本地活体预判”，
最终仍把帧发给本服务的 HTTP 接口做服务端复核。

### 7.2 输入是连续帧、视频文件还是单图被动活体？

- 动态接口：**连续图片帧**（multipart 重复字段 `frames`，3–8 张）。
- 单图接口：`/recognize` 支持单图 + 被动 PAD（`pad_score`），但**不构成动态活体**。
- **不收视频文件**（避免解码开销与隐私留存风险）；如上游只给视频，前端抽帧后再发。

### 7.3 是否先创建 challenge/session？动作由谁下发？

是。`POST /face/v1/liveness/session` 创建一次性会话，**服务端随机**下发 `challenge`：
`turn_left` / `turn_right` / `look_up` / `look_down`。
动作由服务端下发、前端展示；前端不能自选动作，避免重放固定动作视频。

### 7.4 输出是否给 liveness 分数/是否通过/最佳帧？能否拿最佳帧再调 1:N？

`/recognize/live` 直接返回：

```json
{"liveness": {"passed": true, "challenge": "turn_left", "motion_range": 0.14,
              "identity_min": 0.82, "identity_median": 0.93, "pad": 0.91, ...},
 "match": {...}, "candidates": [...], "best_frame": 3}
```

- 有 `passed`、各分项实测值与 `best_frame` 索引（**按你上传的帧顺序**计，含被跳过的帧；
  `frames_skipped` 是被跳过的帧数）；
- 1:N **会用全部可用帧分别检索、取最高分**，`match_frame` 告诉你命中的是哪一帧；
- **最佳帧的 1:N 匹配已在同一次调用内完成**，不需要把同一批帧再发一次；
- 出于隐私设计，**不返回人脸图片**，只返回 `best_frame` 索引（前端本来就有这些帧）。
- 如果上游 SDK 需要“最佳帧图片”做展示，前端自己按索引取本地帧即可。

### 7.5 鉴权：同一个 X-API-Key 还是单独 key？

同一套 `X-API-Key`。活体会话与识别共用 Face key。
**建议每个应用单独申请 key**（UniSSO 一把、其它应用各自一把），便于隔离、限流、吊销与配额管理；
不需要为活体再发一种 key。

### 7.6 浏览器采集要求：帧率、张数、时长、格式/大小、手机前摄

| 项 | 建议值 | 服务端限制 |
|---|---|---|
| 帧率 | 8–12 fps | 无硬性要求，但帧间要有明显姿态变化 |
| 张数 | 6–8 张（最少 3） | 最多 8 张/请求 |
| 时长 | 2–3 秒 | 会话 120 秒内完成 |
| 格式 | JPEG（质量 0.8–0.9） | JPEG/PNG/WebP |
| 单帧大小 | ≤ 1 MB 更好 | ≤ 10 MB |
| 分辨率 | 640×480 起，人脸 ≥ 120 px | 最长边 ≤ 4096，检测最小人脸 32 px |
| 手机前摄 | 支持 | 注意前置镜像：若画面镜像，左右动作方向会反转；建议采集时**不要镜像**，或把 `require_direction=false`（默认） |

### 7.7 超时、重试、错误码、限流/配额

- 会话有效期 **120 s**，**一次性**（用后即废）；失败后必须重新取会话，不能复用。
- 单请求推理排队超时 15 s → 503 `overloaded`（指数退避重试）。
- 限流：当前 UniSSO key **30 rps**；超限 429 `rate_limited`，按 `Retry-After` 退避。
- 客户端重试：网络错误可重试同一请求（会话未消费）；业务失败（400/409）必须重新取会话。
- 主要错误码：`challenge_not_completed`、`identity_mismatch`、`spoof_suspected`、
  `too_few_usable_frames`、`missing_session`、`too_few_frames`、`session_expired`、
  `conflict`（会话已用过）。`error.details.frames_detail` 有逐帧 yaw/pitch/pad/det/quality。

### 7.8 隐私：活体视频/帧是否落盘、保留多久？

**不落盘、不保留**。帧只在内存中解码、推理，请求结束即释放；
不写磁盘、不进 MinIO、不落图片。日志只有 request_id、状态码、耗时，以及活体判定的**数值指标**
（逐帧 yaw/pitch/pad/det/quality），不含图片、不含特征向量；保留在服务日志里用于排查误拒。
最终只保留最佳帧的 **512 维特征**（与账号绑定）和不含图像的审计记录。
上游 SDK 若自带缓存/上传，需要上游书面确认“不上传、不保留”，否则不能接入。

### 7.9 失败时是否区分“非活体”“多张脸”“光线不足”？

区分到以下粒度：

| 情况 | 返回 |
|---|---|
| 未做动作 / 静态照片 | `challenge_not_completed`（附 `motion_range` / `motion_required`） |
| 翻拍/屏幕重放 | `spoof_suspected`（仅当 `liveness.pad.enforce=true`；默认只观测不拦截） |
| 帧间不是同一人 | 默认只观测（`identity_enforced=false`）；开启 `identity_enforce` 后才报 `identity_mismatch`（附 `identity_min` / `identity_median` / `identity_outliers`） |
| 多张脸 / 没有人脸 / 太小 / 太糊 | **只跳过该帧**，记入 `details.skipped_frames`，不整单失败 |
| 可用帧不足（<2） | `too_few_usable_frames`（附 `usable` / `skipped_frames`） |
| 会话问题 | `missing_session` / `too_few_frames` / `session_expired` / `conflict`（已用过） |

前端文案建议：`challenge_not_completed` → “请按提示把头转得再大一点”；`spoof_suspected` → “请正对摄像头，勿使用照片/屏幕”；
`too_few_usable_frames` → “光线不足或人脸不清晰，请正对镜头、只保留一个人”；
`identity_mismatch` → “画面里换人了或遮挡严重，请重新采集”。

---

## 8. 已知限制与风险（必须让 UniSSO 知道）

1. **模型许可**：`buffalo_l` 权重官方声明为**非商业研究用途**。对外商业生产前必须向 InsightFace 申请商业授权，
   或替换为有商业授权的同维度模型（替换后需清库重建，向量不可混用）。
2. **PAD 阈值需标定**：MiniFASNetV2 对公开数据集照片通常判为 replay；真实摄像头样本需现场采一批
   （建议 ≥50 人 × 正/逆光/室内）再定阈值 0.3/0.5。当前 `liveness.pad.enforce=false`：
   `pad_score` 只随响应返回、用于观测，**不会因 PAD 误拒真人**；静态照片仍由动作幅度拦截。
3. **纯 HTTP 无法防“高级 Deepfake + 虚拟摄像头”**：动态动作能挡静态照片和简单重放，
   但对实时换脸不构成绝对防御；管理员/高价值操作必须叠加第二因子。
4. **GPU 共享**：本服务借 GPU 2（0/1 被推理服务占满），显存上限 2 GiB、实际约 0.9 GiB；
   若 GPU 2 被其它任务占满，会自动落 CPU，延迟从 ~8 ms 升到 ~200 ms（仍可用）。

---

## 9. 联调测试数据（需要 UniSSO 提供）

- 2 个测试账号；
- 2 张**已同意**的真人脸（或经批准的合成脸），其中场景 A：两个账号绑定同一张脸，验证账号选择器；
- 场景 B：一个账号绑定两张脸（同一物理人的不同角度），验证都能登录；
- 场景 C：未绑定脸的人脸 → 应回退密码；
- 场景 D：用手机拍一张照片对着摄像头 → 应 `challenge_not_completed` 或 `spoof_suspected`；
- 需要测试环境能访问 `https://ai.ssemarket.cn/face`（公网 443）。

---

## 10. 还需要 UniSSO 回复的最小清单

1. 数据控制者全称/地址、隐私负责人联系方式、正式隐私政策 URL；
2. 审计保留期（建议 180 天）；
3. 确认 §1 采用 B 方案，且管理员强制第二因子；
4. 确认多账号选择器与脱敏字段；
5. 提供 §9 的测试账号与同意样本；
6. 确认前端采集页面为 HTTPS 且不镜像画面；
7. 确认是否接受“只存特征、不存原图”的备份策略。