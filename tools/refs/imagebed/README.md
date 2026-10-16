# 图床（Imagebed）部署说明

本压缩包用于 SSE Deploy 平台部署，解压后含：

```text
frontend/     # Vue 前端（nginx 托管）
backend/      # Go 后端（Gin + SQLite）
compose.yml   # 服务编排（服务名固定为 web / api）
```

## 部署前准备

### 1. 登记 OAuth 应用（SSE Market）

向平台管理员申请或在 `oauth2_apps` 表登记图床应用，获得 `app_id` / `app_secret`，并登记 `redirect_uri`（精确匹配，每个应用只能登记一条）：

| 环境 | app_id | redirect_uri |
|------|--------|--------------|
| 生产 | `imagebed` | `https://ssemarket.cn/image/oauth/callback` |
| 测试/本地 | 自行起名 | 以实际前端地址为准，如 `http://localhost:5173/oauth/callback` |

### 2. 配置环境变量（SSE Deploy 控制台）

在模块的环境变量里配置。**注意统一加 `IMAGEBED_` 前缀**——不要用 `OAUTH_*`，那是部署平台自身注入的变量（`ssemarket-sdpy` 那套），会冲突：

| 变量 | 必填 | 说明 |
|------|------|------|
| `IMAGEBED_OAUTH_APP_ID` | ✅ | 应用标识，如 `imagebed` |
| `IMAGEBED_OAUTH_APP_SECRET` | ✅ | 应用密钥，仅后端持有 |
| `IMAGEBED_OAUTH_REDIRECT_URI` | ✅ | 回调地址，须与控制台登记一致 |
| `IMAGEBED_OAUTH_BASE_URL` | — | 授权页根地址，默认 `https://ssemarket.cn/new` |
| `IMAGEBED_OAUTH_API_BASE_URL` | — | OAuth API 根地址，默认 `https://ssemarket.cn` |
| `IMAGEBED_OAUTH_AUTHORIZE_PATH` | — | 授权页路径，默认 `/connect` |

> 平台注入的 `SDPY_*` 变量无需手动配置。后端会把 `SDPY_API_PUBLIC_URL`（后端完整公网地址）注入 `PUBLIC_BASE` 用于拼接图片直链，故上传 / 列表接口返回的 `url` 已带完整域名。

## 部署

1. 在 SSE Deploy 控制台新建模块、上传本 zip。
2. 配置上面的 OAuth 环境变量。
3. 点「部署测试 / 正式」，成功后打开访问链接，未登录会自动跳转软工集市授权页，授权后进入图床管理页验证。

## 数据持久化（重要）

图片原图、缩略图、SQLite 数据库、JWT 密钥统一存储在容器内 `/data`，并通过 `compose.yml` 的 bind mount 挂载到宿主机目录：

```
/root/SSE_Market/sse-sdpy/data/imagebed/
```

部署前请在宿主机创建该目录：

```bash
mkdir -p /root/SSE_Market/sse-sdpy/data/imagebed
```

> 该路径位于 root 家目录（`0700`），非 root 用户无法写入，因此后端容器以 root 运行。重新部署 / 重建容器都不会丢失已上传的图片与数据库。

## 注意

- `IMAGEBED_OAUTH_APP_SECRET` 禁止提交到 Git / 前端 / 对话。
- 生产 `redirect_uri` 必须与前端路径一致：`https://ssemarket.cn/image/oauth/callback`。
- 若登录跳转出现 `app_id=ssemarket-sdpy` 或 `/sdpy/oauth/callback`，说明环境变量配成了平台的 `OAUTH_*`，应改为 `IMAGEBED_OAUTH_*`。
