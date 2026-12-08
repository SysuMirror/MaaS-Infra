# 公网反代新增：xiaoqiurobot.ssemarket.cn → ssemarket.cn:23008

**日期**：2026-11-11（北京时间）
**需求**：把 `xiaoqiurobot.ssemarket.cn` 整站反代到 `https://ssemarket.cn:23008/`（四足机器人「Quad 公网控制台」），
且不改动/破坏现有任何反代。

## 拓扑与访问方式

- DNS：`*.ssemarket.cn` → `175.178.90.215`（公网 VM，主机名 `VM-0-4-ubuntu`）。
- 公网 VM 的 443/80 由 Docker 容器 **`sse_market_server-nginx_proxy-1`**（`nginx_proxy`）统一收口：
  - 配置：宿主机 `/root/SSE_Market/nginx_proxy/nginx.conf`（bind mount 到容器 `/etc/nginx/custom.conf`）
  - 现有几十个 `server_name`（`ssemarket.cn` / `ai.` / `iwiki.` / `api.` / `platform.` / `spark.` …），本机为唯一入口
- `23008` 是**宿主机 nginx（1.18.0）**上的一个 https vhost（`server_name ssemarket.cn`），
  后端 `127.0.0.1:13008`（YatTerra 组 `sheentan-xiaoqiu-robot`）。
  因此新反代的上游必须走 **HTTPS + SNI `ssemarket.cn`**；用 http 访问 23008 会得到 400。

### 从本 Pod 的访问路径（本 Pod 没有公网 VM 的 SSH）

```
本 Pod → ssh sse-dgx-spark（Spark，sse@ssemarket.cn:2223）
        → ssh ssemarket（Spark 的 ~/.ssh/config：sse@ssemarket.cn:22，key id_ed25519）
```

VM 上 `sse` 在 `sudo` 与 `docker` 组，无需密码即可改配置/重载容器。

## 改动内容（只追加，未改任何现有 server 块）

在 `/root/SSE_Market/nginx_proxy/nginx.conf` 中、`spark.ssemarket.cn` 块之后、
`DERP server` 块之前插入两个 server：

- `:80` → 301 到 `https://$host$request_uri`
- `:443` → 复用 `ssemarket.cn` 通配证书；`proxy_pass https://host.docker.internal:23008`
  - `proxy_ssl_server_name on; proxy_ssl_name ssemarket.cn;`（SNI 必须对，否则落 444 默认块）
  - `Host: ssemarket.cn`（上游 vhost 的 `server_name`）
  - 带 WebSocket Upgrade 头、`proxy_read_timeout 86400s`、`proxy_buffering off`（机器人遥测/长连接）

完整块见本文末尾附录。

**备份**：`/root/SSE_Market/nginx_proxy/nginx.conf.bak-xiaoqiurobot-20261111-115141`

## 变更与验证步骤

```bash
# 1) 语法检查（容器内，使用实际加载的 custom.conf）
docker exec sse_market_server-nginx_proxy-1 nginx -t -c /etc/nginx/custom.conf
# 2) 平滑重载（不断现有连接）
docker exec sse_market_server-nginx_proxy-1 nginx -s reload -c /etc/nginx/custom.conf
```

`nginx -t` 只有一条**既有**告警：`conflicting server name "derp.ssemarket.cn" on 0.0.0.0:443, ignored`
（derp 在配置里出现两次，2026-11-06 就有，与本次无关）。

实测结果：

| 检查 | 结果 |
|---|---|
| `https://xiaoqiurobot.ssemarket.cn/` | 200，`<title>Quad 公网控制台`，3392 B |
| `https://xiaoqiurobot.ssemarket.cn/style.css` | 200，3594 B，`text/css` |
| `http://xiaoqiurobot.ssemarket.cn/` | 301 → `https://xiaoqiurobot.ssemarket.cn/` |
| `https://ssemarket.cn/` | 200（主站博客） |
| `https://ai.ssemarket.cn/`、`/v1/models` | 200 / 200 |
| `https://iwiki.ssemarket.cn/`、`api.`、`platform.`、`ces.` | 均 200 |

## 注意

- 该 nginx 是**多组共享**的公网入口，改完必须 `nginx -t` 通过再 reload；不要 `restart` 容器。
- 回滚：把备份覆盖回去（`sudo cp -a nginx.conf.bak-xiaoqiurobot-20261111-115141 nginx.conf`）后同样 reload。
- 若后续平台重新下发该配置文件，本次追加可能被覆盖，需要重新加。

## 附录：新增配置块

```nginx
# ==== xiaoqiurobot.ssemarket.cn  →  https://ssemarket.cn:23008/ ====
server {
  listen 80;
  listen [::]:80;
  server_name xiaoqiurobot.ssemarket.cn;
  location ^~ /.well-known/acme-challenge/ { root /var/www/certbot; }
  location / { return 301 https://$host$request_uri; }
}

server {
  listen 443 ssl;
  listen [::]:443 ssl;
  http2 on;
  server_name xiaoqiurobot.ssemarket.cn;

  ssl_certificate     /etc/letsencrypt/live/ssemarket.cn/fullchain.pem;
  ssl_certificate_key /etc/letsencrypt/live/ssemarket.cn/privkey.pem;
  ssl_session_timeout 5m;
  ssl_protocols TLSv1.2 TLSv1.3;
  ssl_prefer_server_ciphers on;

  client_max_body_size 200m;
  access_log /var/log/nginx/xiaoqiurobot.access.log;

  location / {
    proxy_pass https://host.docker.internal:23008;
    proxy_ssl_server_name on;
    proxy_ssl_name ssemarket.cn;
    proxy_ssl_verify off;

    proxy_http_version 1.1;
    proxy_set_header Host              ssemarket.cn;
    proxy_set_header X-Forwarded-Host  $host;
    proxy_set_header X-Real-IP         $remote_addr;
    proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;

    proxy_set_header Upgrade    $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_read_timeout 86400s;
    proxy_send_timeout 86400s;
    proxy_buffering off;
  }
}
```