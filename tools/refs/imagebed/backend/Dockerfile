# —— 构建阶段 ——
FROM golang:1.25-alpine AS builder
WORKDIR /src

ENV CGO_ENABLED=0 \
    GOOS=linux \
    GO111MODULE=on \
    GOPROXY=https://goproxy.cn,direct \
    GOSUMDB=sum.golang.google.cn

# 先下载依赖（利用缓存层），再编译
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN go build -trimpath -ldflags "-s -w" -o /imagebed .

# —— 运行阶段 ——
# 数据目录 /data 经 bind mount 挂载宿主机 /root/SSE_Market/sse-sdpy/data/imagebed，
# 该路径位于 root 家目录（0700），非 root 用户无法写入，故容器以 root 运行。
FROM alpine:3.20
RUN apk add --no-cache ca-certificates tzdata \
    && mkdir -p /data

WORKDIR /app
COPY --from=builder /imagebed ./imagebed
COPY config.yaml ./config.yaml

EXPOSE 3000

# 端口 / 公网前缀 / 数据目录均可由环境变量覆盖（config.yaml 提供默认值）
ENV PORT=3000 \
    PUBLIC_BASE= \
    DATA_DIR=/data \
    DB_PATH=/data/imagebed.db \
    SERVER_MODE=release

CMD ["./imagebed"]
