# —— 构建阶段 ——
FROM node:20-alpine AS builder
WORKDIR /app

# 部署平台注入的构建参数：后端公网地址 / 前端子路径前缀
ARG VITE_API_BASE=
ARG VITE_BASE_PATH=/
ENV VITE_API_BASE=$VITE_API_BASE \
    VITE_BASE_PATH=$VITE_BASE_PATH

# 先装依赖（利用缓存层），再拷贝源码构建
# .npmrc 指向国内 npm 镜像，加速依赖下载
COPY package.json package-lock.json .npmrc ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build

# —— 运行阶段 ——
FROM nginx:alpine
COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
