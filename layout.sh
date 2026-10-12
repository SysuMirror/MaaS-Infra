#!/bin/bash
# 布局切换（实验用，随时可回滚）
#   layout.sh dual    每卡一个独立实例：GPU0→8091、GPU1→8092，网关按会话粘性分流
#   layout.sh split   现生产：一个实例跨两卡分层切分（8090）
#   layout.sh status  看当前是哪套、各实例健康
# 切换会停服：dual 起两个实例各需 2-3 分钟加载。
set -u
SC="supervisorctl -c /home/cloud/deploy/supervisord.conf"
CFG=/home/cloud/rag-proxy/config.json
KEY=$(cat /home/cloud/logs/strata-api-key.txt)

health() {  # health <port>
  curl -sf --max-time 5 -H "Authorization: Bearer $KEY" "http://127.0.0.1:$1/health" >/dev/null && echo ok || echo down
}

set_proxy() {  # set_proxy split|dual
  python3 - "$CFG" "$1" <<'PY'
import json, sys
path, mode = sys.argv[1], sys.argv[2]
c = json.load(open(path))
if mode == "dual":
    c["upstream"] = "http://127.0.0.1:8091"
    c["upstreams"] = ["http://127.0.0.1:8091", "http://127.0.0.1:8092"]
else:
    c["upstream"] = "http://127.0.0.1:8090"
    c.pop("upstreams", None)
json.dump(c, open(path, "w"), indent=1)
print("proxy upstreams:", c.get("upstreams") or c["upstream"])
PY
}

case "${1:-status}" in
  dual)
    echo dual > ~/deploy/layout.mode
    echo "== 切到「每卡一个实例」 =="
    $SC reread >/dev/null; $SC update >/dev/null
    echo "停切分实例…"; $SC stop strata
    set_proxy dual
    $SC restart rag-proxy >/dev/null
    echo "起两个单卡实例（各 2-3 分钟加载）…"
    $SC start strata-a; $SC start strata-b
    for i in $(seq 1 60); do
      a=$(health 8091); b=$(health 8092)
      [ "$a" = ok ] && [ "$b" = ok ] && { echo "两个实例就绪（$((i*5))s）"; break; }
      sleep 5
    done
    echo "8091(GPU0)=$(health 8091)  8092(GPU1)=$(health 8092)"
    ;;
  split)
    echo split > ~/deploy/layout.mode
    echo "== 切回「双卡分层切分」（现生产） =="
    $SC stop strata-a strata-b 2>/dev/null
    set_proxy split
    $SC restart rag-proxy >/dev/null
    $SC start strata
    for i in $(seq 1 60); do
      [ "$(health 8090)" = ok ] && { echo "切分实例就绪（$((i*5))s）"; break; }
      sleep 5
    done
    echo "8090=$(health 8090)"
    ;;
  status)
    $SC status | grep -E "strata|rag-proxy"
    echo "8090=$(health 8090) 8091=$(health 8091) 8092=$(health 8092)"
    python3 -c "import json;c=json.load(open('$CFG'));print('proxy:', c.get('upstreams') or c['upstream'])"
    ;;
  *) echo "用法: layout.sh dual|split|status"; exit 2 ;;
esac
