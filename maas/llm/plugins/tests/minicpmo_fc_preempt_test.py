#!/usr/bin/env python3
import json, sys, threading, time
sys.path.insert(0, "/home/cloud/maas/llm/plugins/tests")
from minicpmo_maas_harness import WSClient, b64_file

PORT=int(sys.argv[1]) if len(sys.argv)>1 else 18093
wav=b64_file("/home/cloud/logs/omni-tts-test/out.wav")
ws=WSClient("127.0.0.1", PORT, "/backend", timeout=180)
events=[]; lock=threading.Lock(); done=threading.Event(); closed=threading.Event()
def reader():
    while not closed.is_set():
        try: e=ws.recv_json(timeout=0.2)
        except Exception as ex:
            print("reader err", repr(ex), flush=True); break
        if e is None: continue
        with lock:
            e["_t"]=round(time.time()-T0,3); events.append(e)
        if e.get("type") in ("session.closed","error"):
            print("WS_ERR", e, flush=True)

try:
    ws.send_json({"type":"session.init","payload":{
        "mode":"full_duplex","fc_duplex":True,"input_mode":"audio",
        "use_tts":False,"generate_audio":False,
        "system":{"segments":[{"kind":"text","text":"You are a helpful assistant. Think carefully and write a long internal reasoning block before answering."}],"tools":[]},
        "config":{"max_spoken_tokens":8,"non_spoken_budgets_while_listening":[300],"non_spoken_budgets_while_speaking":[300]}}})
    ev=ws.recv_json(timeout=30); print("INIT", ev, flush=True)
    assert ev and ev.get("type")=="session.created", ev
    T0=time.time(); threading.Thread(target=reader, daemon=True).start()
    ws.send_json({"type":"input.append","input":{"input_id":"f0","audio_base64":wav}})
    # wait until f0 has started streaming think
    deadline=time.time()+20
    while time.time()<deadline:
        with lock:
            if any(e.get("input_id")=="f0" for e in events): break
        time.sleep(0.05)
    t_send=round(time.time()-T0,3)
    ws.send_json({"type":"input.append","input":{"input_id":"v1","audio_base64":wav}})
    # wait for v1 committed and f0 committed
    deadline=time.time()+60
    while time.time()<deadline:
        with lock:
            v_done=any(e.get("input_id")=="preempt_v1" and e.get("type")=="response.unit.committed" for e in events)
            f_done=any(e.get("input_id")=="f0" and e.get("type")=="response.unit.committed" for e in events)
        if v_done and f_done: break
        time.sleep(0.1)
    # continuation unit in same FC session
    ws.send_json({"type":"input.append","input":{"input_id":"f1","audio_base64":wav}})
    deadline=time.time()+60
    while time.time()<deadline:
        with lock:
            if any(e.get("input_id")=="f1" and e.get("type")=="response.unit.committed" for e in events): break
        time.sleep(0.1)
    time.sleep(0.3)
    with lock: snapshot=list(events)
    def first(pred):
        for e in snapshot:
            if pred(e): return e["_t"]
        return None
    def counts(e):
        return {"n": sum(1 for x in snapshot if e(x)), "types": sorted(set(x.get("type") for x in snapshot if e(x)))}
    res={
      "init": ev.get("session_id"),
      "v1_sent": t_send,
      "f0_first": first(lambda e: e.get("input_id")=="f0"),
      "f0_committed": first(lambda e: e.get("input_id")=="f0" and e.get("type")=="response.unit.committed"),
      "v1_first": first(lambda e: e.get("input_id")=="preempt_v1"),
      "v1_committed": first(lambda e: e.get("input_id")=="preempt_v1" and e.get("type")=="response.unit.committed"),
      "f1_committed": first(lambda e: e.get("input_id")=="f1" and e.get("type")=="response.unit.committed"),
      "f0_events": counts(lambda e: e.get("input_id")=="f0"),
      "v1_events": counts(lambda e: e.get("input_id")=="preempt_v1"),
      "f1_events": counts(lambda e: e.get("input_id")=="f1"),
      "errors": [e for e in snapshot if e.get("type") in ("error","session.closed")],
      "v1_text": "".join(e.get("text","") for e in snapshot if e.get("input_id")=="preempt_v1" and e.get("type")=="response.output.delta" and e.get("kind")=="text"),
    }
    ok=(res["v1_committed"] is not None and res["f0_committed"] is not None and res["f1_committed"] is not None
        and res["v1_committed"] < res["f0_committed"] and not res["errors"])
    res["ok"]=ok
    print(json.dumps(res, ensure_ascii=False, indent=2))
    ws.send_json({"type":"session.close"})
    sys.exit(0 if ok else 1)
finally:
    closed.set()
    try: ws.close()
    except Exception: pass
