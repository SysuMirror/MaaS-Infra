"""Modular Strata serve adapter layer (extracted from Strata/serve/server.py)."""
import sys as _sys
from pathlib import Path as _Path
for _p in (str(_Path(__file__).resolve().parents[4] / "Strata"), str(_Path(__file__).resolve().parents[4] / "Strata" / "tools")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
from maas.llm.adapters.strata_serve.detok import ByteTokenizer, Detokenizer
from maas.llm.adapters.strata_serve.engine_ipc import (
    Engine,
    EngineDied,
    EngineSilent,
    EngineStarting,
    EngineStuck,
    GpuBusy,
    MockEngine,
    ModelBusy,
    StrataEngine,
    _CtlPriorityLock,
)
from maas.llm.adapters.strata_serve.env_helpers import (
    DRAFT_HEAD_FAIL,
    DRAFT_HEAD_HINT,
    ENGINE_REQUEST,
    ENGINE_SILENCE_S,
    EOS_IDS,
    PP_CHUNK_MAX,
    PP_FLOOR_TOK_S,
    PP_SLACK,
    Vision,
    _echoing,
    btrace,
    child_env,
    echo_requests,
    engine_args,
    engine_silence_s,
    experts_loading_words,
    gpu_list,
    hip_visible,
    learned_profile_args,
    narrate_start,
    parse_slot_info,
    profile_shape,
    sched,
    start_failure_hint,
    start_log_tail,
    vision_env,
)
from maas.llm.adapters.strata_serve.protocol import (
    _is_json,
    anthropic_collect,
    anthropic_events,
    openai_chunks,
    openai_collect,
    structured_chunks,
)
from maas.llm.adapters.strata_serve.security import (
    LOOPBACK_NAMES,
    _is_ip,
    _name_in,
    allowed_hosts_of,
    clean_shared_defaults,
    desktop_vram_note,
    host_allowed,
    host_name,
    host_names_for,
    lan_addresses,
    linux_desktop,
    origin_allowed,
    origins_of,
    sampling_defaults_from_config,
    warn_tight_ram,
)
