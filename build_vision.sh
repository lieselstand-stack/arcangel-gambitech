#!/bin/bash
# build_vision.sh — compila o arcangel-vision e devolve o servidor ao agente.
#
# Fluxo: cmake configure -> para o servidor atual -> compila (watchdog) ->
#        sobe o servidor vision (mesma porta/modelo, LowRam preservado, mmproj Qwen4) -> health check ->
#        envia "continue" para o agente (kcpp_agent_gatolina.py).
#
# Uso:  ./build_vision.sh
# Logs: logs/build_<timestamp>.log e logs/server_vision.log
#
# Se algo falhar, o script sai com erro e NAO envia "continue" ao agente.
set -u

ROOT=/media/campoverdy/NVME2/arcangel-vision
LOG_DIR="$ROOT/logs"
TS=$(date +%Y%m%d_%H%M%S)
BUILD_LOG="$LOG_DIR/build_$TS.log"
SERVER_LOG="$LOG_DIR/server_vision.log"
JOBS=$(nproc)
AGENT_PATTERN=kcpp_agent_gatolina.py
SERVER_PATTERN="$ROOT/server/inkling_server.py"
VISION_MMPROJ=/media/campoverdy/NVME2/Qwen4-35B-A3B-UD-IQ3_XXS/mmproj-F16.gguf

mkdir -p "$LOG_DIR"
log() { printf '[%s] %s\n' "$(date +%T)" "$*" | tee -a "$BUILD_LOG"; }
fail() { log "FALHA: $*"; log "veja $BUILD_LOG"; exit 1; }

# Perfil LowRam + configuração validada (fonte única: ~/.config/arcangel/arcangel.env).
conf=${ARCANGEL_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/arcangel/arcangel.env}
if [ -f "$conf" ]; then
  # shellcheck disable=SC1090
  . "$conf"
  log "configuração carregada de $conf"
else
  log "aviso: $conf não encontrado; usando defaults LowRam"
fi
export ARCANGEL_LIB="$ROOT/build/libinkling.so"
export ARCANGEL_MODEL="${ARCANGEL_MODEL:-/media/campoverdy/NVME2/Qwen4-35B-A3B-UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}"
export ARCANGEL_CTX="${ARCANGEL_CTX:-90112}"
export ARCANGEL_CHUNK="${ARCANGEL_CHUNK:-512}"
export ARCANGEL_KV_BITS="${ARCANGEL_KV_BITS:-4}"
export ARCANGEL_PORT="${ARCANGEL_PORT:-5001}"
export ARCANGEL_REASONING="${ARCANGEL_REASONING:-off}"
export ARCANGEL_MMPROJ="${ARCANGEL_MMPROJ:-$VISION_MMPROJ}"
# LowRam defaults se o env não os tiver definido
export Q4_LOWRAM="${Q4_LOWRAM:-1}"
export Q4_HOST_GB="${Q4_HOST_GB:-9.0}"
export Q4_CACHE_SLOTS="${Q4_CACHE_SLOTS:-52}"
export Q4_CACHE_HOSTONLY="${Q4_CACHE_HOSTONLY:-1}"
export Q4_BSTAGE="${Q4_BSTAGE:-0}"
export Q4_NO_CPU="${Q4_NO_CPU:-1}"
export Q4_MARGIN_MB="${Q4_MARGIN_MB:-700}"
export Q4_VERBOSE="${Q4_VERBOSE:-1}"
MODEL="$ARCANGEL_MODEL"
PORT="$ARCANGEL_PORT"

[ -f "$MODEL" ] || fail "modelo não encontrado: $MODEL"
[ -f "$ARCANGEL_MMPROJ" ] || fail "mmproj não encontrado: $ARCANGEL_MMPROJ"

spec_args=()
case "${ARCANGEL_SPEC:-copy}" in
  copy) spec_args+=(--spec-copy --spec-draft-k "${ARCANGEL_SPEC_K:-4}") ;;
  ""|off|none|0) ;;
  *)
    if [ -f "$ARCANGEL_SPEC" ]; then
      spec_args+=(--spec-dspark "$ARCANGEL_SPEC" --spec-draft-k "${ARCANGEL_SPEC_K:-4}")
    fi
    ;;
esac

SERVER_ARGS=(--model "$MODEL" --lib "$ARCANGEL_LIB" --n-ctx "$ARCANGEL_CTX" --kv-bits "$ARCANGEL_KV_BITS"
             --chunk "$ARCANGEL_CHUNK" --port "$PORT" --reasoning-effort "$ARCANGEL_REASONING"
             --mmproj "$ARCANGEL_MMPROJ" "${spec_args[@]}")

# oneAPI precisa estar no ambiente ANTES do cmake para achar icpx/SYCL; o servidor também usa abaixo.
set +u
[ -f /opt/intel/oneapi/setvars.sh ] && . /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
set -u

# ---------- 1. cmake configure ----------
# Só descarta o build/ se o cache apontar para OUTRO checkout (ex.: arcangel original); um build válido
# deste checkout continua incremental.
if [ -f "$ROOT/build/CMakeCache.txt" ] && ! grep -q "^CMAKE_HOME_DIRECTORY:INTERNAL=$ROOT$" "$ROOT/build/CMakeCache.txt"; then
  mv "$ROOT/build" "$ROOT/build.old-$TS"
  log "build/ de outro checkout movido para build.old-$TS"
fi
log "configurando cmake (Release, Ninja, icpx, bmg_g21)..."
cmake -S "$ROOT" -B "$ROOT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DINK_AOT_TARGETS="${INK_AOT_TARGETS:-bmg_g21}" >>"$BUILD_LOG" 2>&1 || fail "cmake configure falhou"
log "configure OK"

# ---------- 2. para o servidor atual ----------
pid=$(pgrep -f "$SERVER_PATTERN" | head -1)
if [ -n "$pid" ]; then
  log "parando servidor atual (pid $pid)..."
  kill "$pid" 2>/dev/null
  for _ in $(seq 1 30); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    log "servidor não parou com SIGTERM; SIGKILL"
    kill -9 "$pid" 2>/dev/null
    sleep 2
  fi
  log "servidor parado"
else
  log "nenhum servidor rodando; seguindo"
fi

# ---------- 3. compila (watchdog: síncrono, checa exit code) ----------
log "compilando libinkling.so + ink-vision com -j$JOBS (pode demorar)..."
if ! cmake --build "$ROOT/build" --target inkling ink-vision -j "$JOBS" >>"$BUILD_LOG" 2>&1; then
  fail "compilação falhou — servidor NÃO reiniciado"
fi
log "compilação OK"

# ---------- 4. sobe o servidor vision ----------
# Mesmo ambiente oneAPI/LowRam que o run.sh usa (setvars + LD_LIBRARY_PATH + env carregado acima).
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/latest/lib:/opt/intel/oneapi/tbb/latest/lib:/opt/intel/oneapi/umf/latest/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

nohup "$ROOT/server/.venv/bin/python" -u "$ROOT/server/inkling_server.py" \
  "${SERVER_ARGS[@]}" >"$SERVER_LOG" 2>&1 &
srv=$!
log "servidor vision iniciado (pid $srv), log: $SERVER_LOG"

# ---------- 5. health check (carregar o modelo pode levar vários minutos) ----------
code=000
for _ in $(seq 1 1200); do  # até ~40 min
  if ! kill -0 "$srv" 2>/dev/null; then
    log "servidor morreu durante o load — veja $SERVER_LOG"
    fail "servidor vision não subiu"
  fi
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
  [ "$code" = "200" ] && break
  sleep 2
done
[ "$code" = "200" ] || fail "timeout aguardando /health (último código: $code)"
log "servidor vision OK em http://127.0.0.1:$PORT"

if [ "${ARCANGEL_BUILD_SKIP_AGENT:-0}" = "1" ]; then
  log "ARCANGEL_BUILD_SKIP_AGENT=1: pulando envio de 'continue' ao agente"
  exit 0
fi

# ---------- 6. envia "continue" ao agente ----------
ap=$(pgrep -f "$AGENT_PATTERN" | head -1)
if [ -z "$ap" ]; then
  log "agente não encontrado — 'continue' NÃO enviado"
  exit 0
fi
pts=$(readlink "/proc/$ap/fd/0" 2>/dev/null || true)
case "$pts" in
  /dev/pts/*)
    if echo "continue" > "$pts" 2>/dev/null; then
      log "'continue' enviado ao agente (pid $ap, $pts)"
    else
      log "não foi possível escrever em $pts — 'continue' NÃO enviado"
    fi
    ;;
  *)
    log "agente sem tty (stdin=$pts) — 'continue' NÃO enviado"
    ;;
esac
log "fluxo concluído"
