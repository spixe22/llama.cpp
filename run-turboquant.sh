#!/usr/bin/env bash
set -u
set -o pipefail

BIN="./build/bin/llama-cli"
MODEL="models/Qwen3.5-27B.Q4_K_M.gguf"
PROMPT='Explain transformers like I'\''m a physicist'
CHAT_ARGS=(
  -cnv
  -st
  --jinja
  --reasoning-budget 0
)

LOG_DIR="./logs"
mkdir -p "$LOG_DIR"
LAST_LOGFILE=""

timestamp() {
  date +"%Y-%m-%d_%H-%M-%S"
}

log() {
  printf "[%s] %s\n" "$(date +"%H:%M:%S")" "$*"
}

fail() {
  log "ERROR: $*"
  exit 1
}

check_requirements() {
  [[ -x "$BIN" ]] || fail "Не найден бинарь: $BIN"
  [[ -f "$MODEL" ]] || fail "Не найдена модель: $MODEL"
}

cleanup_llama() {
  log "Чищу возможные зависшие llama-cli..."
  pkill -f "build/bin/llama-cli" >/dev/null 2>&1 || true
  sleep 1
}

show_gpu() {
  log "Состояние GPU:"
  nvidia-smi || true
  echo
}

run_profile() {
  local name="$1"
  shift

  local logfile="${LOG_DIR}/$(timestamp)_${name}.log"
  LAST_LOGFILE="$logfile"

  log "========================================"
  log "Пробую профиль: $name"
  log "Лог: $logfile"
  log "Команда: $BIN $*"
  log "========================================"

  cleanup_llama
  show_gpu

  set +e
  "$BIN" "$@" 2>&1 | tee "$logfile"
  local status=${PIPESTATUS[0]}
  set -e

  echo
  if [[ $status -eq 0 ]]; then
    log "Профиль '$name' завершился успешно"
    return 0
  else
    log "Профиль '$name' упал с кодом: $status"
    return $status
  fi
}

is_known_turbo_blocker() {
  [[ -n "$LAST_LOGFILE" ]] || return 1
  grep -Eq "requires flash_attn|cannot run the operation \(SET_ROWS\)|Failed to parse input" "$LAST_LOGFILE"
}

run_sanitizer() {
  local logfile="${LOG_DIR}/$(timestamp)_sanitize.log"

  command -v compute-sanitizer >/dev/null 2>&1 || fail "compute-sanitizer не найден в PATH"

  cleanup_llama
  show_gpu

  log "Запускаю compute-sanitizer..."
  set +e
  compute-sanitizer --tool memcheck \
    "$BIN" \
    -m "$MODEL" \
    "${CHAT_ARGS[@]}" \
    -ngl 36 \
    -c 1536 \
    -b 64 \
    -ub 32 \
    -fa on \
    --cache-type-k turbo3 \
    --cache-type-v turbo3 \
    -p "$PROMPT" 2>&1 | tee "$logfile"
  local status=${PIPESTATUS[0]}
  set -e

  log "Sanitizer log: $logfile"
  exit "$status"
}

run_stable_non_turbo() {
  run_profile "stable_non_turbo" \
    -m "$MODEL" \
    "${CHAT_ARGS[@]}" \
    -ngl 35 \
    -c 1024 \
    -b 64 \
    -ub 32 \
    -fa off \
    -p "$PROMPT"
}

main() {
  set -e
  check_requirements

  local mode="${1:-auto}"

  case "$mode" in
    auto)
      log "Режим: auto"
      ;;

    sanitize)
      run_sanitizer
      ;;

    non-turbo)
      run_stable_non_turbo
      exit $?
      ;;

    *)
      fail "Неизвестный режим '$mode'. Используй: auto | sanitize | non-turbo"
      ;;
  esac

  log "Проверяю базовый non-turbo chat path перед TurboQuant..."
  if ! run_stable_non_turbo; then
    fail "Базовый non-turbo chat path не запустился. TurboQuant пока рано проверять."
  fi

  log "Базовый non-turbo chat path работает. Перехожу к TurboQuant-профилям."

  # Профили от стабильного к агрессивному
  # Для turbo V-cache требуется flash attention.
  # Для turbo KV на CUDA не используем -nkvo: путь без offload падает на SET_ROWS.
  if run_profile "turbo_safe" \
    -m "$MODEL" \
    "${CHAT_ARGS[@]}" \
    -ngl 36 \
    -c 1536 \
    -b 64 \
    -ub 32 \
    -fa on \
    --cache-type-k turbo3 \
    --cache-type-v turbo3 \
    -p "$PROMPT"
  then
    exit 0
  elif is_known_turbo_blocker; then
    log "Обнаружено ограничение CUDA backend для TurboQuant (см. $LAST_LOGFILE)."
    log "Перехожу к non-turbo профилю без повторных аварийных запусков turbo."
    if run_stable_non_turbo; then
      exit 0
    fi
    fail "Даже non-turbo профиль не запустился после TurboQuant blocker."
  fi

  if run_profile "turbo_mid" \
    -m "$MODEL" \
    "${CHAT_ARGS[@]}" \
    -ngl 40 \
    -c 2048 \
    -b 64 \
    -ub 32 \
    -fa on \
    --cache-type-k turbo3 \
    --cache-type-v turbo3 \
    -p "$PROMPT"
  then
    exit 0
  fi

  if run_profile "turbo_fast" \
    -m "$MODEL" \
    "${CHAT_ARGS[@]}" \
    -ngl 40 \
    -c 2048 \
    -b 128 \
    -ub 64 \
    -fa on \
    --cache-type-k turbo3 \
    --cache-type-v turbo3 \
    -p "$PROMPT"
  then
    exit 0
  fi

  if run_profile "turbo_aggressive" \
    -m "$MODEL" \
    "${CHAT_ARGS[@]}" \
    -ngl 40 \
    -c 2048 \
    -b 128 \
    -ub 64 \
    -fa on \
    --cache-type-k turbo3 \
    --cache-type-v turbo3 \
    -p "$PROMPT"
  then
    exit 0
  fi

  log "Все TurboQuant-профили упали."
  log "Пробую контрольный запуск без TurboQuant..."

  if run_stable_non_turbo; then
    log "Обычный запуск без TurboQuant работает."
    log "Значит проблема почти наверняка в TurboQuant/CUDA пути."
    exit 0
  fi

  fail "Даже non-turbo профиль не запустился."
}

main "$@"
