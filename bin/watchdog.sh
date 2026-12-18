#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$PROJECT_DIR/data"
WATCHDOG_PID_FILE="$DATA_DIR/watchdog.pid"
BRIDGE_PID_FILE="$DATA_DIR/bridge.pid"
LOG_FILE="$DATA_DIR/watchdog.log"
RUNNER="$PROJECT_DIR/bin/long-connection"
grace_seconds="${BRIDGE_STOP_TIMEOUT_SECONDS:-120}"
[[ "$grace_seconds" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "Invalid BRIDGE_STOP_TIMEOUT_SECONDS" >&2; exit 2; }

mkdir -p "$DATA_DIR"

_is_pid_alive() {
  local pid="${1:-}"
  [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

_read_pid() {
  local file="$1"
  [[ -f "$file" ]] && tr -d '[:space:]' < "$file" || true
}

_rotate_watchdog_log() {
  local max_bytes="${WATCHDOG_LOG_MAX_BYTES:-20971520}"
  if [[ -f "$LOG_FILE" ]]; then
    local size
    size="$(wc -c < "$LOG_FILE" 2>/dev/null || echo 0)"
    if [[ "$size" -ge "$max_bytes" ]]; then
      [[ -f "$LOG_FILE.1" ]] && mv -f "$LOG_FILE.1" "$LOG_FILE.2" 2>/dev/null || true
      mv -f "$LOG_FILE" "$LOG_FILE.1" 2>/dev/null || true
    fi
  fi
}

_notify_crash_loop() {
  local count="$1"
  local rc="$2"
  local notify_script="${WATCHDOG_NOTIFY_SCRIPT:-}"
  if [[ -f "$notify_script" ]] && command -v node >/dev/null 2>&1; then
    timeout 20 node "$notify_script" \
      --title "WorkBuddy 守护进程连续崩溃告警" \
      --status "action" \
      --body "bridge 连续短时崩溃 ${count} 次（最近退出码 ${rc}），退避已拉长至最长 300s，请检查 data/watchdog.log 与 bridge.log。" \
      >/dev/null 2>&1 && return 0
  fi
  echo "ERROR: crash notification failed or notifier unavailable" >>"$LOG_FILE"
  return 1
}

_run_loop() {
  local child_pid=""
  local stop_requested=0
  local backoff=3
  local short_crash_count=0
  local alerted_crash_loop=0

  _handle_term() {
    stop_requested=1
    if _is_pid_alive "$child_pid"; then
      kill -TERM "$child_pid" 2>/dev/null || true
      for _ in $(seq 1 $((grace_seconds * 2))); do
        _is_pid_alive "$child_pid" || break
        sleep 0.5
      done
      if _is_pid_alive "$child_pid"; then
        echo "WARNING: drain timed out after ${grace_seconds}s" >>"$LOG_FILE"
        kill -KILL "$child_pid" 2>/dev/null || true
      fi
      wait "$child_pid" 2>/dev/null || true
    fi
    rm -f "$BRIDGE_PID_FILE" "$WATCHDOG_PID_FILE"
    exit 0
  }

  trap _handle_term TERM INT

  echo "$$" > "$WATCHDOG_PID_FILE"
  while [[ "$stop_requested" -eq 0 ]]; do
    _rotate_watchdog_log
    local start_ts
    start_ts="$(date +%s)"
    "$RUNNER" "$@" >>"$LOG_FILE" 2>&1 &
    child_pid="$!"
    echo "$child_pid" > "$BRIDGE_PID_FILE"

    local rc=0
    wait "$child_pid" || rc=$?
    rm -f "$BRIDGE_PID_FILE"
    [[ "$stop_requested" -eq 1 ]] && break

    local elapsed=$(( $(date +%s) - start_ts ))
    if [[ "$elapsed" -ge 60 ]]; then
      backoff=3
      short_crash_count=0
      alerted_crash_loop=0
    else
      short_crash_count=$(( short_crash_count + 1 ))
    fi
    printf '%s WARNING feishu-workbuddy.watchdog: bridge exited (code=%s, uptime=%ss, short_crashes=%s), restarting in %ss\n' \
      "$(date '+%Y-%m-%d %H:%M:%S')" "$rc" "$elapsed" "$short_crash_count" "$backoff" >>"$LOG_FILE"
    if [[ "$short_crash_count" -ge 5 && "$alerted_crash_loop" -eq 0 ]]; then
      if _notify_crash_loop "$short_crash_count" "$rc"; then
        alerted_crash_loop=1
      fi
    fi
    sleep "$backoff" &
    wait "$!" || true
    local max_backoff=15
    if [[ "$short_crash_count" -ge 5 ]]; then
      max_backoff=300
    fi
    if [[ "$backoff" -lt "$max_backoff" ]]; then
      backoff=$(( backoff * 2 ))
      [[ "$backoff" -gt "$max_backoff" ]] && backoff="$max_backoff"
    fi
  done
}

cmd="${1:-status}"
shift || true

case "$cmd" in
  _loop)
    _run_loop "$@"
    ;;
  start)
    wd_pid="$(_read_pid "$WATCHDOG_PID_FILE")"
    if _is_pid_alive "$wd_pid"; then
      echo "watchdog already running (PID $wd_pid)"
      exit 0
    fi
    if [[ $# -eq 0 ]]; then
      set -- --model sage
    fi
    setsid "$0" _loop "$@" </dev/null >/dev/null 2>&1 &
    sleep 2
    wd_pid="$(_read_pid "$WATCHDOG_PID_FILE")"
    br_pid="$(_read_pid "$BRIDGE_PID_FILE")"
    echo "watchdog started (watchdog PID=${wd_pid:-unknown}, bridge PID=${br_pid:-starting})"
    ;;
  stop)
    wd_pid="$(_read_pid "$WATCHDOG_PID_FILE")"
    br_pid="$(_read_pid "$BRIDGE_PID_FILE")"
    if _is_pid_alive "$wd_pid"; then
      kill -TERM "$wd_pid" 2>/dev/null || true
    elif _is_pid_alive "$br_pid"; then
      kill -TERM "$br_pid" 2>/dev/null || true
    fi
    for _ in $(seq 1 $(((grace_seconds + 25) * 2))); do
      if ! _is_pid_alive "$wd_pid" && ! _is_pid_alive "$br_pid"; then break; fi
      sleep 0.5
    done
    if _is_pid_alive "$wd_pid" || _is_pid_alive "$br_pid"; then
      echo "stop timed out; refusing overlapping restart" >&2
      exit 1
    fi
    rm -f "$WATCHDOG_PID_FILE" "$BRIDGE_PID_FILE"
    echo "watchdog stopped"
    ;;
  restart)
    "$0" stop
    "$0" start "$@"
    ;;
  status)
    wd_pid="$(_read_pid "$WATCHDOG_PID_FILE")"
    br_pid="$(_read_pid "$BRIDGE_PID_FILE")"
    if _is_pid_alive "$wd_pid"; then
      echo "watchdog: running (PID $wd_pid)"
    else
      echo "watchdog: stopped"
    fi
    if _is_pid_alive "$br_pid"; then
      echo "bridge: running (PID $br_pid)"
    else
      echo "bridge: stopped"
    fi
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status} [--model sage ...]" >&2
    exit 2
    ;;
esac
