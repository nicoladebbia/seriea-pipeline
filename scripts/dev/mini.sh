#!/usr/bin/env bash
# The Mac mini, from another Mac on the same Tailscale network.
#
# The mini is the machine that runs the system: the launchd jobs, the data
# folder, the bets, Telegram. This helper runs on the OTHER Mac (the MacBook
# Air) and reaches the mini over SSH. `scripts/dev/setup_air.sh` installs it as
# `mini` on the PATH and writes the `Host mini` entry it uses.
#
#   mini              Claude Code ON the mini, in this project (a tmux session
#                     that stays alive when the lid closes; run again to resume)
#   mini shell        a plain shell on the mini, in the project folder
#   mini run CMD...   one command on the mini, in the project folder
#   mini status       branch, last commit, the code-sync verdict, the services
#   mini logs [NAME]  the end of a log file on the mini (default: pipeline)
#   mini data         copy the mini's data folder into THIS clone (one way)
#   mini config       copy the mini's Claude setup (rules, agents, skills) here
#   mini dash         open the mini's dashboard in the browser
#   mini unlock       unlock the mini's login keychain for SSH sessions
#
# bash 3.2 (the one macOS ships): no associative arrays, no mapfile.
set -euo pipefail

HOST="${MINI_SSH_HOST:-mini}"
REPO_ON_MINI="${MINI_REPO:-dev/seriea-pipeline}" # relative to the mini's home
SESSION="${MINI_TMUX_SESSION:-air}"
HERE="$(cd "$(dirname "$(readlink "${BASH_SOURCE[0]}" 2>/dev/null || echo "${BASH_SOURCE[0]}")")/../.." && pwd)"

die() {
  echo "mini: $*" >&2
  exit 1
}

# One word, single-quoted, for a shell on the other side. printf %q is not
# enough: bash 3.2 (the one macOS ships) leaves a leading = or ~ unescaped, and
# the mini's zsh expands both ("=ls" became /bin/ls, "~" the mini's home).
quote() {
  local q="'" word="$1"
  word=${word//$q/$q\\$q$q}
  printf '%s' "$q$word$q"
}

# One command line on the mini. An SSH command gets a bare PATH, so it goes
# through the mini's login shell: with a terminal (Claude, a shell) the full
# interactive profile; without one (status, logs, run) the login profile plus
# the folders the tools live in. An interactive shell with no terminal can
# wait on its own profile for ever (seen while testing this script).
on_mini() {
  local tty="$1" body
  shift
  body="cd ~/$REPO_ON_MINI && $*"
  if [ -n "$tty" ]; then
    ssh -t "$HOST" "zsh -lic $(quote "$body")"
  else
    body="export PATH=\"\$HOME/.local/bin:\$HOME/.local/share/mise/shims:\$PATH\"; $body"
    ssh "$HOST" "zsh -lc $(quote "$body")" </dev/null
  fi
}

reachable() {
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" true 2>/dev/null ||
    die "cannot reach '$HOST' over SSH. Is Tailscale on (on both Macs)? Run scripts/dev/setup_air.sh once if this Mac was never set up."
}

mini_hostname() {
  ssh -G "$HOST" | awk '$1 == "hostname" {print $2}'
}

cmd_claude() {
  reachable
  # A tmux session keeps Claude running on the mini when this Mac sleeps or
  # the connection drops. It is created once and attached to afterwards.
  # A tmux target matches by PREFIX unless it starts with "=": without it,
  # `air` would find and attach `air-shell` the day `air` is gone.
  on_mini -t "
    if ! tmux has-session -t '=$SESSION' 2>/dev/null; then
      tmux new-session -d -s '$SESSION' -c \"\$PWD\" \"zsh -lic 'claude; exec zsh -l'\"
    fi
    exec tmux attach -t '=$SESSION'"
}

cmd_shell() {
  reachable
  # -s is a name, not a target: -A finds a session by its whole name only.
  on_mini -t "exec tmux new-session -A -s '$SESSION-shell' -c \"\$PWD\""
}

cmd_run() {
  [ $# -gt 0 ] || die "run what? e.g. mini run git status"
  reachable
  local line="" word
  for word in "$@"; do line="$line $(quote "$word")"; done
  on_mini "" "$line"
}

cmd_status() {
  reachable
  on_mini "" '
    echo "== code on the mini"
    git status -sb | head -5
    git log -1 --format="%h %s (%cr)"
    echo "== code sync (a push goes live here once its tests pass)"
    .venv/bin/python -c "
from scripts.pipeline.health_check import check_code_sync, check_remote_control
for name, check in ((\"code sync\", check_code_sync), (\"remote session\", check_remote_control)):
    found = check()
    print(\"  \" + name + \": \" + str(found[\"status\"]) + \": \" + str(found[\"detail\"]))
" 2>/dev/null || echo "  could not be asked (is the code on the mini older than this helper?)"
    echo "== jobs with a failed last run"
    launchctl list | awk "/com.seriea-pipeline/ && \$2 != 0 && \$2 != \"-\" {print \"  \" \$3 \" exit \" \$2}"
    echo "== always-on services"
    launchctl list | awk "/com.seriea-pipeline.(web-dashboard|live-loop|telegram-bot)/ {print \"  \" \$3 \" pid \" \$1}"'
}

cmd_logs() {
  reachable
  local name="${1:-pipeline}"
  case "$name" in *[!A-Za-z0-9._-]*) die "a log name is letters, digits, dot, dash" ;; esac
  on_mini "" "tail -n 60 logs/$name.log 2>/dev/null || { echo 'no logs/$name.log; these exist:'; ls logs | head -40; }"
}

# Never copied, whatever folder it is found in: the keys stay on the machine that bets.
NO_KEYS=(--exclude '.env*' --exclude '.credentials*')

cmd_data() {
  reachable
  [ -d "$HERE/.git" ] || die "$HERE is not the project's clone"
  echo "Copying the mini's data folder into $HERE/data (one way; nothing on the mini changes)…"
  mkdir -p "$HERE/data"
  rsync -az --stats "${NO_KEYS[@]}" --exclude '.*.lock' --exclude '.*.tmp*' \
    "$HOST:$REPO_ON_MINI/data/" "$HERE/data/" | tail -4
  echo "Done. This copy is a snapshot: the mini's keeps moving."
  echo "A file the mini has since deleted stays here; remove $HERE/data first for an exact copy."
}

cmd_config() {
  reachable
  local stamp user_dir air_slug mini_slug mini_home
  stamp="$(date +%Y%m%d-%H%M%S)"
  user_dir="$HOME/.claude"
  mkdir -p "$user_dir" "$HOME/dev"
  # A file that differs here is kept beside the new one, never lost: every copy
  # below takes these two options.
  local keep=(--backup "--suffix=.before-mini-$stamp")
  echo "Copying the mini's Claude setup (rules, agents, hooks, skills)…"
  rsync -a "${keep[@]}" "$HOST:.claude/CLAUDE.md" "$user_dir/CLAUDE.md"
  for dir in agents hooks output-styles; do
    ssh "$HOST" "test -d .claude/$dir" && rsync -a "${keep[@]}" "${NO_KEYS[@]}" "$HOST:.claude/$dir/" "$user_dir/$dir/"
  done
  # skills on the mini are partly links into other folders: copy what they point at
  ssh "$HOST" "test -d .claude/skills" &&
    rsync -aL "${keep[@]}" "${NO_KEYS[@]}" --exclude .trash --exclude synced "$HOST:.claude/skills/" "$user_dir/skills/"
  for file in settings.json keybindings.json statusline.sh; do
    ssh "$HOST" "test -f .claude/$file" && rsync -a "${keep[@]}" "$HOST:.claude/$file" "$user_dir/$file"
  done
  # the workspace rules every project under ~/dev loads
  for file in CLAUDE.md PROJECTS.md; do
    ssh "$HOST" "test -f dev/$file" && rsync -a "${keep[@]}" "$HOST:dev/$file" "$HOME/dev/$file"
  done
  # The project's notes. A project's folder under ~/.claude/projects is its path
  # with every character that is not a letter or a digit turned into a dash, so
  # each Mac's own folder is named from its OWN path: the two accounts need not
  # share a name.
  mini_home="$(ssh "$HOST" 'printf %s "$HOME"')"
  mini_slug="$(printf '%s/%s' "$mini_home" "$REPO_ON_MINI" | sed 's/[^A-Za-z0-9]/-/g')"
  air_slug="$(printf '%s' "$HERE" | sed 's/[^A-Za-z0-9]/-/g')"
  if ssh "$HOST" "test -d .claude/projects/$mini_slug/memory"; then
    mkdir -p "$user_dir/projects/$air_slug/memory"
    rsync -au "${keep[@]}" "${NO_KEYS[@]}" "$HOST:.claude/projects/$mini_slug/memory/" "$user_dir/projects/$air_slug/memory/"
  fi
  echo "Done. Logins, chat history and plugins are per Mac and were not copied."
}

cmd_dash() {
  local name
  name="$(mini_hostname)"
  [ -n "$name" ] || die "no hostname for '$HOST' in ~/.ssh/config"
  open "http://$name:5001"
}

cmd_unlock() {
  reachable
  echo "Type the MINI's login password (it unlocks the keychain Claude's login is kept in):"
  ssh -t "$HOST" 'security unlock-keychain ~/Library/Keychains/login.keychain-db'
}

case "${1:-claude}" in
  claude) cmd_claude ;;
  shell) cmd_shell ;;
  run)
    shift
    cmd_run "$@"
    ;;
  status) cmd_status ;;
  logs)
    shift
    cmd_logs "$@"
    ;;
  data) cmd_data ;;
  config) cmd_config ;;
  dash) cmd_dash ;;
  unlock) cmd_unlock ;;
  -h | --help | help) sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ;;
  *) die "unknown command '$1' (mini help)" ;;
esac
