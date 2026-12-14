#!/usr/bin/env bash
# One-time setup of a second Mac (the MacBook Air) for this project.
#
# Run it ON the second Mac, with Tailscale on, from any folder:
#
#   bash <(ssh <user>@<the mini's Tailscale name or address> 'cat dev/seriea-pipeline/scripts/dev/setup_air.sh')
#
# What it leaves behind, each step skipped when already done (safe to re-run):
#   1. an SSH entry `mini` for the Mac mini (key login, no password afterwards)
#   2. git, gh, uv, tmux and Claude Code installed
#   3. this project cloned at the SAME path as on the mini (~/dev/seriea-pipeline)
#      with its Python environment, so tests run here
#   4. the mini's Claude setup copied (rules, agents, hooks, skills, project notes)
#   5. a background job that keeps the clone's `main` up to date every 5 minutes
#   6. the `mini` command (scripts/dev/mini.sh): Claude Code ON the mini, from here
#
# It never copies `.env` (the keys stay on the mini: a second machine holding
# them could bet, spend credits and send cards twice) and never changes the mini.
#
# bash 3.2 (the one macOS ships): no associative arrays, no mapfile.
set -euo pipefail

MINI_NAME="${MINI_NAME:-nicolas-mac-mini}" # the mini's Tailscale machine name
MINI_USER="${MINI_USER:-$USER}"
MINI_REPO="${MINI_REPO:-dev/seriea-pipeline}" # relative to the mini's home
LOCAL_REPO="${LOCAL_REPO:-$HOME/dev/seriea-pipeline}"
AGENT_LABEL="com.seriea-air.follow-main"
DRY_RUN="${DRY_RUN:-0}"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
note() { printf '   %s\n' "$*"; }
die() {
  printf '\n\033[31mStopped: %s\033[0m\n' "$*" >&2
  exit 1
}
run() {
  if [ "$DRY_RUN" = "1" ]; then
    printf '   would run: %s\n' "$*"
  else
    "$@"
  fi
}

[ "$(uname -s)" = "Darwin" ] || die "this sets up a Mac"

# ---------------------------------------------------------------- 1. SSH ----
tailscale_bin() {
  command -v tailscale 2>/dev/null && return
  [ -x /Applications/Tailscale.app/Contents/MacOS/Tailscale ] && echo /Applications/Tailscale.app/Contents/MacOS/Tailscale
  return 0
}

mini_addresses() {
  # the name first (it survives the mini getting a new address), then the address
  echo "$MINI_NAME"
  local ts
  ts="$(tailscale_bin)"
  if [ -n "$ts" ]; then "$ts" ip -4 "$MINI_NAME" 2>/dev/null | head -1 || true; fi
  [ -n "${MINI_ADDRESS:-}" ] && echo "$MINI_ADDRESS"
  return 0
}

try_login() { # address [identity file]
  local addr="$1" key="${2:-}"
  if [ -n "$key" ]; then
    ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new \
      -o IdentitiesOnly=yes -i "$key" "$MINI_USER@$addr" true 2>/dev/null
  else
    ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new "$MINI_USER@$addr" true 2>/dev/null
  fi
}

setup_ssh() {
  say "1/6  SSH to the Mac mini"
  if grep -qE '^Host[[:space:]]+([^#]*[[:space:]])?mini([[:space:]]|$)' "$HOME/.ssh/config" 2>/dev/null &&
    ssh -o BatchMode=yes -o ConnectTimeout=8 mini true 2>/dev/null; then
    note "already set up (ssh mini works)"
    return
  fi
  mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
  local addr="" key="" a k
  for a in $(mini_addresses); do
    if try_login "$a"; then
      addr="$a"
      break
    fi
    for k in "$HOME"/.ssh/*.pub; do
      [ -f "$k" ] || continue
      if try_login "$a" "${k%.pub}"; then
        addr="$a"
        key="${k%.pub}"
        break 2
      fi
    done
  done
  if [ -z "$addr" ]; then
    # no key of this Mac is accepted yet: install one, typing the mini's password once
    for a in $(mini_addresses); do
      if nc -z -G 5 "$a" 22 2>/dev/null; then
        addr="$a"
        break
      fi
    done
    [ -n "$addr" ] || die "the mini ($MINI_NAME) does not answer. Turn Tailscale on here and on the mini, then run this again."
    key="$HOME/.ssh/id_ed25519"
    [ -f "$key" ] || run ssh-keygen -q -t ed25519 -N "" -C "$(scutil --get LocalHostName 2>/dev/null || hostname)->mac-mini" -f "$key"
    note "Type the MINI's login password once, to let this Mac in:"
    run ssh-copy-id -i "$key.pub" -o StrictHostKeyChecking=accept-new "$MINI_USER@$addr"
  fi
  if ! grep -qE '^Host[[:space:]]+([^#]*[[:space:]])?mini([[:space:]]|$)' "$HOME/.ssh/config" 2>/dev/null; then
    if [ "$DRY_RUN" = "1" ]; then
      note "would add 'Host mini' ($MINI_USER@$addr) to ~/.ssh/config"
    else
      {
        printf '\n# The Mac mini that runs seriea-pipeline (added by scripts/dev/setup_air.sh)\n'
        printf 'Host mini\n    HostName %s\n    User %s\n' "$addr" "$MINI_USER"
        [ -n "$key" ] && printf '    IdentityFile %s\n    IdentitiesOnly yes\n' "$key"
        printf '    ServerAliveInterval 30\n    ServerAliveCountMax 6\n'
      } >>"$HOME/.ssh/config"
      chmod 600 "$HOME/.ssh/config"
    fi
  fi
  [ "$DRY_RUN" = "1" ] || ssh -o BatchMode=yes -o ConnectTimeout=8 mini true || die "ssh mini still fails; see ~/.ssh/config"
  [ "$DRY_RUN" = "1" ] || ssh mini "test -d $MINI_REPO/.git" || die "the mini has no project at ~/$MINI_REPO"
  note "ssh mini works"
}

# -------------------------------------------------------------- 2. tools ----
setup_tools() {
  say "2/6  Tools (git, gh, uv, tmux, Claude Code)"
  if ! command -v brew >/dev/null 2>&1 && [ -x /opt/homebrew/bin/brew ]; then eval "$(/opt/homebrew/bin/brew shellenv)"; fi
  if ! command -v brew >/dev/null 2>&1; then
    note "Homebrew is missing: installing it (it asks for this Mac's password)"
    run /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    [ -x /opt/homebrew/bin/brew ] && eval "$(/opt/homebrew/bin/brew shellenv)"
  fi
  local tool
  for tool in git gh uv tmux jq; do
    command -v "$tool" >/dev/null 2>&1 || run brew install "$tool"
  done
  # libomp: the gradient-boosting libraries the models use load it
  brew list libomp >/dev/null 2>&1 || run brew install libomp
  if ! command -v claude >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/claude" ]; then
    note "installing Claude Code"
    if [ "$DRY_RUN" = "1" ]; then
      note "would run: curl -fsSL https://claude.ai/install.sh | bash"
    else
      curl -fsSL https://claude.ai/install.sh | bash
    fi
  fi
  note "tools are in place"
}

# ---------------------------------------------------------------- 3. repo ---
setup_repo() {
  say "3/6  The project, at the same path as on the mini"
  if ! gh auth status -h github.com >/dev/null 2>&1; then
    note "GitHub login (opens the browser; choose the account that owns the project)"
    run gh auth login -h github.com -p https -w
  fi
  run gh auth setup-git
  local name email
  if [ -z "$(git config --global user.email || true)" ]; then
    name="$(ssh mini 'git config --global user.name' 2>/dev/null || true)"
    email="$(ssh mini 'git config --global user.email' 2>/dev/null || true)"
    [ -n "$name" ] && run git config --global user.name "$name"
    [ -n "$email" ] && run git config --global user.email "$email"
  fi
  if [ ! -d "$LOCAL_REPO/.git" ]; then
    local origin
    origin="$(ssh mini "git -C $MINI_REPO remote get-url origin")"
    mkdir -p "$(dirname "$LOCAL_REPO")"
    run git clone "$origin" "$LOCAL_REPO"
  else
    note "already cloned at $LOCAL_REPO"
  fi
  [ "$DRY_RUN" = "1" ] && return
  cd "$LOCAL_REPO"
  [ -x .venv/bin/python ] || uv venv --quiet --python 3.13 .venv
  note "installing the Python packages (a few minutes the first time)"
  uv pip install --quiet --python .venv/bin/python -e ".[dev,ai]"
  note "environment ready: .venv/bin/python -m pytest tests/ -q"
}

# -------------------------------------------------------- 4. Claude setup ---
setup_claude() {
  say "4/6  Claude's setup, as on the mini"
  if [ "$DRY_RUN" = "1" ]; then
    note "would run: scripts/dev/mini.sh config"
  else
    bash "$LOCAL_REPO/scripts/dev/mini.sh" config
  fi
  if ! claude auth status --text >/dev/null 2>&1 && ! "$HOME/.local/bin/claude" auth status --text >/dev/null 2>&1; then
    note "Claude Code is not logged in on this Mac yet: run  claude  once and follow /login"
  fi
}

# --------------------------------------------------------- 5. follow main ---
setup_follow() {
  say "5/6  Keep this clone's main up to date (every 5 minutes)"
  local plist="$HOME/Library/LaunchAgents/$AGENT_LABEL.plist" log="$HOME/Library/Logs/seriea-follow-main.log"
  if [ "$DRY_RUN" = "1" ]; then
    note "would write $plist and load it"
    return
  fi
  mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
  cat >"$plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>$AGENT_LABEL</string>
	<key>ProgramArguments</key>
	<array>
		<string>/bin/bash</string>
		<string>$LOCAL_REPO/scripts/dev/follow_main.sh</string>
		<string>$LOCAL_REPO</string>
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>PATH</key>
		<string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
	</dict>
	<key>StartInterval</key>
	<integer>300</integer>
	<key>RunAtLoad</key>
	<true/>
	<key>StandardOutPath</key>
	<string>$log</string>
	<key>StandardErrorPath</key>
	<string>$log</string>
</dict>
</plist>
PLIST
  plutil -lint "$plist" >/dev/null
  launchctl bootout "gui/$(id -u)/$AGENT_LABEL" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$plist"
  note "loaded; what it did each time: $log"
}

# ------------------------------------------------------- 6. the mini command
setup_command() {
  say "6/6  The mini command"
  if [ "$DRY_RUN" = "1" ]; then
    note "would link ~/.local/bin/mini to scripts/dev/mini.sh"
    return
  fi
  mkdir -p "$HOME/.local/bin"
  ln -sf "$LOCAL_REPO/scripts/dev/mini.sh" "$HOME/.local/bin/mini"
  chmod +x "$LOCAL_REPO/scripts/dev/mini.sh" "$LOCAL_REPO/scripts/dev/follow_main.sh" 2>/dev/null || true
  case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *)
      # shellcheck disable=SC2016  # the literal $HOME is what belongs in the profile
      grep -qs 'HOME/.local/bin' "$HOME/.zshrc" || printf '\nexport PATH="$HOME/.local/bin:$PATH"\n' >>"$HOME/.zshrc"
      note "added ~/.local/bin to the PATH in ~/.zshrc (open a new terminal window)"
      ;;
  esac
}

setup_ssh
setup_tools
setup_repo
setup_claude
setup_follow
setup_command

say "Done."
cat <<EOF
   Work ON the mini, from here (the real data, the same Claude setup):
     mini            Claude Code on the mini, kept alive in tmux
     mini status     what is live there
     mini dash       the dashboard
   Or from any browser or the Claude phone app: claude.ai/code, session "SerieAI (Mac mini)".

   Work HERE, on this Mac's own copy ($LOCAL_REPO):
     cd $LOCAL_REPO && claude
   A change merged into main on GitHub reaches the mini by itself, after the
   mini has run the tests on it; this copy follows main every 5 minutes.
   mini data       copies the mini's data folder here (optional, ~400 MB)
EOF
