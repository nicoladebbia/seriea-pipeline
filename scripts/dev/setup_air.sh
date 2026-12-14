#!/usr/bin/env bash
# One-time setup of a second Mac (the MacBook Air) for this project.
#
# Run it ON the second Mac, with Tailscale on, from any folder. <user> is the
# account name on the MINI (this Mac's own account may be called something else):
#
#   MINI_USER=<user> bash <(ssh <user>@<the mini's Tailscale name or address> 'cat dev/seriea-pipeline/scripts/dev/setup_air.sh')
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
# DRY_RUN=1 only says what each step would do: nothing is created, written,
# installed or asked of the mini.
#
# bash 3.2 (the one macOS ships): no associative arrays, no mapfile.
set -euo pipefail

MINI_NAME="${MINI_NAME:-nicolas-mac-mini}" # the mini's Tailscale machine name
MINI_USER_GIVEN="${MINI_USER:+yes}"        # was the account name on the mini said, or guessed?
MINI_USER="${MINI_USER:-${USER:-$(id -un)}}"
MINI_REPO="${MINI_REPO:-dev/seriea-pipeline}" # relative to the mini's home
LOCAL_REPO="${LOCAL_REPO:-$HOME/dev/seriea-pipeline}"
AGENT_LABEL="com.seriea-air.follow-main"
DRY_RUN="${DRY_RUN:-0}"
BOOTOUT_POLLS=60 # 60 polls of half a second: launchd SIGKILLs a job that ignores SIGTERM after 20s
BOOTSTRAP_ATTEMPTS=3

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
note() { printf '   %s\n' "$*"; }
die() {
  printf '\n\033[31mStopped: %s\033[0m\n' "$*" >&2
  exit 1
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

has_mini_entry() {
  grep -qE '^Host[[:space:]]+([^#]*[[:space:]])?mini([[:space:]]|$)' "$HOME/.ssh/config" 2>/dev/null
}

cannot_log_in() { # why
  die "could not log in to the mini as '$MINI_USER' ($1). If your account there has another name, run again with MINI_USER=<name>."
}

setup_ssh() {
  say "1/6  SSH to the Mac mini"
  if [ "$DRY_RUN" = "1" ]; then
    if has_mini_entry; then
      note "would check that 'ssh mini' works (there is a 'Host mini' entry in ~/.ssh/config)"
    else
      note "would look for the mini ($MINI_NAME) and log in as '$MINI_USER'"
      note "would make an SSH key if this Mac has none, and install it on the mini (asks the mini's password once)"
      note "would add 'Host mini' to ~/.ssh/config"
    fi
    return
  fi
  if has_mini_entry && ssh -o BatchMode=yes -o ConnectTimeout=8 mini true 2>/dev/null; then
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
    # No key of this Mac gets in. If the account name was only guessed (this Mac's own), the mini may
    # have no such account: a password asked for it would fail with ssh's own words. Say what to do.
    if [ -z "$MINI_USER_GIVEN" ]; then
      die "could not log in to the mini as '$MINI_USER': if your account there has another name, run again with MINI_USER=<name>. (No key of this Mac is accepted there yet and MINI_USER was not given, so this Mac's own account name was tried; no password was asked for. If '$MINI_USER' is right, run again with MINI_USER=$MINI_USER to install this Mac's key.)"
    fi
    key="$HOME/.ssh/id_ed25519"
    [ -f "$key" ] || ssh-keygen -q -t ed25519 -N "" -C "$(scutil --get LocalHostName 2>/dev/null || hostname)->mac-mini" -f "$key"
    note "Type the MINI's login password once, to let this Mac in:"
    ssh-copy-id -i "$key.pub" -o StrictHostKeyChecking=accept-new "$MINI_USER@$addr" || cannot_log_in "ssh-copy-id was refused"
  fi
  if ! has_mini_entry; then
    {
      printf '\n# The Mac mini that runs seriea-pipeline (added by scripts/dev/setup_air.sh)\n'
      printf 'Host mini\n    HostName %s\n    User %s\n' "$addr" "$MINI_USER"
      [ -n "$key" ] && printf '    IdentityFile %s\n    IdentitiesOnly yes\n' "$key"
      printf '    ServerAliveInterval 30\n    ServerAliveCountMax 6\n'
    } >>"$HOME/.ssh/config"
    chmod 600 "$HOME/.ssh/config"
  fi
  ssh -o BatchMode=yes -o ConnectTimeout=8 mini true || cannot_log_in "'ssh mini' still fails after the key was installed; see ~/.ssh/config"
  ssh mini "test -d $MINI_REPO/.git" || die "the mini has no project at ~/$MINI_REPO"
  note "ssh mini works"
}

# -------------------------------------------------------------- 2. tools ----
setup_tools() {
  say "2/6  Tools (git, gh, uv, tmux, Claude Code)"
  local tool
  if [ "$DRY_RUN" = "1" ]; then
    command -v brew >/dev/null 2>&1 || [ -x /opt/homebrew/bin/brew ] || note "would install Homebrew (it asks for this Mac's password)"
    for tool in git gh uv tmux jq; do
      command -v "$tool" >/dev/null 2>&1 || note "would run: brew install $tool"
    done
    note "would run: brew install libomp (if it is missing)"
    if ! command -v claude >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/claude" ]; then
      note "would run: curl -fsSL https://claude.ai/install.sh | bash"
    fi
    return
  fi
  if ! command -v brew >/dev/null 2>&1 && [ -x /opt/homebrew/bin/brew ]; then eval "$(/opt/homebrew/bin/brew shellenv)"; fi
  if ! command -v brew >/dev/null 2>&1; then
    note "Homebrew is missing: installing it (it asks for this Mac's password)"
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    [ -x /opt/homebrew/bin/brew ] && eval "$(/opt/homebrew/bin/brew shellenv)"
  fi
  for tool in git gh uv tmux jq; do
    command -v "$tool" >/dev/null 2>&1 || brew install "$tool"
  done
  # libomp: the gradient-boosting libraries the models use load it
  brew list libomp >/dev/null 2>&1 || brew install libomp
  if ! command -v claude >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/claude" ]; then
    note "installing Claude Code"
    curl -fsSL https://claude.ai/install.sh | bash
  fi
  note "tools are in place"
}

# ---------------------------------------------------------------- 3. repo ---
setup_repo() {
  say "3/6  The project, at the same path as on the mini"
  if [ "$DRY_RUN" = "1" ]; then
    note "would check the GitHub login (gh auth status) and log in through the browser if needed"
    note "would take git's user.name and user.email from the mini if this Mac has none"
    if [ -d "$LOCAL_REPO/.git" ]; then
      note "already cloned at $LOCAL_REPO"
    else
      note "would ask the mini for the project's GitHub address and clone it to $LOCAL_REPO"
    fi
    note "would make the Python environment in $LOCAL_REPO/.venv with uv and install the packages"
    return
  fi
  if ! gh auth status -h github.com >/dev/null 2>&1; then
    note "GitHub login (opens the browser; choose the account that owns the project)"
    gh auth login -h github.com -p https -w
  fi
  gh auth setup-git
  local name email
  if [ -z "$(git config --global user.email || true)" ]; then
    name="$(ssh mini 'git config --global user.name' 2>/dev/null || true)"
    email="$(ssh mini 'git config --global user.email' 2>/dev/null || true)"
    [ -n "$name" ] && git config --global user.name "$name"
    [ -n "$email" ] && git config --global user.email "$email"
  fi
  if [ ! -d "$LOCAL_REPO/.git" ]; then
    local origin
    origin="$(ssh mini "git -C $MINI_REPO remote get-url origin")" ||
      die "could not ask the mini for the project's GitHub address ('git -C $MINI_REPO remote get-url origin' failed there). Is the project at ~/$MINI_REPO on the mini, and does it have a remote called origin?"
    [ -n "$origin" ] || die "the project on the mini ($MINI_REPO) has no remote called origin to clone from"
    mkdir -p "$(dirname "$LOCAL_REPO")"
    git clone "$origin" "$LOCAL_REPO"
  else
    note "already cloned at $LOCAL_REPO"
  fi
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
    note "would run: scripts/dev/mini.sh config (copies the rules, agents, hooks, skills and project notes; a file that differs here is kept beside the new one)"
    note "would say whether Claude Code is logged in on this Mac"
    return
  fi
  bash "$LOCAL_REPO/scripts/dev/mini.sh" config
  if ! claude auth status --text >/dev/null 2>&1 && ! "$HOME/.local/bin/claude" auth status --text >/dev/null 2>&1; then
    note "Claude Code is not logged in on this Mac yet: run  claude  once and follow /login"
  fi
}

# --------------------------------------------------------- 5. follow main ---
# launchd returns from `bootout` before the job is gone, and a `bootstrap` right
# after it fails with "Bootstrap failed: 5: Input/output error" (the project's
# own installer, scripts/utils/install_launchd.py, waits and retries too).
wait_until_unloaded() { # launchd target
  local polls=0
  while launchctl print "$1" >/dev/null 2>&1; do
    polls=$((polls + 1))
    [ "$polls" -lt "$BOOTOUT_POLLS" ] || return 1
    sleep 0.5
  done
}

setup_follow() {
  say "5/6  Keep this clone's main up to date (every 5 minutes)"
  local uid target plist log
  uid="$(id -u)"
  target="gui/$uid/$AGENT_LABEL"
  plist="$HOME/Library/LaunchAgents/$AGENT_LABEL.plist"
  log="$HOME/Library/Logs/seriea-follow-main.log"
  if [ "$DRY_RUN" = "1" ]; then
    note "would unload an earlier copy of $AGENT_LABEL, write $plist and load it"
    return
  fi
  mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
  # Unload an earlier copy FIRST and wait until launchd has let go of it: a new
  # file written next to a still-loaded old definition is not a finished install.
  launchctl bootout "$target" 2>/dev/null || true
  wait_until_unloaded "$target" ||
    die "launchd still holds $AGENT_LABEL 30 seconds after unloading it, so nothing was written. Run  launchctl bootout $target  and run this again."
  cat >"$plist.new" <<PLIST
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
  chmod 644 "$plist.new" # launchd refuses a group- or world-writable plist
  plutil -lint "$plist.new" >/dev/null || die "the plist written for $AGENT_LABEL does not lint ($plist.new)"
  mv "$plist.new" "$plist"
  launchctl enable "$target" 2>/dev/null || true # a job once disabled would refuse to load
  local attempt=1 complaint
  until complaint="$(launchctl bootstrap "gui/$uid" "$plist" 2>&1)"; do
    [ "$attempt" -lt "$BOOTSTRAP_ATTEMPTS" ] ||
      die "launchd would not load $AGENT_LABEL: ${complaint:-no message}. The file is written; once launchd lets go (logging out and in clears it) run  launchctl bootstrap gui/$uid $plist"
    attempt=$((attempt + 1))
    sleep 1
  done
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

main() {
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
}

# Run it, unless it was only sourced (the tests call the steps one by one).
# Process substitution (the line at the top), `bash setup_air.sh` and a pipe into bash all run it.
if [ "${BASH_SOURCE[0]:-$0}" = "$0" ]; then main "$@"; fi
