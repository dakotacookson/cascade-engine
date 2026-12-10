#!/bin/bash
# Sync the cascade-engine repo: GitHub <-> aibox1 <-> aibox3.
# aibox1 is the relay: it pulls staging from GitHub, pushes it to GitHub and to aibox3.
# aibox3's repo accepts pushes into its checked-out branch (receive.denyCurrentBranch=updateInstead),
# which refuses if aibox3 has uncommitted changes, so nothing there is overwritten.
# usage: cascade/tools/sync.sh [branch]     (default: staging)
set -euo pipefail
BR="${1:-staging}"
cd "$(git rev-parse --show-toplevel)"
echo "== fetch $BR from GitHub and aibox3"
git fetch -q origin "$BR" || true
git fetch -q aibox3 "$BR" || true
for r in origin aibox3; do
  if git rev-parse -q --verify "$r/$BR" >/dev/null && ! git merge-base --is-ancestor "$r/$BR" "$BR"; then
    echo "!! $r/$BR has commits that local $BR lacks; merging (fast-forward only)"
    git merge --ff-only "$r/$BR"
  fi
done
echo "== push $BR to GitHub and aibox3"
git push -q origin "$BR"
git push -q aibox3 "$BR"
echo "== now at: $(git log -1 --oneline "$BR")"
ssh -o BatchMode=yes ${BOX2:?set BOX2 to the second machine} "cd ~/cascade-engine && echo \"aibox3: \$(git log -1 --oneline $BR) (checked out: \$(git branch --show-current))\""
