#!/usr/bin/env bash
# List the chats the bot has seen, to find TELEGRAM_CHAT_ID. Reads TELEGRAM_BOT_TOKEN from .env.
# Add the bot to the group and send any message there first. The token is not printed.
set -euo pipefail
set -a; . ./.env; set +a
[ -n "${TELEGRAM_BOT_TOKEN:-}" ] || { echo "TELEGRAM_BOT_TOKEN is not set in .env"; exit 1; }
curl -fsS "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/getUpdates" | python3 -c '
import json, sys
seen = {}
for u in json.load(sys.stdin).get("result", []):
    chat = (u.get("message") or u.get("my_chat_member") or u.get("channel_post") or {}).get("chat")
    if chat:
        seen[chat["id"]] = chat.get("title") or chat.get("username") or chat.get("first_name", "")
if not seen:
    print("No chat yet: add the bot to the group, send a message there, then run this again.")
for cid, name in seen.items():
    print(f"TELEGRAM_CHAT_ID={cid}    # {name}")
'
