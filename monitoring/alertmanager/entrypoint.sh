#!/bin/sh
# Render the config from the environment, then start Alertmanager.
# The bot token is written to a file inside the container and never printed.
set -eu
if [ -n "${TELEGRAM_BOT_TOKEN:-}" ] && [ -n "${TELEGRAM_CHAT_ID:-}" ]; then
  receiver=telegram
  chat_id=$TELEGRAM_CHAT_ID
  echo "alerts go to Telegram chat $chat_id"
else
  receiver=none
  chat_id=1 # placeholder: the telegram receiver is not used
  echo "TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is not set: alerts are shown at :9093 only"
fi
umask 077
printf '%s' "${TELEGRAM_BOT_TOKEN:-}" > /tmp/telegram_bot_token
sed -e "s/__RECEIVER__/$receiver/" -e "s/__CHAT_ID__/$chat_id/" \
  /etc/alertmanager/alertmanager.yml > /tmp/alertmanager.yml
exec /bin/alertmanager --config.file=/tmp/alertmanager.yml --storage.path=/alertmanager \
  --cluster.listen-address= \
  --web.external-url="${ALERTMANAGER_URL:-http://localhost:9093}"
