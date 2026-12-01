# MediPredict demo servers: Atlas and Capo-Bot

```
visitor ──HTTPS──▶ Cloudflare Tunnel ──▶ Atlas: gateway.py :8788 ──home network──▶ Capo-Bot: bridge.py :8787 ──▶ Ollama :11434
                                         (always on, also serves the site)          (can sleep)
```

- **Atlas** (always on) runs `gateway.py`. It is the only thing the tunnel exposes. It:
  - answers status checks;
  - wakes Capo-Bot with one Wake-on-LAN packet for everyone waiting, and holds each question;
  - suspends Capo-Bot after 30 minutes with no answers;
  - logs timings;
  - can serve the website, petition included, which keeps working while Capo-Bot sleeps.
- **Capo-Bot** (the AI server) runs `bridge.py` in front of Ollama. It:
  - adds `keep_alive` to every request;
  - reports when the model has to load;
  - suspends only when training, answers and the queue are all idle.

## Defaults you can change

| Setting | Default | Where | What it does |
|---|---|---|---|
| `--keep-alive` | `5m` | Capo-Bot bridge | How long Ollama keeps the model in GPU memory after each answer. |
| `--idle-suspend` | `30m` | Atlas gateway | Suspend Capo-Bot after this long with no answers. Counted from when the last answer finished. `0` turns it off. |
| `--model` | `qwen3:8b` | Capo-Bot bridge | The Ollama model that answers. Switch it to the fine-tuned model once it's exported to Ollama. |
| `--modes` | `route` | Capo-Bot bridge | `route`: the v0.3 router (`configs/router_rule.json`) picks Direct (`think=false`) or Thinking (`think=true`) per question. `direct` or `thinking` forces one mode; `none` is for models without a thinking switch, such as `qwen2.5:7b`. |

Status checks, health checks and page views don't reset either timer. Only a finished answer (or a fresh wake) restarts the idle count.

## What happens in each state

| Capo-Bot is… | A question… |
|---|---|
| Awake, model in memory | is forwarded right away and the first word streams back immediately. |
| Awake, model unloaded (`keep_alive` ran out) | is forwarded right away. The bridge sends a `loading` event, Ollama loads the model, and then the words stream. |
| Asleep (put to sleep by the timer or the presenter) | makes Atlas send **one** wake packet for every waiting visitor. Each question is held and forwarded once the AI service reports ready. |
| Going to sleep | is held if the suspend was already sent. Atlas waits until Capo-Bot is down, then wakes it and forwards the question once. If the suspend hadn't been sent yet, it is called off and the question is answered right away. |
| Not answering, and nobody put it to sleep | gets "Server unavailable", and Atlas doesn't try to wake it (it may have crashed). |

## Setup commands

Both machines are assumed to run Linux with the repo cloned to `~/EnergyEfficientAI`. Replace the
CAPITALIZED values.

### 0. Make two secrets (on any machine, once)

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

Run it twice. Use the first as `GATEWAY_KEY` (shared by Atlas and Capo-Bot) and the second as `PRESENTER_TOKEN`.

### 1. Capo-Bot (AI server)

**Check that S3 suspend is available.** The output should show `[deep]`:

```bash
cat /sys/power/mem_sleep
```

If it shows `[s2idle]` instead, add `mem_sleep_default=deep` to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, then:

```bash
sudo update-grub && sudo reboot
```

**Turn on Wake-on-LAN** (also enable it in the BIOS). Find the wired interface name and its MAC address:

```bash
ip -br link
```

```bash
sudo nmcli connection modify "$(nmcli -g GENERAL.CONNECTION device show ETH_INTERFACE)" 802-3-ethernet.wake-on-lan magic
```

```bash
sudo ethtool ETH_INTERFACE | grep Wake-on
```

The last command should print `Wake-on: g`.

**Let the bridge suspend the PC without a password:**

```bash
echo "$USER ALL=(root) NOPASSWD: /usr/bin/systemctl suspend" | sudo tee /etc/sudoers.d/medipredict-suspend
```

**Pull the model and check Ollama only listens locally** (`OLLAMA_HOST` should be unset or `127.0.0.1`):

```bash
ollama pull qwen3:8b
```

**Allow only Atlas to reach the bridge:**

```bash
sudo ufw allow from ATLAS_IP to any port 8787 proto tcp
```

**Run the bridge as a service.** It restarts on boot and keeps running through suspend:

```bash
sudo tee /etc/systemd/system/medipredict-bridge.service >/dev/null <<EOF
[Unit]
Description=MediPredict bridge
After=network-online.target ollama.service
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=/home/$USER/EnergyEfficientAI/medical-marvels-green-ai
Environment=MEDIPREDICT_GATEWAY_KEY=GATEWAY_KEY
ExecStart=/usr/bin/python3 server/bridge.py --host 0.0.0.0 --model qwen3:8b --modes route --keep-alive 5m --training-lock /home/$USER/EnergyEfficientAI/TRAINING --sleep-cmd "sudo -n systemctl suspend"
Restart=always

[Install]
WantedBy=multi-user.target
EOF
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now medipredict-bridge
```

**While training runs**, create the lock file so the PC is never suspended mid-run. A running
`scripts/train.py` is also detected on its own:

```bash
touch ~/EnergyEfficientAI/TRAINING
```

```bash
rm ~/EnergyEfficientAI/TRAINING
```

The first command goes before training starts, the second after it finishes.

**Switching to the fine-tuned model** once it's in Ollama (for example as `medipredict-ft`):

```bash
sudo sed -i 's/--model [^ ]*/--model medipredict-ft/' /etc/systemd/system/medipredict-bridge.service
```

```bash
sudo systemctl daemon-reload && sudo systemctl restart medipredict-bridge
```

### 2. Atlas (always-on gateway)

**Check that Atlas reaches the bridge.** It should print JSON with `"ready": true`:

```bash
curl -s -H "X-Gateway-Key: GATEWAY_KEY" http://CAPO_BOT_IP:8787/api/health
```

**Run the gateway as a service:**

```bash
sudo tee /etc/systemd/system/medipredict-gateway.service >/dev/null <<EOF
[Unit]
Description=MediPredict gateway
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=/home/$USER/EnergyEfficientAI/medical-marvels-green-ai
Environment=MEDIPREDICT_GATEWAY_KEY=GATEWAY_KEY
Environment=MEDIPREDICT_PRESENTER_TOKEN=PRESENTER_TOKEN
ExecStart=/usr/bin/python3 server/gateway.py --bridge http://CAPO_BOT_IP:8787 --mac CAPO_BOT_MAC --idle-suspend 30m --site-dir /home/$USER/EnergyEfficientAI --origin https://bellmorewebdesign.github.io --origin https://energyefficientai.org --origin https://DEMO_HOST
Restart=always

[Install]
WantedBy=multi-user.target
EOF
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now medipredict-gateway
```

**Point your existing Cloudflare Tunnel at the gateway.** In `/etc/cloudflared/config.yml`, the ingress rule for the
demo hostname should be:

```yaml
ingress:
  - hostname: DEMO_HOST
    service: http://127.0.0.1:8788
  - service: http_status:404
```

```bash
sudo systemctl restart cloudflared
```

**Check it from outside.** It should print `{"state": "ready"}`:

```bash
curl -s https://DEMO_HOST/api/status
```

**Live readings.** `GET /api/telemetry` returns Capo-Bot's GPU temperature, GPU power, GPU use, VRAM, whether the model is loaded and whether training is running. Atlas asks Capo-Bot only when it's awake. It never wakes it and never resets the idle timer, so it's safe for dashboards and Home Assistant. During an answer, the chat stream also carries a `telemetry` line every second, from the moment the question is routed, including model loading and thinking.

```bash
curl -s https://DEMO_HOST/api/telemetry
```

### 3. Website

In `js/demo-config.js`, set `endpoint: "https://DEMO_HOST/api/chat"`. Atlas also serves the same site at
`https://DEMO_HOST/`, including `petition.html`.

## Petition and signature portal (Atlas)

Signatures are stored in SQLite on Atlas (`--petition-db`): name, email (one signature per email),
role, consent, time, and the signer's IP address, country (from Cloudflare) and browser. There is
no per-IP signing limit, because a whole school or hospital can share one IP; a form-wide flood
guard (300 per 10 minutes) and the hidden spam-trap field stay on.

The team views them in the signature portal (`server/admin_portal.py`):

    https://DEMO_HOST/<MEDIPREDICT_ADMIN_PATH>/login

- **Sign in** with `MEDIPREDICT_ADMIN_USER` (default `admin`) and `MEDIPREDICT_ADMIN_PASSWORD`.
  Without a password the portal is off (404).
- **See** every signature with all details, totals, signatures by role, search and sorting.
- **Download CSV** with every field. Cells that start with `=`, `+`, `-` or `@` are prefixed so
  spreadsheets don't run them as formulas.
- **Delete** test or spam signatures (asks first; logged).
- **Security:** a secret path that nothing links to, with `noindex` on every page and nothing in
  robots.txt. Five wrong passwords from one IP lock that IP out for 15 minutes, 30 from all IPs
  together pause logins for 15 minutes, and every failure waits a second. Sessions use an
  HttpOnly, Secure, SameSite=Strict cookie, end after 30 idle minutes or 8 hours, and live only
  in memory. Every POST must be same-origin and carry a CSRF token, under a strict CSP. Logins,
  failures, exports and deletions go to the gateway log.

## Presenter controls (test all three states without waiting 30 minutes)

Run these on Atlas.

**Asleep:** refused while anything is running:

```bash
curl -s -X POST -H "Authorization: Bearer PRESENTER_TOKEN" http://127.0.0.1:8788/api/presenter/sleep
```

**Awake, model loaded:** wakes Capo-Bot; ask one question afterwards to load the model:

```bash
curl -s -X POST -H "Authorization: Bearer PRESENTER_TOKEN" http://127.0.0.1:8788/api/presenter/wake
```

**Awake, model unloaded:** run this on Capo-Bot to unload the model now instead of waiting for `keep_alive`:

```bash
curl -s http://127.0.0.1:11434/api/generate -d '{"model": "qwen3:8b", "keep_alive": 0}'
```

**Current state:**

```bash
curl -s http://127.0.0.1:8788/api/status
```

## Logs

Atlas writes one JSON line per question to `gateway-requests.jsonl`. Question text is never logged.

```json
{"event": "question", "id": 7, "received_at": "2026-12-01T19:04:11.208-05:00", "start_state": "asleep",
 "wake_packet_at": "2026-12-01T19:04:11.210-05:00", "forwarded_s": 14.2, "first_token_s": 17.9,
 "model": "qwen2.5:7b", "mode": "standard", "model_loaded": false, "outcome": "answered", "total_s": 23.4}
```

| Field | Meaning |
|---|---|
| `start_state` | `ready`, `asleep`, `waking`, `suspending` or `unavailable` when the question arrived |
| `received_at` | when Atlas received the question |
| `wake_packet_at` | when the wake packet went out, if the question needed a wake |
| `forwarded_s` | seconds until the AI service accepted the question |
| `first_token_s` | seconds from arrival to the first word |
| `model_loaded` | whether the model was already in GPU memory |

Suspends, wakes and skipped idle suspends are logged too (`suspend`, `asleep`, `wake_packet`, `ready`,
`idle_suspend_skipped`, `suspend_cancelled`). To follow the log live:

```bash
tail -f ~/EnergyEfficientAI/medical-marvels-green-ai/gateway-requests.jsonl
```

## What each setup can confirm on the demo page

| Event on the page | Plain Ollama | Atlas + bridge |
|---|---|---|
| Server asleep / waking / ready | No | Yes |
| Request received, waiting for server | No | Yes |
| Mode and why | Model name only | Yes |
| Model loading | No | Yes |
| GPU temperature and power | No | Yes (`nvidia-smi`) |
| GPU energy (Wh) | No | Estimated from power samples |
