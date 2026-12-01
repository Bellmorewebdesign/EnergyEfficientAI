# MediPredict-AI demo servers

Connects the website's chat page to Ollama on the RTX 3080 PC, and reports each step so the
page can animate only what really happened.

## What each setup can confirm

| Event on the chat page | Plain Ollama (`protocol: "ollama"`) | This bridge (`protocol: "medipredict"`) |
|---|---|---|
| Request received | Yes (HTTP response) | Yes |
| Waiting for the GPU | No | Yes (one answer at a time by default) |
| Route and why | Model name only | Model, mode, options and a reason |
| GPU working | First words arrive | First words arrive |
| GPU temperature and watts | No | Yes, from `nvidia-smi` |
| GPU energy (Wh) | No | Estimated from power samples |
| Finished, tokens, time | Yes | Yes |

Whatever isn't confirmed is labeled as an illustration on the page and in "View run details".

## Run it

1. Start Ollama and pull the model: `ollama pull qwen2.5:7b`
2. Start the bridge (Python 3.10+, no extra packages):

   ```bash
   python server/bridge.py --origin https://bellmorewebdesign.github.io
   ```

3. Expose `http://127.0.0.1:8787` over HTTPS, for example with a Cloudflare Tunnel:

   ```bash
   cloudflared tunnel --url http://127.0.0.1:8787
   ```

4. In `js/demo-config.js`, set `endpoint` to the tunnel URL plus `/api/chat`, and keep
   `protocol: "medipredict"`.

Keep Ollama itself bound to `127.0.0.1`. The bridge only accepts `POST /api/chat` from the
allowed origin, fixes the model, caps message length and history, and doesn't log questions.

## Adding the quick / thinking routes

Edit `choose_route()` in `bridge.py`. Return `options: ["quick", "thinking"]`, the chosen
`mode`, the `model` for that mode and a one-sentence `reason`. The page then draws the fork
and highlights the chosen path. Note that `qwen2.5:7b` has no built-in thinking mode, so the
thinking path needs either a reasoning model or a different prompt.

## Test locally without a GPU

A fake Ollama and a fake `nvidia-smi` were used to test the bridge and page. Start the page
with `python -m http.server 8765`, run the bridge with `--origin http://localhost:8765`, and
point `endpoint` at `http://127.0.0.1:8787/api/chat`.

## Two machines: always-on gateway + AI server that can sleep

```
visitor ──HTTPS──▶ Cloudflare Tunnel ──▶ gateway.py (always-on box) ──home network──▶ bridge.py (Capo-Bot) ──▶ Ollama
```

The gateway never sleeps, so a question can arrive while Capo-Bot is asleep. The gateway sends one
wake request (Wake-on-LAN), holds every waiting question, streams each visitor their own status
(`asleep` → `waking` → `ready`), then passes each question on. If Capo-Bot was put to sleep on
purpose, it shows as **Server asleep**. If it simply stops answering, it shows as
**Server unavailable** and the gateway doesn't try to wake it, because the AI service may have crashed.

### On Capo-Bot (AI server)

1. Turn on Wake-on-LAN in the BIOS and in the network adapter settings, and note the adapter's MAC address.
2. Run the bridge on the home network with a shared key:

   ```bash
   python server/bridge.py --host 0.0.0.0 --gateway-key SHARED_SECRET
   ```

   Every request now needs the key, so only the gateway can use it. While training, create a lock
   file and pass it with `--training-lock`, so sleep is refused. On Linux, a running
   `scripts/train.py` is also detected.

### On the always-on box (gateway)

```bash
python server/gateway.py --bridge http://CAPO-BOT-IP:8787 --gateway-key SHARED_SECRET --mac AA:BB:CC:DD:EE:FF --presenter-token PRESENTER_SECRET
```

Point the Cloudflare Tunnel at `http://127.0.0.1:8788` (not at the bridge). In `js/demo-config.js`,
set `endpoint` to `https://<tunnel host>/api/chat`.
If Wake-on-LAN isn't possible, `--wake-cmd` runs any command instead (for example, a smart-plug script).

### Presenter: putting Capo-Bot to sleep

Visitors can only wake the server, by asking a question. Only the presenter can put it to sleep, and
the bridge refuses unless training, active answers and the queue are all idle:

```bash
curl -X POST -H "Authorization: Bearer PRESENTER_SECRET" http://127.0.0.1:8788/api/presenter/sleep
```

The reply is `{"ok": true, "state": "asleep"}`, or `{"ok": false, "busy": ["active"]}` if something is
still running. The gateway remembers the deliberate sleep in `gateway-state.json`, so it survives restarts.

Sleeping uses `systemctl suspend` on Linux, `SetSuspendState` on Windows and `pmset sleepnow` on macOS.
Override it with `--sleep-cmd` on the bridge.
