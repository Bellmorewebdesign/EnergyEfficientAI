# MediPredict-AI bridge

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
