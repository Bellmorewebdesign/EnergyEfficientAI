# G.R.E.E.N. AI

**Guidelines for Required Energy Efficient and Equitable Networks: AI Integrated Policy in Healthcare**
A student team entry for the Medical Marvels competition.

Static site (HTML, CSS, JS; no build step) for GitHub Pages. The MediPredict prototype code lives in
[`medical-marvels-green-ai/`](medical-marvels-green-ai/).

## Pages

The project has two parts, plus the policy that ties them together.

| Page | What it is | Primary action |
|---|---|---|
| `index.html` | One sentence and one action for each part | Try MediPredict / Explore the cooling design |
| `demo.html` | **MediPredict Lab**: chat with a per-message run animation, reasoning modes, how to read the measurements, Results, Next experiments | Send |
| `cooling.html` | **Data Center Cooling**: interactive 3D scene of the proposed loop, cooling systems compared, research, trade-offs, Design questions | Select a part |
| `policy.html` | Five asks with evidence, petition, full proposal | Sign the petition |
| `routing.html`, `compression.html`, `servers.html` | Background research, linked from the Lab | |

`experiment.html`, `energy.html`, `water.html` and `petition.html` redirect to their new homes.

## MediPredict Lab

- Chat settings and the backend event format are in `js/demo-config.js`. To connect the RTX 3080, run the bridge
  in [`medical-marvels-green-ai/server/`](medical-marvels-green-ai/server/README.md) and set `endpoint`.
- Run details show only what the backend sends. GPU readings get a graph with "Idle, model loaded" and
  "Request began" markers when the backend sends `idle` and `telemetry` events. Readings are labeled
  "whole GPU" when `active_requests` is above 1.
- **Results:** when a test is complete, add it to `data/lab-results.json` (format in `js/lab-results.js`) with its
  date, model, sample size and measured outcome. It appears under Results and leaves Next experiments
  automatically if the question text matches.

## Data Center Cooling

The 3D scene (`js/cooling3d.js`, three.js r160 vendored in `js/vendor/three/`) is built in the browser.
Part text, label positions and the coolant path are in `js/cooling-config.js`. To use the team's Blender model
instead, export a `.glb`, set `model`, and list each part's mesh names. Without WebGL, the page shows a line drawing.

## Favicon

`favicon.svg` (a G drawn as one pipe with square bends), `favicon-32.png` and `apple-touch-icon.png` (180 × 180).

## Design rules

- Instrument Sans for all text; IBM Plex Mono only for measurements, chart axes and drawing labels.
- `#F7F7F2` background, `#171C19` text, `#165B46` for links and primary actions.
- Orange `#D2602A` = warm side of the cooling loop; blue `#2D6FA6` = cool side. Don't use them for anything else.
- One focal point and one primary action per screen. Thin rules, not cards.

## Needs team input

Sources for the content: the team research spreadsheet (Q1 to Q8 and "Ideas for Possible Solutions"),
the prototype notes in `medical-marvels-green-ai/`, and the 2027 Medical Marvels guidelines.
Please check:

1. **Policy name.** The spreadsheet proposes SAGE, SEAS, EFPP, HAFBPP and PDPPP. The site uses the
   project title (G.R.E.E.N.) and merges their contents into five asks and a ten-section proposal.
2. **EcoHealth.** The research questions mention EcoHealth. The site doesn't, because its role
   (the organization in the challenge prompt?) isn't clear from the notes.
3. **Cooling design facts.** Confirm the coolant and freeze protection, the fans, whether there's a reservoir, and
   how the pipes pass through the wall. No temperatures or power figures are claimed.
4. **Fine-tuning status.** The site says the team *plans* to fine-tune Qwen2.5-0.5B-Instruct on MedQuAD (v0.2 notes,
   branch `claude/nifty-galileo-lks016`, not merged). No real-model or GPU results exist yet.
5. **Spreadsheet numbers left out.** Some figures in the notes weren't used:
   - Andrew's "capping at 70% / 3/10s" note on power capping was ambiguous, so the site describes power
     capping without a number;
   - Q2 (indirect benefits such as telemedicine) has no page yet;
   - Q8 has no sources yet.
6. **Petition.** Front end only. Choose a back end before collecting real signatures.
7. **AI disclosure.** The footer says "AI assisted the creation of this site." The competition's AI rule
   applies to the written submission; keep the paper and poster text student-written.
