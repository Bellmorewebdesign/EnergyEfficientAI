# G.R.E.E.N. AI

**Guidelines for Required Energy Efficient and Equitable Networks: AI Integrated Policy in Healthcare**
A student team entry for the Medical Marvels competition.

Static site (HTML, CSS, JS; no build step) for GitHub Pages. The MediPredict prototype code lives in
[`medical-marvels-green-ai/`](medical-marvels-green-ai/).

## Pages

| Page | What it is |
|---|---|
| `index.html` | Headline, intro with **Sign the petition**, the four methods (each with a visual and a button), a compact working demo |
| `compression.html`, `routing.html`, `servers.html`, `cooling.html` | The four methods, in that order, with a tab row to move between them |
| `demo.html` | **MediPredict Demo**: chat with the per-question animation, what we hosted, changed and measured, the two modes, how to read the numbers, verified Results, experiment setup |
| `petition.html` | Title, one sentence, the form (`#sign`), then the five steps and a link to the full policy |
| `policy.html` | Full policy with routes back to the petition |

The header on every page has Home, Methods (four links), MediPredict Demo, Policy and a **Sign the petition** button
that stays visible on phones. `experiment.html`, `energy.html` and `water.html` redirect.

Page sources live outside the repo in a small build script; the HTML in this folder is the published output.

## MediPredict Demo

- Settings and the backend event format: `js/demo-config.js`. Set `endpoint` to connect the remote PC.
  Until then the chat says "MediPredict AI demo is offline." and offers Retry.
- Each question: bubble to the connection gate (opens green when the server answers), Direct or Thinking path
  (whichever the backend reports; both lead to the same GPU), GPU working with readings if sent, reply back.
  Under each answer: a compact result such as `Direct mode · 2.4 s · 0.120 Wh GPU energy`.
- Set `fineTuned: true` only after a fine-tuning run is verified; the demo then mentions it.
- Verified results go in `data/lab-results.json` (format in `js/lab-results.js`) and appear under Results.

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
