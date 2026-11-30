# G.R.E.E.N. AI

**Guidelines for Required Energy Efficient and Equitable Networks: AI Integrated Policy in Healthcare**
A student team entry for the Medical Marvels competition.

Static site (HTML, CSS, JS; no build step) for GitHub Pages. The MediPredict prototype code lives in
[`medical-marvels-green-ai/`](medical-marvels-green-ai/).

## Pages

The site follows one question through four places we cut energy, then turns it into policy.

| Page | Focal point | Primary action |
|---|---|---|
| `index.html` | "Where does the energy behind an AI answer go?" + four-station figure | Follow one question |
| `routing.html` | Answer budgets in our router | Next: Compression |
| `compression.html` | Memory at each precision + our first test | Next: Servers |
| `servers.html` | Busy vs idle vs asleep power + SMART system | Next: Cooling |
| `cooling.html` | Cooling assembly with tappable parts, water and heat reuse | Next: Policy |
| `policy.html` | Five asks with evidence → petition → full proposal | Sign the petition |
| `demo.html` | Chat with a per-message run animation | Send |
| `experiment.html` | Research question + three-strategy table | Open the model demo |

`energy.html`, `water.html` and `petition.html` redirect to their new homes.

## Adding the Blender artwork

See [`assets/README.md`](assets/README.md). In short: drop `assets/renders/hero.jpg` for the homepage,
then set `poster` and `model` in `js/cooling-config.js`. Until then, a line schematic fills the space.
The 3D viewer ([`<model-viewer>`](https://modelviewer.dev/) 3.5.0) only loads when a visitor taps
**Rotate in 3D**, so phones get the still image by default.

## Connecting the RTX 3080

The chat page (`demo.html`) animates each message's trip to the PC and back, one run per message,
and keeps chat history for follow-ups. Settings are in `js/demo-config.js`. To connect it, run the
bridge described in [`medical-marvels-green-ai/server/README.md`](medical-marvels-green-ai/server/README.md)
and set `endpoint`. Until then the page says the PC is offline and offers Retry.

`experiment.html` shows the research question and fills its table only from `data/experiment.json`
with `"measured": true` (format in `js/experiment.js`).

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
