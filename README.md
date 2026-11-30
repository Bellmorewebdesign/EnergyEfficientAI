# G.R.E.E.N. AI

**Guidelines for Required Energy Efficient and Equitable Networks: AI Integrated Policy in Healthcare**
A student team entry for the Medical Marvels competition.

Static site (HTML, CSS, JS; no build step) for GitHub Pages. The MediPredict prototype code lives in
[`medical-marvels-green-ai/`](medical-marvels-green-ai/).

## Pages

| Page | Focal point | Primary action |
|---|---|---|
| `index.html` | "Where does the heat from an AI prediction go?" + Fig. 1 | Explore the cooling loop |
| `cooling.html` | Cooling assembly with tappable cold plate, pump, outdoor radiator | Tap a part |
| `demo.html` | One question box | Ask |
| `energy.html` | Chart of our v0.1 (estimated) results | Explore the cooling loop |
| `water.html` | Evaporative vs closed-loop cooling | Read the policy proposal |
| `policy.html` | Four asks with evidence → petition → full proposal | Sign the petition |
| `petition.html` | Redirects to `policy.html#petition` | |

## Adding the Blender artwork

See [`assets/README.md`](assets/README.md). In short: drop `assets/renders/hero.jpg` for the homepage,
then set `poster` and `model` in `js/cooling-config.js`. Until then, a line schematic fills the space.
The 3D viewer ([`<model-viewer>`](https://modelviewer.dev/) 3.5.0) only loads when a visitor taps
**Rotate in 3D**, so phones get the still image by default.

## Connecting the RTX 3080

Set `endpoint` in `js/demo-config.js`. The file documents the request and response shape, including
the telemetry fields shown under **What did this run use?** To show a recorded example while the
model is offline, copy `data/recorded-run.example.json` to `data/recorded-run.json` and fill it only
with values from a real logged run.

## Design rules

- Instrument Sans for all text; IBM Plex Mono only for measurements, chart axes and drawing labels.
- `#F7F7F2` background, `#171C19` text, `#165B46` for links and primary actions.
- Orange `#D2602A` = warm side of the cooling loop; blue `#2D6FA6` = cool side. Don't use them for anything else.
- One focal point and one primary action per screen. Thin rules, not cards.

## Needs team input

The competition guidelines and team research notes were not in this repo or the connected Google
Drive, so the site was rewritten from the software team's notes (`medical-marvels-green-ai/`) and
public sources only. Please check:

1. **Competition requirements.** Confirm the site meets the official Medical Marvels rules (required
   sections, word limits, disclosures, team or school attribution). None were available to check against.
2. **Cooling design facts.** The site describes the loop in general terms only: cold plate, pump,
   outdoor radiator, with fans used "only when needed". Confirm the following:
   - the coolant type and freeze protection;
   - whether there are fans, and how many;
   - whether the loop has a reservoir;
   - how the pipes pass through the wall.

   No temperatures or power figures are claimed.
3. **Waste heat to electricity.** Shown as "under evaluation". Tell us if your research supports including it.
4. **Fine-tuning status.** The site says we *plan* to fine-tune Qwen2.5-0.5B-Instruct on MedQuAD. That
   matches the v0.2 notes on branch `claude/nifty-galileo-lks016`, which are not yet merged. No real-model
   or GPU results exist yet.
5. **Routing description.** It is taken from the v0.1/v0.2 READMEs:
   - complexity tiers of 64/160/288 tokens;
   - a conservative budget of 352 tokens for high-risk or uncertain questions;
   - verification, retry and fallback.

   Update the demo page if the software team changes it.
6. **Water claim.** "Normal operation uses no water" is a design goal and still needs testing.
7. **Petition.** Front end only. Choose a back end before collecting real signatures.
