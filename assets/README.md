# Artwork drop-in

| File | Used on | Notes |
|---|---|---|
| `renders/hero.jpg` | Home, Fig. 1 | 16:9, at least 2400×1350. Appears automatically once the file exists. |
| `renders/cooling-poster.jpg` | Cooling loop page | 12:7, e.g. 2400×1400, same camera as the 3D start view. Set `poster` in `js/cooling-config.js`. |
| `models/cooling-loop.glb` | Cooling loop page | Export from Blender as glTF Binary (.glb). Aim for under ~15 MB (apply Draco compression if needed). Set `model` in `js/cooling-config.js`. |

Until these exist the site shows the line schematic, so the layout never breaks.

After adding the render, move the three part labels in `js/cooling-config.js` (`still: {x, y}` in %)
so they sit on the cold plate, pump and radiator in your image. After adding the .glb, set each
part's `model.position` and `model.normal` so the 3D labels sit on the right parts.
