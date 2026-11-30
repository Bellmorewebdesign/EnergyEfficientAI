/* Cooling page settings. Edit this file when the Blender artwork is ready.
 *
 * model   Path to the .glb exported from Blender, e.g. "assets/models/cooling-loop.glb".
 *         Leave null until it exists; the "Rotate in 3D" button stays hidden.
 * poster  Still render shown first (and the only view on phones unless the visitor
 *         taps "Rotate in 3D"). Export at a 12:7 ratio, e.g. 2400x1400 JPG.
 *         If null or missing, the line schematic is shown instead.
 * camera  Starting camera for the 3D view (model-viewer camera-orbit syntax).
 *
 * Each part has two positions:
 *   still: where its label sits on the poster/schematic, in % of width and height.
 *          The current numbers match the schematic. Update them to match your render.
 *   model: the 3D point on the .glb (data-position) and surface normal (data-normal),
 *          in model units. In model-viewer you can find these by clicking the model
 *          and reading positionAndNormalFromPoint(); or use the model-viewer editor.
 */
window.COOLING_CONFIG = {
  model: null,
  poster: null,
  camera: "-35deg 68deg 105%",
  defaultPart: "radiator",
  parts: [
    {
      id: "cold-plate",
      name: "Cold plate",
      side: "warm",
      sideLabel: "Picks up heat",
      text: "A metal block clamped onto the GPU. Coolant runs through channels inside it and takes away the heat the chip gives off while MediPredict answers questions.",
      specs: [["Location", "On the RTX 3080"], ["Uses electricity", "No"]],
      still: { x: 20.4, y: 52.3 },
      model: { position: "0m 0m 0m", normal: "0m 1m 0m" }
    },
    {
      id: "pump",
      name: "Pump",
      side: "cool",
      sideLabel: "Moves coolant",
      text: "Keeps coolant moving around the loop. It is one of the only parts that uses electricity, so we plan to measure its power alongside the GPU's.",
      specs: [["Location", "Indoors, return line"], ["Uses electricity", "Yes · power to be measured"]],
      still: { x: 39.2, y: 80 },
      model: { position: "0m 0m 0m", normal: "0m 1m 0m" }
    },
    {
      id: "radiator",
      name: "Outdoor radiator",
      side: "warm",
      sideLabel: "Releases heat outside",
      text: "Warm coolant flows through thin tubes lined with metal fins. Outdoor air passing over the fins carries the heat away, and the cooled coolant flows back inside.",
      specs: [["Location", "Outside the wall"], ["Heat transfer", "Passive"], ["Fans", "Only when needed · power to be measured"]],
      still: { x: 77.9, y: 50 },
      model: { position: "0m 0m 0m", normal: "0m 0m 1m" }
    }
  ]
};
