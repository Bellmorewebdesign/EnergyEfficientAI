/* Data Center Cooling scene settings.
 *
 * The page builds a 3D scene of the proposed design in the browser (three.js).
 * To show the team's own Blender model instead, export it as .glb and set `model`.
 * Then update each part's `anchor` (where its label sits, in model units) and
 * `meshes` (mesh names in the .glb that select that part), and `loop` (the coolant
 * path the flow animation follows, in order, starting at the cold plate).
 */
window.COOLING_CONFIG = {
  model: null,
  defaultPart: "radiator",
  parts: [
    {
      id: "cold-plate",
      name: "Server cold plate",
      side: "warm",
      sideLabel: "Picks up heat",
      text: "A metal plate clamped onto each server's processors. Coolant flows through channels inside it and absorbs the heat the chips give off.",
      specs: [["Location", "Inside each server"], ["Heat source", "Processors and GPUs"]],
      anchor: [-2.1, 1.62, 1.05],
      meshes: []
    },
    {
      id: "warm-outlet",
      name: "Warm outlet",
      side: "warm",
      sideLabel: "Carries heat out",
      text: "Carries the heated coolant out of the rack, up over the aisle and through the wall to the radiator outside.",
      specs: [["Coolant", "Warm"], ["Route", "Rack to wall to radiator"]],
      anchor: [-0.9, 2.45, -0.7],
      meshes: []
    },
    {
      id: "radiator",
      name: "Outdoor radiator",
      side: "warm",
      sideLabel: "Releases heat outside",
      text: "Warm coolant snakes through finned tubes. Outdoor air passing over the fins carries the heat away into the outside air, so no water is evaporated.",
      specs: [["Location", "Outside the wall"], ["Heat transfer", "Passive"], ["Fans", "When the air is still"]],
      anchor: [2.85, 1.2, -0.5],
      meshes: []
    },
    {
      id: "cooled-return",
      name: "Cooled return",
      side: "cool",
      sideLabel: "Brings it back",
      text: "Brings the cooled coolant back indoors along the floor, where a pump sends it to the cold plates again.",
      specs: [["Coolant", "Cooled"], ["Pump", "Indoors, on this line"]],
      anchor: [0.9, 0.3, -0.7],
      meshes: []
    }
  ],
  // Coolant path, starting at the cold plate. Used for the pipes and the flow animation.
  loop: [
    [-2.1, 1.27, 0.95], [-2.0, 1.27, 0.95], [-2.0, 1.27, -0.7], [-2.0, 2.45, -0.7],
    [2.1, 2.45, -0.7], [2.1, 1.62, -0.7],
    [3.5, 1.62, -0.7], [3.5, 1.2, -0.7], [2.1, 1.2, -0.7], [2.1, 0.78, -0.7], [3.5, 0.78, -0.7],
    [3.78, 0.78, -0.7], [3.78, 0.3, -0.7], [-2.2, 0.3, -0.7], [-2.2, 1.27, -0.7], [-2.2, 1.27, 0.95]
  ],
  // Indices in `loop` where each section ends: warm outlet, radiator, cooled return.
  sections: { warmEnd: 5, radiatorEnd: 10, returnEnd: 15 }
};
