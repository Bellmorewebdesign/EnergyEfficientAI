/* Site-wide settings.
 *
 * petitionUrl  The petition API on Atlas, through the Cloudflare Tunnel,
 *              e.g. "https://DEMO_HOST/api/petition". null = signing isn't open yet
 *              (the form says so instead of pretending to save).
 */
window.SITE_CONFIG = {
  petitionUrl: "https://api.energyefficientai.org/api/petition",
  // Used only if the server doesn't send its own goal (Atlas: --petition-goal, default 1000).
  petitionGoal: 1000
};
