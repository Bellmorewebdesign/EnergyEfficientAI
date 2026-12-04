/* Site-wide settings.
 *
 * petitionFormUrl  A Google Form owned by the school's Google Workspace account (its "embed" link,
 *              ending in viewform?embedded=true). When set, the petition page shows that form instead
 *              of our own, and the site itself collects no signer data (school-safe, Ed Law 2-d).
 *              petitionCountManual: a number to show as the signature count, updated by hand.
 * petitionUrl  The petition API on Atlas, through the Cloudflare Tunnel,
 *              e.g. "https://DEMO_HOST/api/petition". null = signing isn't open yet
 *              (the form says so instead of pretending to save).
 */
window.SITE_CONFIG = {
  petitionFormUrl: null,
  petitionCountManual: null,
  petitionUrl: "https://api.energyefficientai.org/api/petition",
  // Used only if the server doesn't send its own goal (Atlas: --petition-goal, default 1000).
  petitionGoal: 1000
};
