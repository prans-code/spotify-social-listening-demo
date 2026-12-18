// Vercel serverless function: the newest public Bluesky posts about one topic.
// GET /api/live?brand=Spotify -> { brand, fetched_utc, posts: [{ text, created_utc }] }
// Posts are filtered with the same rules as the daily quotes (src/build_monitor.py):
// no usernames, links, insults or mostly-emoji posts. They are not labelled by the AI.
'use strict';
const BRANDS = require('./_brands.json');   // written by src/build_monitor.py from config/brands.json

const SEARCH = 'https://api.bsky.app/xrpc/app.bsky.feed.searchPosts';
const USER_AGENT = 'public-sentiment-monitor/1.0 (student research project)';
const SHOW = 6;
const PROFANITY = /\b(fuck\w*|shit\w*|cunt\w*|bitch\w*|dick\w*|cock\w*|pussy|whore\w*|slut\w*|nigg\w*|fag\w*|retard\w*|rape\w*|porn\w*|nsfw)\b/i;
const LINKISH = /www\.|\b[\w-]+\.(com|org|net|co|uk|io|be|ly|tv|app|me)\b/i;
const MASKED = /\w[*#@$]+\w/;

function clean(text) {
  const t = String(text || '').replace(/\s+/g, ' ').trim();
  if (t.length < 40 || t.length > 240 || t.includes('http') || t.includes('@')) return null;
  if (PROFANITY.test(t) || LINKISH.test(t) || MASKED.test(t)) return null;
  const letters = (t.match(/\p{L}/gu) || []).length;
  return letters >= 0.6 * t.length ? t : null;
}

function hasLink(rec) {
  const facetLink = (rec.facets || []).some(f => (f.features || []).some(x => /link|mention/.test(x.$type || '')));
  return facetLink || Boolean(rec.embed);
}

async function search(q) {
  const url = `${SEARCH}?q=${encodeURIComponent(q)}&sort=latest&lang=en&limit=100`;
  const r = await fetch(url, { headers: { 'User-Agent': USER_AGENT } });
  if (!r.ok) throw new Error(`Bluesky search returned HTTP ${r.status}`);
  return (await r.json()).posts || [];
}

module.exports = async (req, res) => {
  const brand = String(req.query.brand || '');
  const cfg = Object.prototype.hasOwnProperty.call(BRANDS, brand) ? BRANDS[brand] : null;
  if (!cfg) { res.status(400).json({ error: 'Unknown topic' }); return; }
  try {
    const found = (await Promise.all(cfg.q.map(search))).flat();
    const terms = cfg.q.map(s => s.toLowerCase()), skip = cfg.x.map(s => s.toLowerCase());
    const seen = new Set(), posts = [];
    for (const p of found) {
      const rec = p.record || {};
      const text = clean(rec.text);
      if (!text || hasLink(rec) || seen.has(text.toLowerCase())) continue;
      const low = text.toLowerCase();
      if (!terms.some(t => low.includes(t)) || skip.some(t => low.includes(t))) continue;
      seen.add(low);
      // Some posts carry a made-up date; never show one later than when Bluesky saw it.
      const made = Date.parse(rec.createdAt), seenAt = Date.parse(p.indexedAt);
      const when = Number.isNaN(made) || (!Number.isNaN(seenAt) && made > seenAt) ? seenAt : made;
      if (Number.isNaN(when)) continue;
      posts.push({ text, created_utc: new Date(when).toISOString() });
    }
    posts.sort((a, b) => b.created_utc.localeCompare(a.created_utc));
    res.setHeader('Cache-Control', 'public, s-maxage=120, stale-while-revalidate=300');
    res.status(200).json({ brand, fetched_utc: new Date().toISOString(), posts: posts.slice(0, SHOW) });
  } catch (e) {
    res.setHeader('Cache-Control', 'no-store');
    res.status(502).json({ error: 'Bluesky did not answer; try again in a minute' });
  }
};
