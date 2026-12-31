// Shared by every page: phone menu, course contents on phones, and the current section in the homepage menu.
const menuButton = document.querySelector('.menu-button');
if (menuButton) {
  const setMenu = (open) => menuButton.setAttribute('aria-expanded', String(open));
  menuButton.addEventListener('click', () => setMenu(menuButton.getAttribute('aria-expanded') !== 'true'));
  menuButton.nextElementSibling.addEventListener('click', (event) => { if (event.target.closest('a')) setMenu(false); });
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || menuButton.getAttribute('aria-expanded') !== 'true') return;
    setMenu(false);
    menuButton.focus();
  });
}
if (matchMedia('(max-width: 767px)').matches) {
  for (const part of document.querySelectorAll('.course-nav details[open]')) part.open = false;
}
const sectionLinks = [...document.querySelectorAll('#main-menu a[href^="#"]')];
if (sectionLinks.length && 'IntersectionObserver' in window) {
  const watcher = new IntersectionObserver((entries) => {
    for (const { target, isIntersecting } of entries) {
      const link = sectionLinks.find((a) => a.hash === `#${target.id}`);
      if (isIntersecting) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
  }, { rootMargin: '-30% 0px -69% 0px' }); // a thin line about a third of the way down the window
  for (const link of sectionLinks) watcher.observe(document.querySelector(link.hash));
}

// Visitor statistics (Umami Cloud, no cookies). This is the website ID from Umami; empty it to stop counting.
const STATS_ID = '6753f765-23fa-43fa-8814-64a7aad2e206';
// Private entrance: adding #stats to any page address opens the statistics (Umami login) and stops counting visits from this browser.
const openStats = () => {
  if (location.hash !== '#stats') return false;
  try { localStorage.setItem('umami.disabled', '1'); } catch { /* storage blocked: only the exclusion is lost */ }
  location.replace('https://cloud.umami.is/');
  return true;
};
window.addEventListener('hashchange', openStats);
if (!openStats() && STATS_ID) {
  const tracker = document.createElement('script');
  tracker.src = 'https://cloud.umami.is/script.js';
  Object.assign(tracker.dataset, { websiteId: STATS_ID, domains: 'wengangmao.github.io', excludeHash: 'true', doNotTrack: 'true' });
  document.head.append(tracker);
  // Umami gives no duration for visits to a single page, so report how long each page was actually on screen.
  let shown = 0;
  let since = document.hidden ? 0 : Date.now();
  const pause = () => { if (since) shown += Date.now() - since; since = 0; };
  const resume = () => { if (!since) since = Date.now(); };
  document.addEventListener('visibilitychange', () => (document.hidden ? pause() : resume()));
  window.addEventListener('pageshow', (event) => { if (event.persisted) resume(); });
  window.addEventListener('pagehide', () => {
    pause();
    const seconds = Math.round(shown / 1000);
    shown = 0;
    const range = seconds < 10 ? 'under 10 s' : seconds < 60 ? '10-60 s' : seconds < 300 ? '1-5 min' : seconds < 900 ? '5-15 min' : 'over 15 min';
    window.umami?.track(`Time on page: ${range}`, { seconds });
  });
}
