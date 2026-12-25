// Homepage, Research platforms, and Projects & publications: enlarged figures, folded methods, animations and project tabs.
const dialog = document.getElementById('figure-dialog');
for (const link of document.querySelectorAll('.zoom')) {
  link.addEventListener('click', (event) => {
    if (!dialog.showModal || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    const image = dialog.querySelector('img');
    image.src = link.href;
    image.alt = link.querySelector('img').alt;
    dialog.querySelector('p').textContent = link.nextElementSibling.textContent;
    dialog.showModal();
  });
}
// Methods under each research topic are folded on phones and always open on wider screens.
const phone = matchMedia('(max-width: 767.98px)');
const foldMethods = () => { for (const list of document.querySelectorAll('.method-list')) list.open = !phone.matches; };
foldMethods();
phone.addEventListener('change', foldMethods);
dialog.addEventListener('click', (event) => { if (event.target === dialog) dialog.close(); });
// Animations load and play only while they are on screen, and stay paused once the visitor pauses them.
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const pausedByVisitor = new WeakSet();
const observer = 'IntersectionObserver' in window ? new IntersectionObserver((entries) => {
  for (const { target, isIntersecting } of entries) {
    if (!isIntersecting) target.pause();
    else if (!pausedByVisitor.has(target)) target.play().catch(() => {});
  }
}, { threshold: 0.25 }) : null;
for (const video of document.querySelectorAll('.motion')) {
  const name = video.closest('figure').querySelector('figcaption').firstChild.textContent.trim();
  const tools = document.createElement('div');
  tools.className = 'motion-tools';
  const toggle = document.createElement('button');
  const label = () => {
    toggle.textContent = video.paused ? 'Play' : 'Pause';
    toggle.setAttribute('aria-label', `${toggle.textContent} animation: ${name}`);
  };
  toggle.type = 'button';
  toggle.addEventListener('click', () => {
    if (video.paused) { pausedByVisitor.delete(video); video.play().catch(() => {}); }
    else { pausedByVisitor.add(video); video.pause(); }
  });
  tools.append(toggle);
  if (video.requestFullscreen) {
    const enlarge = document.createElement('button');
    enlarge.type = 'button';
    enlarge.textContent = 'Enlarge';
    enlarge.setAttribute('aria-label', `Enlarge animation: ${name}`);
    enlarge.addEventListener('click', () => video.requestFullscreen());
    tools.append(enlarge);
  }
  video.controls = false;
  video.after(tools);
  video.addEventListener('play', label);
  video.addEventListener('pause', label);
  label();
  // The research area animations always start by themselves; the others respect the visitor's reduced-motion setting.
  if (observer && (!reduceMotion || 'autoplay' in video.dataset)) observer.observe(video);
}
// A GIF cannot be paused by the browser, so its button swaps it for a still picture.
for (const image of document.querySelectorAll('img[data-still]')) {
  const moving = image.getAttribute('src');
  const figure = image.closest('figure');
  const name = figure.querySelector('figcaption').textContent.split('.')[0];
  const tools = document.createElement('div');
  tools.className = 'motion-tools';
  const toggle = document.createElement('button');
  toggle.type = 'button';
  const label = (text) => { toggle.textContent = text; toggle.setAttribute('aria-label', `${text} animation: ${name}`); };
  toggle.addEventListener('click', () => {
    const playing = image.getAttribute('src') === moving;
    image.src = playing ? image.dataset.still : moving;
    label(playing ? 'Play' : 'Pause');
  });
  label('Pause');
  tools.append(toggle);
  figure.append(tools);
}
if (document.querySelector('.area-tabs')) setUpTabs();
function setUpTabs() {
// One research area at a time in the projects section. Without JavaScript every area is shown.
const tabBar = document.querySelector('.area-tabs');
const panels = [...document.querySelectorAll('.project-area')];
const tabs = panels.map((panel, i) => {
  const tab = document.createElement('button');
  tab.type = 'button';
  tab.id = `tab-${i + 1}`;
  tab.setAttribute('role', 'tab');
  tab.setAttribute('aria-controls', panel.id);
  const number = document.createElement('span');
  number.className = 'area-number';
  number.setAttribute('aria-hidden', 'true');
  number.textContent = i + 1;
  tab.append(number, panel.dataset.tab);
  tab.addEventListener('click', () => { showPanel(i); history.replaceState(null, '', `#${panel.id}`); });
  panel.setAttribute('role', 'tabpanel');
  panel.setAttribute('aria-labelledby', tab.id);
  panel.tabIndex = -1;
  panel.addEventListener('beforematch', () => showPanel(i)); // text found with the browser's page search
  tabBar.append(tab);
  return tab;
});
function showPanel(index) {
  panels.forEach((panel, i) => {
    if (i === index) panel.removeAttribute('hidden');
    else panel.setAttribute('hidden', 'until-found');
    tabs[i].setAttribute('aria-selected', String(i === index));
    tabs[i].tabIndex = i === index ? 0 : -1;
  });
}
function panelFor(hash) {
  const target = hash.length > 1 && document.getElementById(decodeURIComponent(hash.slice(1)));
  return target ? panels.findIndex((panel) => panel.contains(target)) : -1;
}
tabBar.setAttribute('role', 'tablist');
tabBar.setAttribute('aria-label', 'Research area');
tabBar.hidden = false;
showPanel(Math.max(0, panelFor(location.hash)));
tabBar.addEventListener('keydown', (event) => {
  const now = tabs.indexOf(document.activeElement);
  const next = { ArrowRight: now + 1, ArrowLeft: now - 1, Home: 0, End: tabs.length - 1 }[event.key];
  if (now < 0 || next === undefined) return;
  event.preventDefault();
  const i = (next + tabs.length) % tabs.length;
  showPanel(i);
  tabs[i].focus();
});
// Open the right area before the browser scrolls to a topic inside it.
document.addEventListener('click', (event) => {
  const link = event.target.closest('a[href^="#"]');
  const i = link ? panelFor(link.hash) : -1;
  if (i >= 0) showPanel(i);
});
addEventListener('hashchange', () => {
  const i = panelFor(location.hash);
  if (i < 0) return;
  const wasHidden = panels[i].hasAttribute('hidden');
  showPanel(i);
  if (wasHidden) document.getElementById(location.hash.slice(1)).scrollIntoView();
});
if (panelFor(location.hash) >= 0) addEventListener('load', () => document.getElementById(location.hash.slice(1)).scrollIntoView());
}
