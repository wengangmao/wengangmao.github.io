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
