// The tab of the section that is being read, on the page about the atlas and on that of the licenses.
const tabs = [...document.querySelectorAll('.ab-tabs a')];
const sections = tabs.map((tab) => document.querySelector(tab.hash));
const mark = () => {
  const atEnd = scrollY + innerHeight > document.documentElement.scrollHeight - 2;
  const now = atEnd && scrollY ? sections.length - 1 : Math.max(0, sections.findLastIndex((s) => s.getBoundingClientRect().top < 120));
  if (tabs[now].ariaCurrent) return;
  for (const tab of tabs) tab.ariaCurrent = tab === tabs[now] ? 'true' : null;
};
addEventListener('scroll', mark, { passive: true });
mark();
