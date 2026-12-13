/**
 * The words of the glossary in the text of a page.
 *
 * The first time that a page uses a word of the glossary, the word becomes a link to its
 * entry, and its definition shows next to it: with the pointer over the word, with the
 * keyboard on it, or with a first touch (a second one follows the link). Escape closes it.
 *
 * A page that wants this carries the entries as JSON in `#dw-glossary`
 * (src/components/MarkdownContent.astro). Only the running text is read: paragraphs and
 * lists, and in them no heading, link, code, figure or table.
 */
import { find } from './glossary.js';

const SKIP =
  'a, code, pre, kbd, h1, h2, h3, h4, h5, h6, figure, table, button, summary, label, .not-content, .dw-figure, .expressive-code, [data-no-glossary]';

/** Makes a link of the first use of each word of `list` in the text under `root`. Returns the links. */
export function annotate(root, list, href) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      const parent = node.parentElement;
      const read = parent && node.data.trim() && parent.closest('p, li') && !parent.closest(SKIP);
      return read ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT;
    },
  });
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);

  const used = new Set();
  const links = [];
  for (const node of nodes) {
    const hits = find(node.data, list).filter(({ entry }) => (used.has(entry) ? false : used.add(entry)));
    // From the last to the first: cutting the text at a hit leaves the places before it as they were
    const made = hits.reverse().map((hit) => {
      const word = node.splitText(hit.start);
      word.splitText(hit.end - hit.start);
      const link = document.createElement('a');
      link.className = 'dw-term';
      link.href = `${href}#${list[hit.entry].id}`;
      link.dataset.term = hit.entry;
      word.replaceWith(link);
      link.append(word);
      return link;
    });
    links.push(...made.reverse());
  }
  return links;
}

/** The one box that shows a definition, and what opens and closes it. */
function tips(root, list) {
  const tip = document.createElement('div');
  tip.className = 'dw-term-tip';
  tip.id = 'dw-term-tip';
  tip.setAttribute('role', 'tooltip');
  tip.hidden = true;
  const name = tip.appendChild(document.createElement('strong'));
  const text = tip.appendChild(document.createElement('span'));
  const hint = tip.appendChild(document.createElement('span'));
  hint.className = 'dw-term-hint';
  hint.textContent = 'Touch the word again to open the glossary.';
  document.body.append(tip);

  let shown = null; // the link whose definition shows
  let timer = 0;
  const termOf = (target) => (target instanceof Element ? target.closest('.dw-term') : null);

  /** The lowest edge of what the site keeps fixed at the top of the window. */
  const bar = () =>
    Math.max(0, ...[...document.querySelectorAll('header.header, mobile-starlight-toc nav')].map((el) => el.getBoundingClientRect().bottom));

  function place(link) {
    const lines = link.getClientRects();
    const gap = 8;
    const width = tip.offsetWidth;
    const height = tip.offsetHeight;
    const window_ = document.documentElement;
    const last = lines[lines.length - 1];
    const first = lines[0];
    // Under the word; over it only where there is no room under it and there is over it
    const over = last.bottom + gap + height > window_.clientHeight && first.top - gap - height >= bar();
    const line = over ? first : last;
    // Centred on the word, and inside the column of the text: the sidebar would cover what leaves it
    const column = root.getBoundingClientRect();
    const from = Math.max(column.left, gap);
    const to = Math.min(column.right, window_.clientWidth - gap) - width;
    const left = Math.max(Math.min(line.left + line.width / 2 - width / 2, to), from);
    tip.style.left = `${left + window.scrollX}px`;
    tip.style.top = `${(over ? line.top - gap - height : line.bottom + gap) + window.scrollY}px`;
  }

  function show(link, touched = false) {
    clearTimeout(timer);
    if (shown === link) return;
    if (shown) shown.removeAttribute('aria-describedby');
    const entry = list[Number(link.dataset.term)];
    name.textContent = entry.word;
    text.textContent = entry.text;
    hint.hidden = !touched;
    tip.hidden = false;
    link.setAttribute('aria-describedby', tip.id);
    shown = link;
    place(link);
  }

  function hide() {
    clearTimeout(timer);
    if (!shown) return;
    shown.removeAttribute('aria-describedby');
    shown = null;
    tip.hidden = true;
  }

  const later = (action, wait) => {
    clearTimeout(timer);
    timer = setTimeout(action, wait);
  };

  // The pointer: the definition waits a moment, and stays while the pointer is on the word or on it
  root.addEventListener('pointerover', (event) => {
    const link = termOf(event.target);
    if (link && event.pointerType === 'mouse') later(() => show(link), shown ? 0 : 150);
  });
  root.addEventListener('pointerout', (event) => {
    if (termOf(event.target) && event.pointerType === 'mouse') later(hide, 150);
  });
  tip.addEventListener('pointerenter', () => clearTimeout(timer));
  tip.addEventListener('pointerleave', () => later(hide, 150));

  // The keyboard
  root.addEventListener('focusin', (event) => {
    const link = termOf(event.target);
    if (link && link.matches(':focus-visible')) show(link);
  });
  root.addEventListener('focusout', (event) => {
    if (termOf(event.target)) hide();
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') hide();
  });

  // A touch: the first one shows the definition, the second one follows the link
  let touch = null; // the last press: was it a touch, and was the definition of that word showing
  root.addEventListener('pointerdown', (event) => {
    const link = termOf(event.target);
    touch = link && event.pointerType !== 'mouse' ? { link, open: shown === link } : null;
  });
  root.addEventListener('click', (event) => {
    const link = termOf(event.target);
    if (!link || !touch || touch.link !== link || touch.open) return;
    event.preventDefault();
    show(link, true);
  });
  document.addEventListener('pointerdown', (event) => {
    if (shown && !termOf(event.target) && !tip.contains(event.target)) hide();
  });
  window.addEventListener('resize', hide);
}

const data = document.getElementById('dw-glossary');
const root = document.querySelector('.sl-markdown-content');
if (data && root) {
  const { href, entries } = JSON.parse(data.textContent);
  if (annotate(root, entries, href).length) tips(root, entries);
}
