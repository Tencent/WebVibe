"""In-page scripts: element fingerprints, candidate enumeration, page state.

A fingerprint describes an element the way a user sees it (role, visible text,
label, region, nearby text, position) so that it can be found again on a page
written by someone else. Candidate enumeration must be deterministic because
the chosen candidate is re-selected by index in a second call.
"""
from __future__ import annotations

PRELUDE = r"""
const WVRL_visible = (el) => {
  if (!el || !el.getBoundingClientRect) return false;
  const s = window.getComputedStyle(el);
  if (s.display === 'none' || s.visibility === 'hidden' || Number(s.opacity) === 0) return false;
  const b = el.getBoundingClientRect();
  return b.width > 0 && b.height > 0;
};
const WVRL_clean = (t, n) => (t || '').replace(/\s+/g, ' ').trim().slice(0, n || 160);
const WVRL_region = (el) => {
  for (let e = el; e && e.tagName; e = e.parentElement) {
    const t = e.tagName.toLowerCase();
    const r = (e.getAttribute && e.getAttribute('role')) || '';
    if (t === 'header' || r === 'banner') return 'header';
    if (t === 'nav' || r === 'navigation') return 'nav';
    if (t === 'footer' || r === 'contentinfo') return 'footer';
    if (t === 'aside' || r === 'complementary') return 'aside';
    if (t === 'dialog' || r === 'dialog' || r === 'alertdialog') return 'dialog';
  }
  return 'content';
};
const WVRL_ownText = (el) => {
  let out = '';
  for (const n of el.childNodes) if (n.nodeType === 3) out += n.textContent;
  return WVRL_clean(out, 120);
};
const WVRL_context = (el) => {
  const parts = [];
  if (el.id) {
    try {
      const l = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (l) parts.push(l.innerText);
    } catch (e) {}
  }
  const lab = el.closest && el.closest('label');
  if (lab && lab !== el) parts.push(lab.innerText);
  let p = el.previousElementSibling;
  for (let k = 0; p && k < 2; k++, p = p.previousElementSibling) {
    const t = WVRL_clean(p.innerText, 80);
    if (t) parts.push(t);
  }
  let par = el.parentElement;
  for (let d = 0; par && d < 3; d++, par = par.parentElement) {
    const t = WVRL_clean(par.innerText, 400);
    if (t && t.length < 240 && t !== WVRL_clean(el.innerText, 400)) { parts.push(t); break; }
  }
  return WVRL_clean(parts.join(' | '), 240);
};
const WVRL_feat = (el) => {
  const b = el.getBoundingClientRect();
  const W = Math.max(document.documentElement.scrollWidth, window.innerWidth, 1);
  const H = Math.max(document.documentElement.scrollHeight, window.innerHeight, 1);
  const tag = el.tagName.toLowerCase();
  let text = WVRL_clean(el.innerText || '', 160);
  if (tag === 'input' || tag === 'textarea') text = WVRL_clean(el.value || '', 160);
  if (tag === 'select') {
    const o = el.options && el.options[el.selectedIndex];
    text = WVRL_clean(o ? o.text : '', 160);
  }
  return {
    testid: el.getAttribute('data-testid') || '',
    tag,
    role: el.getAttribute('role') || '',
    type: (el.getAttribute('type') || '').toLowerCase(),
    text,
    own: WVRL_ownText(el),
    aria: WVRL_clean(el.getAttribute('aria-label') || el.getAttribute('title') || '', 120),
    placeholder: WVRL_clean(el.getAttribute('placeholder') || '', 120),
    name: el.getAttribute('name') || '',
    href: el.getAttribute('href') || '',
    region: WVRL_region(el),
    context: WVRL_context(el),
    x: (b.left + window.scrollX + b.width / 2) / W,
    y: (b.top + window.scrollY + b.height / 2) / H,
    vy: (b.top + b.height / 2) / Math.max(window.innerHeight, 1),
    w: Math.round(b.width),
    h: Math.round(b.height),
    icon: !!el.querySelector('i, svg, img'),
    icls: WVRL_clean(((el.querySelector('i') || {}).className || '') + ' ' +
      ((el.querySelector('svg') || {getAttribute: () => ''}).getAttribute('class') || ''), 80),
    visible: WVRL_visible(el),
  };
};
const WVRL_CLICKABLE = 'a, button, [role=button], [role=tab], [role=link], [role=menuitem], ' +
  '[role=option], [role=switch], [role=checkbox], [role=radio], input[type=button], ' +
  'input[type=submit], input[type=reset], input[type=checkbox], input[type=radio], ' +
  'summary, label, [onclick], [tabindex]';
const WVRL_candidates = (kind) => {
  let els = [];
  if (kind === 'click' || kind === 'hover') {
    const seen = new Set(document.querySelectorAll(WVRL_CLICKABLE));
    for (const el of document.body.querySelectorAll('*')) {
      if (seen.has(el)) { els.push(el); continue; }
      const t = el.tagName.toLowerCase();
      if (t === 'svg' || t === 'path' || t === 'i' || t === 'script' || t === 'style') continue;
      if (window.getComputedStyle(el).cursor === 'pointer' &&
          !(el.parentElement && window.getComputedStyle(el.parentElement).cursor === 'pointer')) {
        els.push(el);
      }
    }
  } else if (kind === 'fill' || kind === 'press') {
    els = Array.from(document.querySelectorAll(
      'input:not([type=hidden]):not([type=checkbox]):not([type=radio]):not([type=button]):not([type=submit]), textarea, [contenteditable=true]'));
  } else if (kind === 'select') {
    els = Array.from(document.querySelectorAll('select, [role=combobox], [role=listbox]'));
  } else if (kind === 'check' || kind === 'uncheck') {
    els = Array.from(document.querySelectorAll('input[type=checkbox], input[type=radio], [role=checkbox], [role=switch], [role=radio]'));
  } else if (kind === 'input') {
    els = Array.from(document.querySelectorAll('input, textarea, select'));
  } else {
    for (const el of document.body.querySelectorAll('*')) {
      const t = el.tagName.toLowerCase();
      if (t === 'script' || t === 'style' || t === 'svg' || t === 'path') continue;
      if (t === 'input' || t === 'textarea' || t === 'select' || WVRL_ownText(el)) els.push(el);
    }
  }
  return els.filter(WVRL_visible).slice(0, 4000);
};
"""

FINGERPRINT_BY_TESTID = PRELUDE + r"""
(testid) => {
  const all = Array.from(document.querySelectorAll(`[data-testid="${testid}"]`));
  if (!all.length) return null;
  const el = all.find(WVRL_visible) || all[0];
  return WVRL_feat(el);
}
"""

CANDIDATES = PRELUDE + r"""
(kind) => WVRL_candidates(kind).map((el, i) => Object.assign(WVRL_feat(el), {idx: i}))
"""

MARK = PRELUDE + r"""
([kind, idx, token]) => {
  for (const el of document.querySelectorAll('[data-wvrl-pick]')) el.removeAttribute('data-wvrl-pick');
  const el = WVRL_candidates(kind)[idx];
  if (!el) return false;
  el.setAttribute('data-wvrl-pick', token);
  return true;
}
"""

PAGE_STATE = r"""
() => {
  const vis = (el) => {
    if (!el) return false;
    const s = window.getComputedStyle(el);
    if (s.display === 'none' || s.visibility === 'hidden') return false;
    const b = el.getBoundingClientRect();
    return b.width > 0 && b.height > 0;
  };
  const pick = (sel) => Array.from(document.querySelectorAll(sel)).find(vis);
  const h = pick('h1') || pick('main h2') || pick('h2');
  const root = document.getElementById('root') || document.body;
  const text = (document.body && document.body.innerText) || '';
  return {
    hash: window.location.hash || '#/',
    title: document.title || '',
    heading: h ? h.textContent.replace(/\s+/g, ' ').trim().slice(0, 200) : '',
    headings: Array.from(document.querySelectorAll('h1, h2, h3')).filter(vis)
      .map((e) => e.textContent.replace(/\s+/g, ' ').trim().slice(0, 160)).slice(0, 40),
    mounted: !!root && root.children.length > 0,
    text: text.slice(0, 30000),
    text_len: text.trim().length,
  };
}
"""

ITEM_TITLES = r"""
(selector) => {
  const vis = (el) => {
    if (!el) return false;
    const s = window.getComputedStyle(el);
    if (s.display === 'none' || s.visibility === 'hidden') return false;
    const b = el.getBoundingClientRect();
    return b.width > 0 && b.height > 0;
  };
  const clean = (t) => (t || '').replace(/\s+/g, ' ').trim();
  const title = (el) => {
    const h = el.querySelector('h1, h2, h3, h4, h5, h6, strong, b');
    if (h && clean(h.innerText)) return clean(h.innerText).slice(0, 80);
    const a = el.querySelector('a');
    if (a && clean(a.innerText)) return clean(a.innerText).slice(0, 80);
    const line = (el.innerText || '').split('\n').map(clean).find((x) => x.length > 0);
    return (line || '').slice(0, 80);
  };
  let els = [];
  try { els = Array.from(document.querySelectorAll(selector)); } catch (e) { return null; }
  return els.filter(vis).map(title);
}
"""

ACTIVE_STATE = r"""
(token) => {
  const el = document.querySelector(`[data-wvrl-pick="${token}"]`);
  if (!el) return {found: false};
  const attrs = ['aria-selected', 'aria-pressed', 'aria-current', 'aria-checked', 'aria-expanded'];
  for (const a of attrs) {
    const v = el.getAttribute(a);
    if (v && v !== 'false') return {found: true, active: true, why: a};
  }
  if (/(^|[\s_-])(active|selected|current|is-on|checked|open)([\s_-]|$)/i.test(el.className || '')) {
    return {found: true, active: true, why: 'class'};
  }
  const key = (e) => {
    const s = window.getComputedStyle(e);
    return [s.backgroundColor, s.color, s.fontWeight, s.borderBottomColor, s.borderColor, s.textDecorationLine].join('|');
  };
  const sibs = el.parentElement ? Array.from(el.parentElement.children).filter((s) => s !== el && s.tagName === el.tagName) : [];
  if (!sibs.length) return {found: true, active: false, why: 'no siblings'};
  const mine = key(el);
  const differs = sibs.every((s) => key(s) !== mine);
  return {found: true, active: differs, why: 'style'};
}
"""

IN_VIEWPORT = r"""
(token) => {
  const el = document.querySelector(`[data-wvrl-pick="${token}"]`);
  if (!el) return false;
  const b = el.getBoundingClientRect();
  return b.bottom > 0 && b.top < window.innerHeight;
}
"""

# React internals differ by version: 17+ uses __reactFiber$/__reactProps$,
# 16 uses __reactInternalInstance$/__reactEventHandlers$.
REACT = r"""
const WVRL_fiber = (el) => {
  for (const k in el) {
    if (k.startsWith('__reactFiber$') || k.startsWith('__reactInternalInstance$')) return el[k];
  }
  return null;
};
const WVRL_props = (el) => {
  for (const k in el) {
    if (k.startsWith('__reactProps$') || k.startsWith('__reactEventHandlers$')) return el[k];
  }
  return null;
};
const WVRL_owners = (els) => {
  const names = [];
  for (const el of els) {
    let f = WVRL_fiber(el);
    for (let n = 0; f && n < 2; f = f.return) {
      const t = f.type;
      const fn = typeof t === 'function' ? t : (t && typeof t === 'object' ? (t.render || t.type) : null);
      if (typeof fn !== 'function') continue;
      const name = fn.displayName || fn.name || '';
      if (name && !names.includes(name)) names.push(name);
      n++;
    }
  }
  return names;
};
"""

# One probe -> viewport rects (CSS px) of the elements it denotes.
#   {pick: token}    the element _locate marked
#   {testid: id}     first visible element with that testid (teacher only)
#   {selector: css}  every visible match (teacher list items)
#   {text: s}        smallest visible element whose text contains s, preferring on-screen ones
REGION_PROBE = PRELUDE + REACT + r"""
([probe, trace]) => {
  const fold = (t) => (t || '').toLowerCase().replace(/\s+/g, ' ').trim();
  const onScreen = (b) => b.bottom > 0 && b.top < window.innerHeight && b.right > 0 && b.left < window.innerWidth;
  let els = [];
  if (probe.pick) {
    els = Array.from(document.querySelectorAll(`[data-wvrl-pick="${probe.pick}"]`));
  } else if (probe.testid) {
    const el = Array.from(document.querySelectorAll(`[data-testid="${probe.testid}"]`)).find(WVRL_visible);
    els = el ? [el] : [];
  } else if (probe.selector) {
    try { els = Array.from(document.querySelectorAll(probe.selector)).filter(WVRL_visible); } catch (e) { els = []; }
  } else if (probe.text) {
    const want = fold(probe.text).slice(0, 48);
    const hits = new Set();
    if (want) {
      const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      for (let n = walk.nextNode(); n; n = walk.nextNode()) {
        if (n.parentElement && fold(n.textContent).includes(want)) hits.add(n.parentElement);
      }
      if (!hits.size) {
        for (const el of document.body.querySelectorAll('*')) {
          const t = el.tagName.toLowerCase();
          if (t === 'script' || t === 'style') continue;
          const s = el.textContent || '';
          if (s.length < 2000 && fold(s).includes(want)) hits.add(el);
        }
      }
    }
    let best = null, area = Infinity;
    for (const el of hits) {
      if (!WVRL_visible(el)) continue;
      const b = el.getBoundingClientRect();
      const a = b.width * b.height + (onScreen(b) ? 0 : 1e12);
      if (a < area) { area = a; best = el; }
    }
    els = best ? [best] : [];
  }
  els = els.slice(0, 200);
  const rects = els.map((el) => { const b = el.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; });
  return {rects, owners: trace ? WVRL_owners(els.slice(0, 20)) : []};
}
"""

# The React handler that receives the action on the marked element, looking up
# a few ancestors because handlers are often on a wrapper.
REACT_HANDLER = REACT + r"""
(token) => {
  const el = document.querySelector(`[data-wvrl-pick="${token}"]`);
  if (!el) return null;
  const events = ['onClick', 'onChange', 'onInput', 'onSubmit', 'onKeyDown', 'onKeyUp',
                  'onMouseDown', 'onPointerDown', 'onMouseEnter', 'onFocus', 'onBlur'];
  for (let e = el, d = 0; e && d < 6; e = e.parentElement, d++) {
    const props = WVRL_props(e);
    if (!props) continue;
    for (const ev of events) {
      if (typeof props[ev] === 'function') {
        return {event: ev, name: props[ev].name || '', src: String(props[ev]).slice(0, 1500),
                owners: WVRL_owners([e])};
      }
    }
  }
  return {event: '', name: '', src: '', owners: WVRL_owners([el])};
}
"""
