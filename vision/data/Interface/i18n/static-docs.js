(function () {
  'use strict';

  var LOCALE = 'en-US';

  /* ── page name from URL ─────────────────────────────── */
  function getPageName() {
    var m = location.pathname.match(/\/([^\/]+)\.html$/);
    return m ? m[1] : '';
  }

  /* ── fetch locale JSON ──────────────────────────────── */
  function fetchLocale(page) {
    var base = location.pathname.replace(/\/[^\/]*$/, '/');
    var url = base + 'i18n/' + page + '.' + LOCALE + '.json';
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error(r.status);
      return r.json();
    });
  }

  /* ── apply translations ─────────────────────────────── */
  function apply(dict) {
    if (dict.docTitle) document.title = dict.docTitle;
    document.documentElement.lang = LOCALE;

    var mappings = [
      ['data-i18n', 'textContent'],
      ['data-i18n-html', 'innerHTML'],
      ['data-i18n-title', 'title'],
      ['data-i18n-placeholder', 'placeholder']
    ];
    mappings.forEach(function (m) {
      var attr = m[0], prop = m[1];
      document.querySelectorAll('[' + attr + ']').forEach(function (el) {
        var key = el.getAttribute(attr);
        if (dict[key] === undefined) return;
        if (prop === 'textContent') el.textContent = dict[key];
        else if (prop === 'innerHTML') el.innerHTML = dict[key];
        else el.setAttribute(prop, dict[key]);
      });
    });
  }

  /* ── load & apply ───────────────────────────────────── */
  var page = getPageName();
  if (page) {
    fetchLocale(page)
      .then(apply)
      .catch(function () { /* keep original HTML text */ });
  }
})();
