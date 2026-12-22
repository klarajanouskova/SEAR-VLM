(function () {
  var mq = window.matchMedia('(prefers-color-scheme: dark)');

  function systemTheme() {
    return mq.matches ? 'dark' : 'light';
  }

  // localStorage throws in Safari private browsing.
  function override() {
    try { return localStorage.getItem('theme'); } catch (e) { return null; }
  }
  function setOverride(v) {
    try {
      if (v) localStorage.setItem('theme', v);
      else localStorage.removeItem('theme');
    } catch (e) {}
  }

  function apply() {
    document.documentElement.setAttribute('data-theme', override() || systemTheme());
  }

  // An override that already agrees with the system is dropped, so the page
  // resumes following the system instead of staying pinned by an old click.
  if (override() === systemTheme()) setOverride(null);
  apply();

  function onSystemChange() {
    if (!override()) apply();
  }
  if (mq.addEventListener) mq.addEventListener('change', onSystemChange);
  else if (mq.addListener) mq.addListener(onSystemChange); // Safari < 14

  document.addEventListener('DOMContentLoaded', function () {
    var toggle = document.getElementById('theme-toggle');
    if (!toggle) return;

    function describe() {
      toggle.setAttribute(
        'title',
        override()
          ? 'Manual override: switch back to your system theme to follow it automatically'
          : 'Following your system theme'
      );
    }
    describe();

    toggle.addEventListener('click', function () {
      var next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      setOverride(next === systemTheme() ? null : next);
      apply();
      describe();
    });
  });
})();

function copyBibtex() {
  var text = document.getElementById('bibtex').innerText;
  var label = document.getElementById('copyLabel');
  var icon = document.getElementById('copyIcon');

  function onSuccess() {
    label.textContent = 'Copied!';
    icon.style.display = 'none';
    setTimeout(function () {
      label.textContent = 'Copy';
      icon.style.display = '';
    }, 2000);
  }

  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(onSuccess);
  } else {
    var ta = document.createElement('textarea');
    ta.value = text;
    ta.style.cssText = 'position:fixed;opacity:0';
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
    onSuccess();
  }
}
