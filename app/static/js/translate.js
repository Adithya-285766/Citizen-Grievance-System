/* Interface translation into Indian languages.
 *
 * Uses the free Google Website Translator (no API key).  It is loaded lazily -
 * only when the user opens the language menu or has already chosen a language -
 * and needs an internet connection.  The choice is stored in the standard
 * "googtrans" cookie, so every page opens in the chosen language.
 * Complaint codes, e-mails and numbers carry class="notranslate".
 */
(function () {
  const LANGS = [
    ["en", "English", "English"],
    ["hi", "Hindi", "हिन्दी"], ["kn", "Kannada", "ಕನ್ನಡ"], ["ta", "Tamil", "தமிழ்"], ["te", "Telugu", "తెలుగు"],
    ["ml", "Malayalam", "മലയാളം"], ["mr", "Marathi", "मराठी"], ["bn", "Bengali", "বাংলা"], ["gu", "Gujarati", "ગુજરાતી"],
    ["pa", "Punjabi", "ਪੰਜਾਬੀ"], ["or", "Odia", "ଓଡ଼ିଆ"], ["as", "Assamese", "অসমীয়া"], ["ur", "Urdu", "اردو"],
    ["mai", "Maithili", "मैथिली"], ["sa", "Sanskrit", "संस्कृतम्"], ["gom", "Konkani", "कोंकणी"], ["ne", "Nepali", "नेपाली"],
    ["sd", "Sindhi", "سنڌي"], ["doi", "Dogri", "डोगरी"], ["mni-Mtei", "Manipuri", "ꯃꯤꯇꯩꯂꯣꯟ"], ["ks", "Kashmiri", "کٲشُر"],
    ["sat", "Santali", "ᱥᱟᱱᱛᱟᱲᱤ"], ["brx", "Bodo", "बड़ो"], ["bho", "Bhojpuri", "भोजपुरी"], ["tcy", "Tulu", "ತುಳು"],
    ["lus", "Mizo", "Mizo"], ["kha", "Khasi", "Khasi"],
  ];
  const CODES = LANGS.slice(1).map((l) => l[0]);
  let widgetState = "idle"; // idle | loading | ready | failed
  let supported = null;

  function getCookie(name) {
    const m = document.cookie.match(new RegExp("(?:^|; )" + name + "=([^;]*)"));
    return m ? decodeURIComponent(m[1]) : "";
  }
  function setLangCookie(code) {
    const host = location.hostname;
    const expire = "expires=Thu, 01 Jan 1970 00:00:00 GMT";
    // clear every variant Google may have written (path / domain)
    [";path=/", ";path=/;domain=" + host, ";path=/;domain=." + host].forEach((s) => { document.cookie = "googtrans=;" + expire + s; });
    if (code && code !== "en") document.cookie = "googtrans=/en/" + code + ";path=/";
  }
  function currentLang() {
    const c = getCookie("googtrans");
    return c ? c.split("/").pop() || "en" : "en";
  }

  function loadWidget() {
    if (widgetState !== "idle") return;
    widgetState = "loading";
    window.cgTranslateInit = function () {
      try {
        new google.translate.TranslateElement({ pageLanguage: "en", includedLanguages: CODES.join(","), autoDisplay: false },
          "google_translate_element");
      } catch (e) { widgetState = "failed"; renderMenus(); return; }
      const poll = setInterval(() => {
        const combo = document.querySelector(".goog-te-combo");
        if (combo && combo.options.length > 1) {
          clearInterval(poll);
          supported = new Set(Array.from(combo.options).map((o) => o.value).filter(Boolean));
          widgetState = "ready";
          renderMenus();
        }
      }, 150);
      setTimeout(() => clearInterval(poll), 15000);
    };
    const s = document.createElement("script");
    s.src = "https://translate.google.com/translate_a/element.js?cb=cgTranslateInit";
    s.async = true;
    s.onerror = () => { widgetState = "failed"; renderMenus(); };
    document.head.appendChild(s);
    setTimeout(() => { if (widgetState === "loading") { widgetState = "failed"; renderMenus(); } }, 12000);
  }

  function choose(code) {
    setLangCookie(code);
    if (code === "en") { location.reload(); return; }
    const combo = document.querySelector(".goog-te-combo");
    if (combo) {
      combo.value = code;
      combo.dispatchEvent(new Event("change"));
      updateLabels(code);
    } else {
      location.reload();
    }
  }

  function updateLabels(code) {
    const l = LANGS.find((x) => x[0] === code) || LANGS[0];
    document.querySelectorAll(".lang-current").forEach((el) => { el.textContent = code === "en" ? "English" : l[2]; });
    document.documentElement.setAttribute("data-lang", code);
  }

  function renderMenus() {
    const cur = currentLang();
    document.querySelectorAll("[data-lang-menu]").forEach((menu) => {
      let html = '<li><h6 class="dropdown-header">Choose your language</h6></li>';
      if (widgetState === "loading") html += '<li class="px-3 py-1 small text-muted"><span class="spinner-border spinner-border-sm me-1"></span>Loading languages…</li>';
      if (widgetState === "failed") html += '<li class="px-3 py-2 small text-danger">Translation needs an internet connection.</li>';
      LANGS.forEach(([code, en, native]) => {
        if (code !== "en" && supported && !supported.has(code)) return;
        html += `<li><a href="#" class="dropdown-item ${code === cur ? "active" : ""}" data-lang="${code}">` +
          `<span>${native}</span><small>${en}</small></a></li>`;
      });
      html += '<li><hr class="dropdown-divider"></li><li class="px-3 pb-1 small text-muted" style="max-width:240px;white-space:normal">Machine translation by Google Translate. Complaint IDs stay in English.</li>';
      menu.innerHTML = html;
    });
  }

  document.addEventListener("click", (e) => {
    const a = e.target.closest("[data-lang]");
    if (!a || !a.closest("[data-lang-menu]")) return;
    e.preventDefault();
    choose(a.dataset.lang);
  });
  document.querySelectorAll(".lang-btn").forEach((b) => b.addEventListener("show.bs.dropdown", loadWidget));

  updateLabels(currentLang());
  renderMenus();
  if (currentLang() !== "en") loadWidget();  // re-apply the chosen language on every page
})();
