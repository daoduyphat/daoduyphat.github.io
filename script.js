// Minimalist academic homepage interactions: mobile nav toggle + active section highlight.
(function () {
  var toggle = document.querySelector(".nav-toggle");
  var nav = document.querySelector(".site-nav");
  var navLinks = Array.prototype.slice.call(document.querySelectorAll(".site-nav a"));

  if (toggle && nav) {
    toggle.addEventListener("click", function () {
      var isOpen = nav.classList.toggle("open");
      toggle.setAttribute("aria-expanded", String(isOpen));
    });

    navLinks.forEach(function (link) {
      link.addEventListener("click", function () {
        nav.classList.remove("open");
        toggle.setAttribute("aria-expanded", "false");
      });
    });
  }

  var sections = navLinks
    .map(function (link) {
      var id = link.getAttribute("href");
      if (!id || id.charAt(0) !== "#") return null;
      var el = document.querySelector(id);
      return el ? { link: link, el: el } : null;
    })
    .filter(Boolean);

  function updateActive() {
    var scrollPos = window.scrollY + 110;
    var current = sections[0];
    for (var i = 0; i < sections.length; i++) {
      if (sections[i].el.offsetTop <= scrollPos) {
        current = sections[i];
      }
    }
    navLinks.forEach(function (l) {
      l.classList.remove("active");
    });
    if (current) {
      current.link.classList.add("active");
    }
  }

  window.addEventListener("scroll", updateActive, { passive: true });
  window.addEventListener("load", updateActive);

  // BibTeX toggle & copy buttons
  document.querySelectorAll(".bibtex-toggle").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var target = document.getElementById(btn.getAttribute("data-target"));
      if (!target) return;
      var willShow = target.hasAttribute("hidden");
      if (willShow) {
        target.removeAttribute("hidden");
      } else {
        target.setAttribute("hidden", "");
      }
      btn.setAttribute("aria-expanded", String(willShow));
    });
  });

  document.querySelectorAll(".bibtex-copy").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var box = btn.parentElement;
      var code = box ? box.querySelector("code") : null;
      if (!code || !navigator.clipboard) return;
      navigator.clipboard.writeText(code.textContent).then(function () {
        var prev = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(function () {
          btn.textContent = prev;
        }, 1500);
      });
    });
  });
})();
