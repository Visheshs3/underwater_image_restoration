(() => {
  "use strict";

  const $ = (s, el = document) => el.querySelector(s);
  const h = (tag, attrs = {}, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "html") el.innerHTML = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid != null) el.append(kid);
    return el;
  };

  const els = {
    landing: $("#landing"), loading: $("#loading"), results: $("#results"),
    steps: $("#steps"), rail: $("#rail"), railTime: $("#railTime"),
    dropzone: $("#dropzone"), fileInput: $("#fileInput"),
    samples: $("#samples"), samplesSection: $("#samplesSection"),
    newBtn: $("#newBtn"), paramsBtn: $("#paramsBtn"),
    drawer: $("#drawer"), drawerBackdrop: $("#drawerBackdrop"), drawerClose: $("#drawerClose"),
    paramsForm: $("#paramsForm"), elapsed: $("#elapsed"), progress: $("#progress"),
    lightbox: $("#lightbox"), lightboxImg: $("#lightboxImg"), lightboxCap: $("#lightboxCap"),
    toast: $("#toast"),
  };

  let lastInput = null;     // {file} or {sample}, for re-running with new parameters
  let observer = null;

  // ---------------------------------------------------------------- input
  els.fileInput.addEventListener("change", () => {
    const f = els.fileInput.files[0];
    if (f) run({ file: f });
    els.fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach(ev => els.dropzone.addEventListener(ev, e => {
    e.preventDefault(); els.dropzone.classList.add("drag");
  }));
  ["dragleave", "drop"].forEach(ev => els.dropzone.addEventListener(ev, e => {
    e.preventDefault(); els.dropzone.classList.remove("drag");
  }));
  els.dropzone.addEventListener("drop", e => {
    const f = [...(e.dataTransfer?.files || [])].find(f => f.type.startsWith("image/") || /\.(tiff?|bmp)$/i.test(f.name));
    if (f) run({ file: f }); else toast("Please drop an image file.");
  });
  // Dropping anywhere on the page also works (handy once results are showing).
  window.addEventListener("dragover", e => e.preventDefault());
  window.addEventListener("drop", e => {
    if (els.dropzone.contains(e.target)) return;
    e.preventDefault();
    const f = e.dataTransfer?.files?.[0];
    if (f) run({ file: f });
  });

  fetch("/api/samples").then(r => r.json()).then(list => {
    if (!list.length) return;
    els.samplesSection.hidden = false;
    list.forEach(s => els.samples.append(
      h("button", { class: "sample", type: "button", title: s.name, onclick: () => run({ sample: s.name }) },
        h("img", { src: s.thumb, alt: s.name, loading: "lazy" }))));
  }).catch(() => {});

  els.newBtn.addEventListener("click", reset);
  $("#brand").addEventListener("click", e => { e.preventDefault(); reset(); });

  function reset() {
    els.results.hidden = true;
    els.landing.hidden = false;
    els.newBtn.hidden = true;
    els.steps.innerHTML = ""; els.rail.innerHTML = "";
    lastInput = null;
    window.scrollTo({ top: 0 });
    updateProgress();
  }

  // ---------------------------------------------------------------- params drawer
  const openDrawer = open => {
    els.drawer.classList.toggle("open", open);
    els.drawer.setAttribute("aria-hidden", String(!open));
    els.drawerBackdrop.hidden = !open;
  };
  els.paramsBtn.addEventListener("click", () => openDrawer(true));
  els.drawerClose.addEventListener("click", () => openDrawer(false));
  els.drawerBackdrop.addEventListener("click", () => openDrawer(false));
  els.paramsForm.addEventListener("submit", e => {
    e.preventDefault();
    openDrawer(false);
    if (lastInput) run(lastInput);
  });

  function paramsData() {
    const fd = new FormData();
    const f = els.paramsForm;
    ["max_side", "patch", "t0"].forEach(k => fd.append(k, f.elements[k].value));
    fd.append("red_compensation", f.elements.red_compensation.checked ? "1" : "0");
    return fd;
  }

  // ---------------------------------------------------------------- run
  async function run(input) {
    lastInput = input;
    const fd = paramsData();
    if (input.file) fd.append("image", input.file);
    else fd.append("sample", input.sample);

    els.loading.hidden = false;
    const t0 = performance.now();
    const timer = setInterval(() => {
      els.elapsed.textContent = ((performance.now() - t0) / 1000).toFixed(1);
    }, 100);

    try {
      const res = await fetch("/api/process", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({ error: `Server error (${res.status})` }));
      if (!res.ok || data.error) throw new Error(data.error || `Server error (${res.status})`);
      render(data, input);
    } catch (err) {
      toast(err.message);
    } finally {
      clearInterval(timer);
      els.loading.hidden = true;
    }
  }

  // ---------------------------------------------------------------- render
  function render(data, input) {
    els.landing.hidden = true;
    els.results.hidden = false;
    els.newBtn.hidden = false;
    els.steps.innerHTML = "";
    els.rail.innerHTML = "";
    const name = input.file ? input.file.name : input.sample;
    els.railTime.textContent = `${name} · ${data.size[0]}×${data.size[1]} · ${data.total_time.toFixed(2)} s`;

    data.steps.forEach(step => {
      els.steps.append(renderStep(step));
      els.rail.append(h("li", { class: step.novel ? "ours" : null, "data-id": step.id },
        h("a", { href: `#step-${step.id}` },
          h("span", { class: "num" }, String(step.number).padStart(2, "0")),
          h("span", {}, step.title),
          step.novel ? h("span", { class: "dot", title: "Our addition" }) : null)));
    });

    setupObserver();
    window.scrollTo({ top: 0 });
    requestAnimationFrame(() => els.steps.firstElementChild?.classList.add("in"));
  }

  function renderStep(step) {
    const sec = h("section", { class: "step" + (step.novel ? " novel" : ""), id: `step-${step.id}` },
      h("div", { class: "step-head" },
        h("span", { class: "step-num" }, `STEP ${String(step.number).padStart(2, "0")}`)),
      h("h2", {}, step.title));

    if (step.layout === "hero") {
      sec.append(h("div", { class: "hero" }, figure(step.images[0])));
    } else if (step.layout === "final") {
      sec.append(renderFinal(step));
    } else {
      const n = step.images.length;
      sec.append(h("div", { class: "grid" + (n === 2 ? " cols-2" : "") }, step.images.map(figure)));
    }

    if (step.legend) {
      sec.append(h("ul", { class: "legend" }, step.legend.map(l =>
        h("li", {}, h("i", { style: `background: rgb(${l.rgb.join(",")})` }), l.label))));
    }

    if (step.swatches) {
      sec.append(h("div", { class: "swatches" }, step.swatches.map(s =>
        h("div", { class: "swatch" + (s.final ? " final" : "") },
          h("div", { class: "chip", style: `background: rgb(${s.rgb.join(",")})` }),
          h("div", { class: "meta" }, h("b", {}, s.label), h("span", {}, `rgb(${s.rgb.join(", ")})`))))));
    }

    if (step.compare && step.layout !== "final") {
      const alt = step.compare.left_alt ? { left: step.compare.left_alt, right: step.compare.right_alt } : null;
      sec.append(compareBlock("Comparison", step.compare, alt ? { label: ["Images", "Blown-out pixels"], data: alt } : null));
    }

    if (step.stats?.length) {
      sec.append(h("dl", { class: "stats" }, step.stats.map(s =>
        h("div", {}, h("dt", {}, s.label), h("dd", {}, s.value)))));
    }
    return sec;
  }

  function renderFinal(step) {
    const wrap = h("div", {});
    wrap.append(compareBlock("Before / after", step.compare,
      step.compare_alt ? { label: ["Input vs final", "Proposal vs ours"], data: step.compare_alt } : null,
      "slider"));
    if (step.metrics) wrap.append(renderMetrics(step.metrics));
    wrap.append(h("div", { class: "final-actions" },
      h("a", { class: "btn", href: step.download, download: "restored.png" }, "Download result (PNG)"),
      h("button", { class: "btn btn-ghost", type: "button", onclick: () => window.scrollTo({ top: 0 }) }, "Back to top")));
    return wrap;
  }

  /** SNR (or similar) scores: one bar per method, ours highlighted. */
  function renderMetrics(m) {
    const vals = m.items.map(i => i.value);
    const max = Math.max(...vals, 0) || 1;
    const fmt = v => `${v.toFixed(2)} ${m.unit}`;
    const sign = m.delta >= 0 ? "+" : "−";
    return h("div", { class: "metrics" },
      h("div", { class: "compare-bar" },
        h("span", { class: "compare-title" }, m.title),
        h("span", { class: "metrics-delta" + (m.delta >= 0 ? " up" : " down") },
          `${sign}${Math.abs(m.delta).toFixed(2)} ${m.unit} vs original method`)),
      h("div", { class: "metric-rows" }, m.items.map(i =>
        h("div", { class: "metric-row" + (i.ours ? " ours" : "") },
          h("span", { class: "metric-label" }, i.label),
          h("div", { class: "metric-track" },
            h("div", { class: "metric-bar", style: `width: ${Math.max(0, i.value) / max * 100}%` })),
          h("span", { class: "metric-value" }, fmt(i.value))))),
      h("p", { class: "metrics-note" }, m.note));
  }

  function figure(img) {
    return h("figure", {},
      h("img", { src: img.src, alt: img.label, loading: "lazy", onclick: () => openLightbox(img) }),
      h("figcaption", {}, img.label));
  }

  /**
   * Left/right comparison with two view modes: side by side, or a draggable split slider.
   * `alt` optionally adds a second pair of images behind a toggle.
   */
  function compareBlock(title, pair, alt, mode = "side") {
    let current = pair;
    let pos = 50;
    const body = h("div", {});

    const draw = () => {
      body.innerHTML = "";
      body.append(mode === "side" ? sideBySide(current) : slider(current));
    };

    const sideBySide = p => h("div", { class: "side" },
      [p.left, p.right].map((img, i) => h("figure", {},
        h("img", { src: img.src, alt: img.label, onclick: () => openLightbox(img) }),
        h("span", { class: "tag " + (i ? "r" : "l") }, img.label))));

    const slider = p => {
      const top = h("div", { class: "top" }, h("img", { src: p.left.src, alt: p.left.label }));
      const handle = h("div", { class: "handle" });
      const box = h("div", { class: "slider", role: "slider", tabindex: "0",
          "aria-label": `${p.left.label} versus ${p.right.label}`, "aria-valuemin": "0", "aria-valuemax": "100" },
        h("img", { src: p.right.src, alt: p.right.label }),
        top, handle,
        h("span", { class: "tag l" }, p.left.label),
        h("span", { class: "tag r" }, p.right.label));
      const set = v => {
        pos = Math.min(100, Math.max(0, v));
        top.style.clipPath = `inset(0 ${100 - pos}% 0 0)`;
        handle.style.left = pos + "%";
        box.setAttribute("aria-valuenow", Math.round(pos));
      };
      const fromEvent = e => {
        const r = box.getBoundingClientRect();
        set(((e.clientX - r.left) / r.width) * 100);
      };
      box.addEventListener("pointerdown", e => { box.setPointerCapture(e.pointerId); fromEvent(e); });
      box.addEventListener("pointermove", e => { if (box.hasPointerCapture(e.pointerId)) fromEvent(e); });
      box.addEventListener("keydown", e => {
        if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
          e.preventDefault(); e.stopPropagation();
          set(pos + (e.key === "ArrowLeft" ? -5 : 5));
        }
      });
      set(pos);
      return box;
    };

    const seg = (labels, initial, onPick) => {
      const btns = labels.map((l, i) => h("button", { type: "button", class: i === initial ? "on" : null,
        onclick: () => { btns.forEach(b => b.classList.remove("on")); btns[i].classList.add("on"); onPick(i); } }, l));
      return h("div", { class: "seg" }, btns);
    };

    const controls = h("div", { class: "controls" });
    if (alt) controls.append(seg(alt.label, 0, i => { current = i ? alt.data : pair; draw(); }));
    controls.append(seg(["Side by side", "Slider"], mode === "side" ? 0 : 1, i => { mode = i ? "slider" : "side"; draw(); }));

    draw();
    return h("div", { class: "compare" },
      h("div", { class: "compare-bar" }, h("span", { class: "compare-title" }, title), controls),
      body);
  }

  // ---------------------------------------------------------------- scroll behaviour
  function setupObserver() {
    observer?.disconnect();
    observer = new IntersectionObserver(entries => {
      for (const e of entries) {
        if (e.isIntersecting) e.target.classList.add("in");
      }
    }, { threshold: 0.12 });
    els.steps.querySelectorAll(".step").forEach(s => observer.observe(s));
    updateActive();
  }

  function sections() { return [...els.steps.querySelectorAll(".step")]; }

  function currentIndex() {
    const mid = window.innerHeight * 0.35;
    let idx = 0;
    sections().forEach((s, i) => { if (s.getBoundingClientRect().top <= mid) idx = i; });
    return idx;
  }

  function updateActive() {
    if (els.results.hidden) return;
    const idx = currentIndex();
    [...els.rail.children].forEach((li, i) => li.classList.toggle("active", i === idx));
  }

  function updateProgress() {
    const max = document.documentElement.scrollHeight - window.innerHeight;
    els.progress.style.width = (els.results.hidden || max <= 0) ? "0" : `${(window.scrollY / max) * 100}%`;
  }

  window.addEventListener("scroll", () => { updateActive(); updateProgress(); }, { passive: true });

  function go(delta) {
    const list = sections();
    if (!list.length) return;
    const i = Math.min(list.length - 1, Math.max(0, currentIndex() + delta));
    list[i].scrollIntoView({ behavior: "smooth", block: "start" });
  }

  document.addEventListener("keydown", e => {
    if (e.target.closest("input, textarea, select")) return;
    if (!els.lightbox.hidden) { if (e.key === "Escape") closeLightbox(); return; }
    if (e.key === "Escape") { openDrawer(false); return; }
    if (els.results.hidden || els.drawer.classList.contains("open")) return;
    if (["ArrowRight", "PageDown", "j"].includes(e.key)) { e.preventDefault(); go(1); }
    if (["ArrowLeft", "PageUp", "k"].includes(e.key)) { e.preventDefault(); go(-1); }
  });

  // ---------------------------------------------------------------- lightbox & toast
  function openLightbox(img) {
    els.lightboxImg.src = img.src;
    els.lightboxCap.textContent = img.label;
    els.lightbox.hidden = false;
  }
  function closeLightbox() { els.lightbox.hidden = true; els.lightboxImg.src = ""; }
  els.lightbox.addEventListener("click", closeLightbox);

  let toastTimer;
  function toast(msg) {
    els.toast.textContent = msg;
    els.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { els.toast.hidden = true; }, 5000);
  }
})();
