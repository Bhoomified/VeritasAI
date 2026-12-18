/* VeritasAI front-end – no inline scripts (strict CSP), no third-party code. */
(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

  // Geometry from data attributes (CSP forbids inline style attributes; CSSOM writes are allowed).
  function applyGeometry(root = document) {
    $$("[data-w]", root).forEach((el) => { el.style.width = el.dataset.w + "%"; });
    $$("[data-left]", root).forEach((el) => { el.style.left = el.dataset.left + "%"; });
    $$("[data-h]", root).forEach((el) => { el.style.height = el.dataset.h + "%"; });
    $$("[data-flex]", root).forEach((el) => { el.style.flex = el.dataset.flex + " 1 0"; });
  }

  function nav() {
    const t = $("[data-nav-toggle]"), links = $("#nav-links");
    if (!t || !links) return;
    t.addEventListener("click", () => {
      const open = links.classList.toggle("open");
      t.setAttribute("aria-expanded", String(open));
    });
  }

  // Confirmation for destructive forms: <form data-confirm="...">
  function confirms() {
    $$("form[data-confirm]").forEach((f) => f.addEventListener("submit", (e) => {
      if (!window.confirm(f.dataset.confirm)) e.preventDefault();
    }));
  }

  function autosubmit() {
    $$("[data-autosubmit]").forEach((el) => el.addEventListener("change", () => el.form && el.form.submit()));
  }

  function fmtBytes(n) {
    const u = ["B", "KB", "MB", "GB"]; let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return (i ? n.toFixed(1) : n) + " " + u[i];
  }

  // Upload workspace: drag & drop, local preview, metadata, real upload progress (XHR bytes sent).
  function uploader() {
    const form = $("#upload-form");
    if (!form) return;
    const zone = $("#dropzone"), input = $("input[type=file]", form), preview = $("#preview"), video = $("#preview video");
    const meta = $("#file-meta"), btn = $("#analyse-btn"), bar = $("#upload-bar"), barWrap = $("#upload-progress");
    const status = $("#upload-status"), errors = $("#client-errors"), maxMb = Number(form.dataset.maxMb || 100);
    const allowed = (form.dataset.ext || "").split(",").filter(Boolean);
    let objectUrl = null;
    let rows = [];

    function showError(msg) { errors.textContent = msg; errors.hidden = !msg; }
    function render() {
      meta.textContent = "";
      rows.forEach(([k, v]) => {
        const dt = document.createElement("dt"); dt.textContent = k;
        const dd = document.createElement("dd"); dd.textContent = v;
        meta.append(dt, dd);
      });
    }
    function select(file) {
      showError("");
      if (!file) return;
      const ext = "." + (file.name.split(".").pop() || "").toLowerCase();
      if (allowed.length && !allowed.includes(ext)) { showError("Unsupported format " + ext + "."); btn.disabled = true; return; }
      const image = preview.querySelector("img");
      const still = [".jpg", ".jpeg", ".png"].includes(ext);
      const limit = still ? Number(form.dataset.imageMb) : maxMb;
      if (file.size > limit * 1024 * 1024) { showError("File is larger than " + limit + " MB."); btn.disabled = true; return; }
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      objectUrl = URL.createObjectURL(file);   // local preview only – nothing leaves the browser until "Analyse"
      video.hidden = still;
      image.hidden = !still;
      video.removeAttribute("src");
      image.removeAttribute("src");
      (still ? image : video).src = objectUrl;
      preview.classList.add("show");
      rows = [["File", file.name], ["Size", fmtBytes(file.size)], ["Type", file.type || "unknown"]];
      image.onload = () => {
        rows.push(["Dimensions", image.naturalWidth + " × " + image.naturalHeight]);
        render();
      };
      video.onloadedmetadata = () => {
        rows.push(["Duration", video.duration ? video.duration.toFixed(1) + " s" : "unknown"],
                  ["Resolution", video.videoWidth ? video.videoWidth + " × " + video.videoHeight : "unknown"]);
        render();
      };
      render();
      btn.disabled = false;
    }
    zone.addEventListener("click", () => input.click());
    zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    input.addEventListener("change", () => select(input.files[0]));
    ["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("over"); }));
    ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("over"); }));
    zone.addEventListener("drop", (e) => {
      const f = e.dataTransfer.files[0];
      if (f) { const dt = new DataTransfer(); dt.items.add(f); input.files = dt.files; select(f); }
    });
    form.addEventListener("submit", (e) => {
      if (!window.XMLHttpRequest || !input.files.length) return;   // normal POST fallback
      e.preventDefault();
      btn.disabled = true; barWrap.hidden = false; status.textContent = "Uploading…";
      const xhr = new XMLHttpRequest();
      xhr.open("POST", form.action);
      xhr.setRequestHeader("X-Requested-With", "XMLHttpRequest");
      xhr.upload.onprogress = (ev) => {
        if (!ev.lengthComputable) return;
        const p = Math.round((ev.loaded / ev.total) * 100);
        bar.style.width = p + "%";
        status.textContent = p < 100 ? "Uploading… " + p + "%" : "Upload complete – validating on the server…";
      };
      xhr.onload = () => {
        let data = {};
        try { data = JSON.parse(xhr.responseText); } catch (_) { /* non-JSON error page */ }
        if (xhr.status === 200 && data.ok) { window.location.assign(data.redirect); return; }
        btn.disabled = false; barWrap.hidden = true; status.textContent = "";
        showError((data.errors || ["Upload failed (HTTP " + xhr.status + ")."]).join(" "));
      };
      xhr.onerror = () => { btn.disabled = false; barWrap.hidden = true; showError("Network error during upload."); };
      xhr.send(new FormData(form));
    });
  }

  // Live analysis progress: polls the server's REAL stage (no simulated progress).
  function poller() {
    const el = $("[data-status-url]");
    if (!el) return;
    const url = el.dataset.statusUrl;
    let delay = 900;
    function tick() {
      fetch(url, { credentials: "same-origin", headers: { Accept: "application/json" } })
        .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
        .then((d) => {
          $$("[data-stage]").forEach((li) => {
            const ix = Number(li.dataset.stage);
            li.classList.toggle("done", ix < d.stage_index);
            li.classList.toggle("current", ix === d.stage_index);
            const log = d.stage_log.find((s) => s.stage === li.dataset.key);
            const t = $(".t", li);
            if (t && log) t.textContent = (log.t_ms / 1000).toFixed(2) + " s";
          });
          const lbl = $("#stage-label");
          if (lbl) lbl.textContent = d.stage_label;
          if (d.done) { window.location.reload(); return; }
          delay = Math.min(delay * 1.15, 3000);
          setTimeout(tick, delay);
        })
        .catch(() => setTimeout(tick, 4000));
    }
    setTimeout(tick, delay);
  }

  document.addEventListener("DOMContentLoaded", () => {
    $$("[data-evidence]").forEach((panel) => {
      const view = $("[data-layer-image]", panel);
      const status = $("[data-layer-status]", panel);
      view.onerror = () => { status.textContent = "Layer unavailable. Check the image and model version."; };
      $$("[data-layer]", panel).forEach((button) => button.addEventListener("click", () => {
        view.alt = button.textContent;
        view.src = button.dataset.layer;
        status.textContent = button.textContent;
        $$("[data-layer]",panel).forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
      }));
    });
    applyGeometry(); nav(); confirms(); autosubmit(); uploader(); poller();
  });
})();
