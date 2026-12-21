(() => {
  const API = document.body.dataset.api;
  const HISTORY_KEY = "riwayat-cek-bukti-qris";
  const HISTORY_MAX = 20;
  const $ = (id) => document.getElementById(id);
  const dropzone = $("dropzone"), input = $("file"), submit = $("submit");
  let picked = null;

  const ICONS = {
    ok: '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><path d="m5 12 5 5 9-10"/></svg>',
    bad: '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><path d="M12 7v6m0 4h.01"/></svg>',
  };

  // ---------------------------------------------------------------- pilih file
  function setFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    picked = file;
    $("picked-img").src = URL.createObjectURL(file);
    $("picked-name").textContent = file.name || "gambar-tempel.png";
    $("picked-meta").textContent = `${(file.size / 1024).toFixed(0)} KB · ${file.type.replace("image/", "").toUpperCase()}`;
    dropzone.querySelector(".dz-empty").hidden = true;
    dropzone.querySelector(".dz-filled").hidden = false;
    submit.disabled = submit.dataset.blocked === "1";
  }
  dropzone.addEventListener("click", () => input.click());
  dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => setFile(input.files[0]));
  ["dragenter", "dragover"].forEach((t) => dropzone.addEventListener(t, (e) => { e.preventDefault(); dropzone.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((t) => dropzone.addEventListener(t, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); }));
  dropzone.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
  document.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) setFile(item.getAsFile());
  });

  // ---------------------------------------------------------------- periksa
  function show(state) {
    $("result-empty").hidden = state !== "empty";
    $("result-loading").hidden = state !== "loading";
    $("result").hidden = state !== "done";
    $("result-error").hidden = state !== "error";
  }

  submit.addEventListener("click", async () => {
    if (!picked) return;
    const form = new FormData();
    form.append("file", picked, picked.name || "gambar.png");
    submit.disabled = true;
    show("loading");
    try {
      const res = await fetch(API, { method: "POST", body: form });
      const data = await res.json().catch(() => ({ error: `Server error (${res.status})` }));
      if (!res.ok) throw new Error(data.error || `Server error (${res.status})`);
      render(data);
      saveHistory(data, picked.name || "gambar-tempel");
    } catch (err) {
      $("result-error").textContent = err.message;
      show("error");
    } finally {
      submit.disabled = false;
    }
  });

  function render(d) {
    const fake = d.label === "PALSU";
    const primary = d.models[0];
    const tone = fake ? "bad" : "ok";
    $("verdict").className = `verdict ${tone}`;
    $("verdict-icon").innerHTML = ICONS[tone];
    $("verdict-label").textContent = d.label;
    $("conf-text").textContent = `${Math.round(d.confidence * 100)}%`;
    const bar = $("conf-bar");
    bar.className = `${tone}-fill`;
    bar.style.width = "0";
    requestAnimationFrame(() => { bar.style.width = `${Math.max(3, d.confidence * 100)}%`; });

    $("score-text").textContent = `P = ${primary.p_tampered.toFixed(3)} · τ* = ${primary.threshold.toFixed(3)}`;
    $("scale-thr").style.left = `${primary.threshold * 100}%`;
    const dot = $("scale-dot");
    dot.style.background = fake ? "var(--bad)" : "var(--ok)";
    dot.style.left = `${primary.p_tampered * 100}%`;

    $("fact-res").textContent = `${d.image.width}×${d.image.height} ${d.image.format}`;
    $("fact-kernel").textContent = `k = ${d.image.kernel}`;
    $("fact-time").textContent = `${d.seconds.toFixed(2)} s`;
    $("fact-agree").textContent = d.agreement;

    const notes = [];
    if (d.image.format !== "JPEG") notes.push(`Gambar berformat ${d.image.format}; data latih model berupa JPEG, jadi hasil untuk format ini belum teruji.`);
    if (d.confidence < 0.2) notes.push("Skor sangat dekat dengan ambang. Periksa manual dan cocokkan dengan mutasi rekening.");
    $("format-note").hidden = notes.length === 0;
    $("format-note").textContent = notes.join(" ");

    $("view-original").src = d.views.original;
    $("view-ela").src = d.views.ela;
    $("view-gradcam").src = d.views.gradcam;
    $("cam-caption").innerHTML = d.has_cam
      ? "<strong>Grad-CAM</strong> Merah/kuning = area yang paling mendorong keputusan ke arah PALSU. Baca bersama ELA, bukan sebagai lokasi editan yang pasti."
      : "<strong>Grad-CAM</strong> Tidak ada area yang mendorong keputusan ke arah PALSU, jadi peta panasnya kosong.";
    // di HP satu panel saja (Grad-CAM kalau ada isinya), di layar lebar tiga panel berdampingan
    if (window.innerWidth < 560) selectView(d.has_cam ? "gradcam" : "ela");
    $("views").hidden = false;
    show("done");
    if (window.innerWidth < 860) $("result-card").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ---------------------------------------------------------------- tab tampilan
  function selectView(view) {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === view));
    document.querySelector(".panels").dataset.mode = view;
  }
  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => selectView(tab.dataset.view)));
  const lightbox = $("lightbox");
  document.querySelectorAll(".panels img").forEach((img) => img.addEventListener("click", () => {
    lightbox.querySelector("img").src = img.src;
    lightbox.hidden = false;
  }));
  lightbox.addEventListener("click", () => { lightbox.hidden = true; });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") lightbox.hidden = true; });

  // ---------------------------------------------------------------- riwayat (localStorage)
  function readHistory() {
    try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; } catch { return []; }
  }
  function writeHistory(items) {
    try { localStorage.setItem(HISTORY_KEY, JSON.stringify(items)); return true; } catch { return false; }
  }
  function saveHistory(d, name) {
    const items = readHistory();
    items.unshift({ name, label: d.label, confidence: d.confidence, p: d.models[0].p_tampered,
                    threshold: d.models[0].threshold, thumb: d.thumb, at: new Date().toISOString() });
    let trimmed = items.slice(0, HISTORY_MAX);
    while (trimmed.length && !writeHistory(trimmed)) trimmed = trimmed.slice(0, -1); // kuota penuh
    renderHistory();
  }
  function renderHistory() {
    const items = readHistory();
    const list = $("history");
    list.innerHTML = "";
    items.forEach((it) => {
      const li = document.createElement("li");
      const tone = it.label === "PALSU" ? "bad" : "ok";
      const when = new Date(it.at).toLocaleString("id-ID", { dateStyle: "medium", timeStyle: "short" });
      li.innerHTML = `<img alt=""><div><p class="h-name"></p><span class="pill ${tone}">${it.label}</span>
        <p class="h-meta">Keyakinan ${Math.round(it.confidence * 100)}% · P ${it.p.toFixed(2)}</p><p class="h-meta">${when}</p></div>`;
      li.querySelector("img").src = it.thumb;
      li.querySelector(".h-name").textContent = it.name;
      list.appendChild(li);
    });
    $("history-empty").hidden = items.length > 0;
    $("clear-history").hidden = items.length === 0;
  }
  $("clear-history").addEventListener("click", () => {
    if (confirm("Hapus semua riwayat pemeriksaan di browser ini?")) { localStorage.removeItem(HISTORY_KEY); renderHistory(); }
  });
  renderHistory();
})();
