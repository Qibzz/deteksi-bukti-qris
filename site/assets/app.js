// Deteksi keaslian bukti bayar QRIS — semua pemrosesan di browser.
// ELA: Python (Pyodide) + Pillow, kode identik notebook penelitian (ela.py).
// CNN: ONNX Runtime Web, model hasil konversi seed 1 (paritas diuji terhadap Keras).
(() => {
  const PREVIEW_HEIGHT = 960, DISPLAY_GAIN = 4, MAX_MB = 10;
  const HISTORY_KEY = "riwayat-cek-bukti-qris", HISTORY_MAX = 20;
  const $ = (id) => document.getElementById(id);
  const dropzone = $("dropzone"), input = $("file"), submit = $("submit");
  let picked = null, engine = null;

  const ICONS = {
    ok: '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><path d="m5 12 5 5 9-10"/></svg>',
    bad: '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><path d="M12 7v6m0 4h.01"/></svg>',
  };

  // ---------------------------------------------------------------- mesin (dimuat sekali)
  function setEngine(state, text) {
    $("engine").className = `engine ${state}`;
    $("engine-text").textContent = text;
  }

  async function loadEngine() {
    const t0 = performance.now();
    const meta = await (await fetch("model/model.json")).json();
    ort.env.wasm.numThreads = 1; // hosting biasa tidak mendukung SharedArrayBuffer
    const [py, session, elaCode] = await Promise.all([
      loadPyodide().then(async (p) => { await p.loadPackage(["numpy", "pillow"]); return p; }),
      ort.InferenceSession.create("model/model.onnx", { executionProviders: ["wasm"] }),
      fetch("ela_py.txt").then((r) => r.text()),
    ]);
    py.runPython(elaCode);
    engine = { py, session, meta, preprocess: py.globals.get("preprocess") };
    setEngine("ready", `Mesin siap (${((performance.now() - t0) / 1000).toFixed(1)} s). Model ${meta.name}, τ* = ${meta.threshold.toFixed(3)}.`);
    submit.disabled = !picked;
  }
  loadEngine().catch((err) => {
    console.error(err);
    setEngine("fail", "Mesin gagal dimuat. Periksa koneksi internet lalu muat ulang halaman.");
  });

  // ---------------------------------------------------------------- pilih file
  function setFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    picked = file;
    $("picked-img").src = URL.createObjectURL(file);
    $("picked-name").textContent = file.name || "gambar-tempel.png";
    $("picked-meta").textContent = `${(file.size / 1024).toFixed(0)} KB · ${file.type.replace("image/", "").toUpperCase()}`;
    dropzone.querySelector(".dz-empty").hidden = true;
    dropzone.querySelector(".dz-filled").hidden = false;
    submit.disabled = !engine;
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

  // ---------------------------------------------------------------- inferensi
  async function analyse(file) {
    if (file.size > MAX_MB * 1024 * 1024) throw new Error(`Ukuran file melebihi ${MAX_MB} MB.`);
    const t0 = performance.now();
    const bytes = new Uint8Array(await file.arrayBuffer());
    let out;
    try {
      const pyBytes = engine.py.toPy(bytes);
      const res = engine.preprocess(pyBytes, engine.meta.ela_quality, engine.meta.ela_gain);
      out = res.toJs();
      res.destroy(); pyBytes.destroy();
    } catch (err) {
      console.error(err);
      throw new Error("File bukan gambar yang valid atau formatnya belum didukung.");
    }
    const [elaBytes, width, height, format, kernel] = out;
    if (!["JPEG", "PNG", "WEBP"].includes(format)) throw new Error(`Format ${format} belum didukung. Gunakan JPG, PNG, atau WEBP.`);
    const ela = new Uint8Array(elaBytes);
    const tensor = new ort.Tensor("float32", Float32Array.from(ela), [1, 512, 256, 3]);
    const result = await engine.session.run({ ela: tensor });
    const z = result.logits.data, ti = engine.meta.tampered_index;
    const m = Math.max(z[0], z[1]);
    const e0 = Math.exp(z[0] - m), e1 = Math.exp(z[1] - m);
    const p = (ti === 1 ? e1 : e0) / (e0 + e1);
    const thr = engine.meta.threshold, fake = p >= thr;
    const conf = Math.min(1, Math.max(0, fake ? (p - thr) / (1 - thr) : (thr - p) / thr));
    // Grad-CAM pada aktivasi konvolusi terakhir: L = ReLU(sum_k alpha_k A_k), alpha_k = sum bobot / (u*v)
    const [, K, U, V] = result.last_conv.dims, A = result.last_conv.data, alpha = engine.meta.alpha_sum;
    const cam = new Float32Array(U * V);
    for (let k = 0; k < K; k++) {
      const a = alpha[k] / (U * V), base = k * U * V;
      for (let i = 0; i < U * V; i++) cam[i] += a * A[base + i];
    }
    for (let i = 0; i < cam.length; i++) cam[i] = Math.max(0, cam[i]);
    return { label: fake ? "PALSU" : "ASLI", p, thr, conf, ela, cam, camDims: [U, V], width, height, format, kernel,
             seconds: (performance.now() - t0) / 1000 };
  }

  // ---------------------------------------------------------------- gambar
  function turbo(x) {
    const c = [[0.13572138, 4.6153926, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
               [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
               [0.1066733, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973]];
    return c.map((r) => 255 * Math.min(1, Math.max(0, r[0] + x * (r[1] + x * (r[2] + x * (r[3] + x * (r[4] + x * r[5])))))));
  }

  async function drawViews(file, r) {
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, PREVIEW_HEIGHT / bitmap.height);
    const w = Math.max(1, Math.round(bitmap.width * scale)), h = Math.max(1, Math.round(bitmap.height * scale));
    const orig = $("view-original"); orig.width = w; orig.height = h;
    const octx = orig.getContext("2d"); octx.drawImage(bitmap, 0, 0, w, h);

    const ev = $("view-ela"), ectx = ev.getContext("2d"), img = ectx.createImageData(256, 512);
    for (let i = 0, j = 0; i < r.ela.length; i += 3, j += 4) {
      img.data[j] = Math.min(255, r.ela[i] * DISPLAY_GAIN);
      img.data[j + 1] = Math.min(255, r.ela[i + 1] * DISPLAY_GAIN);
      img.data[j + 2] = Math.min(255, r.ela[i + 2] * DISPLAY_GAIN);
      img.data[j + 3] = 255;
    }
    ectx.putImageData(img, 0, 0);
    ev.style.aspectRatio = `${w} / ${h}`;

    const gv = $("view-gradcam"); gv.width = w; gv.height = h;
    const gctx = gv.getContext("2d"); gctx.drawImage(bitmap, 0, 0, w, h);
    let peak = 0; r.cam.forEach((v) => { peak = Math.max(peak, v); });
    if (peak > 0) {
      const [U, V] = r.camDims, small = document.createElement("canvas");
      small.width = V; small.height = U;
      const sctx = small.getContext("2d"), sd = sctx.createImageData(V, U);
      for (let i = 0; i < U * V; i++) { const g = Math.round(255 * r.cam[i] / peak); sd.data.set([g, g, g, 255], i * 4); }
      sctx.putImageData(sd, 0, 0);
      const big = document.createElement("canvas"); big.width = w; big.height = h;
      const bctx = big.getContext("2d"); bctx.imageSmoothingEnabled = true; bctx.drawImage(small, 0, 0, w, h);
      const heat = bctx.getImageData(0, 0, w, h).data, base = gctx.getImageData(0, 0, w, h);
      for (let j = 0; j < heat.length; j += 4) {
        const v = Math.sqrt(heat[j] / 255), a = 0.8 * v;
        if (a <= 0) continue;
        const [cr, cg, cb] = turbo(v);
        base.data[j] = base.data[j] * (1 - a) + cr * a;
        base.data[j + 1] = base.data[j + 1] * (1 - a) + cg * a;
        base.data[j + 2] = base.data[j + 2] * (1 - a) + cb * a;
      }
      gctx.putImageData(base, 0, 0);
    }
    const thumb = document.createElement("canvas"); thumb.height = 120; thumb.width = Math.max(1, Math.round(w * 120 / h));
    thumb.getContext("2d").drawImage(bitmap, 0, 0, thumb.width, thumb.height);
    bitmap.close();
    return { hasCam: peak > 0, thumb: thumb.toDataURL("image/jpeg", 0.7) };
  }

  // ---------------------------------------------------------------- tampilkan
  function show(state) {
    $("result-empty").hidden = state !== "empty";
    $("result-loading").hidden = state !== "loading";
    $("result").hidden = state !== "done";
    $("result-error").hidden = state !== "error";
  }

  submit.addEventListener("click", async () => {
    if (!picked || !engine) return;
    submit.disabled = true;
    show("loading");
    await new Promise((r) => setTimeout(r, 30)); // beri waktu animasi tampil
    try {
      const r = await analyse(picked);
      const v = await drawViews(picked, r);
      render(r, v);
      saveHistory(r, v.thumb, picked.name || "gambar-tempel");
    } catch (err) {
      $("result-error").textContent = err.message;
      show("error");
    } finally {
      submit.disabled = false;
    }
  });

  function render(r, v) {
    const fake = r.label === "PALSU", tone = fake ? "bad" : "ok";
    $("verdict").className = `verdict ${tone}`;
    $("verdict-icon").innerHTML = ICONS[tone];
    $("verdict-label").textContent = r.label;
    $("conf-text").textContent = `${Math.round(r.conf * 100)}%`;
    const bar = $("conf-bar"); bar.className = `${tone}-fill`; bar.style.width = "0";
    requestAnimationFrame(() => { bar.style.width = `${Math.max(3, r.conf * 100)}%`; });
    $("score-text").textContent = `P = ${r.p.toFixed(3)} · τ* = ${r.thr.toFixed(3)}`;
    $("scale-thr").style.left = `${r.thr * 100}%`;
    const dot = $("scale-dot"); dot.style.background = fake ? "var(--bad)" : "var(--ok)"; dot.style.left = `${r.p * 100}%`;
    $("fact-res").textContent = `${r.width}×${r.height} ${r.format}`;
    $("fact-kernel").textContent = `k = ${r.kernel}`;
    $("fact-time").textContent = `${r.seconds.toFixed(2)} s`;
    $("fact-model").textContent = engine.meta.name;
    const notes = [];
    if (r.format !== "JPEG") notes.push(`Gambar berformat ${r.format}; data latih model berupa JPEG, jadi hasil untuk format ini belum teruji.`);
    if (r.conf < 0.2) notes.push("Skor sangat dekat dengan ambang. Periksa manual dan cocokkan dengan mutasi rekening.");
    $("format-note").hidden = notes.length === 0;
    $("format-note").textContent = notes.join(" ");
    $("cam-caption").innerHTML = v.hasCam
      ? "<strong>Grad-CAM</strong> Merah/kuning = area yang paling mendorong keputusan ke arah PALSU. Baca bersama ELA, bukan sebagai lokasi editan yang pasti."
      : "<strong>Grad-CAM</strong> Tidak ada area yang mendorong keputusan ke arah PALSU, jadi peta panasnya kosong.";
    if (window.innerWidth < 560) selectView(v.hasCam ? "gradcam" : "ela");
    $("views").hidden = false;
    show("done");
    if (window.innerWidth < 860) $("result-card").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function selectView(view) {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === view));
    document.querySelector(".panels").dataset.mode = view;
  }
  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => selectView(tab.dataset.view)));
  const lightbox = $("lightbox");
  document.querySelectorAll(".panels canvas").forEach((c) => c.addEventListener("click", () => {
    lightbox.querySelector("img").src = c.toDataURL("image/png");
    lightbox.querySelector("img").style.imageRendering = c.classList.contains("pixel") ? "pixelated" : "auto";
    lightbox.hidden = false;
  }));
  lightbox.addEventListener("click", () => { lightbox.hidden = true; });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") lightbox.hidden = true; });

  // ---------------------------------------------------------------- riwayat
  function readHistory() { try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; } catch { return []; } }
  function writeHistory(items) { try { localStorage.setItem(HISTORY_KEY, JSON.stringify(items)); return true; } catch { return false; } }
  function saveHistory(r, thumb, name) {
    const items = readHistory();
    items.unshift({ name, label: r.label, confidence: r.conf, p: r.p, threshold: r.thr, thumb, at: new Date().toISOString() });
    let trimmed = items.slice(0, HISTORY_MAX);
    while (trimmed.length && !writeHistory(trimmed)) trimmed = trimmed.slice(0, -1);
    renderHistory();
  }
  function renderHistory() {
    const items = readHistory(), list = $("history");
    list.innerHTML = "";
    items.forEach((it) => {
      const li = document.createElement("li"), tone = it.label === "PALSU" ? "bad" : "ok";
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

  // dipakai uji otomatis: window.__analyse(file) -> hasil mentah
  window.__analyse = async (file) => { const r = await analyse(file); return { label: r.label, p: r.p, kernel: r.kernel }; };
  window.__engineReady = () => !!engine;
})();
