/* LA-CT Web: JavaScript thuần, một tệp cho mọi trang. */
"use strict";

(() => {
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const SPRITE = "/api/samples/thumbs.webp";

  /** Mọi lệnh gọi API đều đi qua đây: thêm header để ngrok không chèn trang cảnh báo. */
  async function api(url, options = {}) {
    const res = await fetch(url, { ...options, headers: { "ngrok-skip-browser-warning": "1", ...options.headers } });
    const isJson = (res.headers.get("content-type") || "").includes("json");
    const body = isJson ? await res.json() : null;
    if (!res.ok) {
      const err = new Error(body?.error?.message || "Hệ thống gặp lỗi. Hãy thử lại sau ít phút.");
      Object.assign(err, { status: res.status, info: body?.error || {} });
      throw err;
    }
    return body;
  }

  function showError(box, err) {
    // Lỗi mạng của fetch là TypeError, không có mã HTTP
    box.textContent = err.status ? err.message : "Không kết nối được. Kiểm tra mạng rồi thử lại.";
    const link = err.info?.run_url ? [err.info.run_url, "Xem lần chạy đó"]
      : err.info?.guide_url ? [err.info.guide_url, "Cách lấy đúng tệp"] : null;
    if (link) {
      const a = document.createElement("a");
      [a.href, a.textContent] = link;
      box.append(" ", a);
    }
    box.hidden = false;
  }

  /** Cắt đúng ô trong ảnh ghép 10×10. */
  function paintThumb(el, index) {
    el.style.backgroundImage = `url(${SPRITE})`;
    el.style.backgroundPosition = `${((index % 10) / 9) * 100}% ${(Math.floor(index / 10) / 9) * 100}%`;
  }

  // ---------- Trang chạy thử ----------
  function initIndex(form) {
    const grid = $("#grid"), filter = $("#patient-filter"), showAll = $("#show-all");
    const file = $("#file"), angleBox = $("#angle-box"), runBtn = $("#run"), error = $("#form-error");
    const picked = $("#picked"), pickedThumb = $("#picked-thumb"), fileName = $("#file-name");
    const radios = $$("input[name=sample_id]", grid);
    let sending = false;

    $$(".thumb[data-index]", grid).forEach((el) => paintThumb(el, Number(el.dataset.index)));

    const chosen = () => radios.find((r) => r.checked);
    const angle = () => $("input[name=npy_angle]:checked", form);

    function refresh() {
      const radio = chosen(), f = file.files[0];
      pickedThumb.hidden = !radio;
      if (radio) paintThumb(pickedThumb, Number(radio.dataset.index));
      picked.textContent = radio ? radio.dataset.label : f ? f.name : "Chưa chọn lát nào";
      fileName.textContent = f ? f.name : "Chưa chọn tệp";
      const needAngle = !radio && f && !angleBox.hidden && !angle();
      if (needAngle) picked.textContent = "Hãy chọn góc quét 90° hoặc 120°";
      runBtn.disabled = sending || !(radio || f) || Boolean(needAngle);
      runBtn.textContent = sending ? "Đang gửi…" : "Chạy thử";
    }

    function expand() {
      grid.classList.add("expanded");
      showAll.hidden = true;
    }

    function applyFilter() {
      $$(".tile", grid).forEach((t) => { t.hidden = Boolean(filter.value) && t.dataset.patient !== filter.value; });
      if (filter.value) expand();
    }

    grid.addEventListener("change", () => {
      file.value = "";                      // chọn lát thì bỏ tệp, mỗi lần chỉ chạy một đầu vào
      angleBox.hidden = true;
      error.hidden = true;
      refresh();
    });
    filter.addEventListener("change", applyFilter);
    showAll.addEventListener("click", expand);

    $("#random").addEventListener("click", () => {
      const pool = radios.filter((r) => !r.closest(".tile").hidden && !r.checked);
      if (!pool.length) return;
      expand();
      const radio = pool[Math.floor(Math.random() * pool.length)];
      radio.checked = true;
      radio.dispatchEvent(new Event("change", { bubbles: true }));
      radio.closest(".tile").scrollIntoView({ block: "center" });
    });

    file.addEventListener("change", () => {
      const f = file.files[0];
      error.hidden = true;
      if (f) {
        radios.forEach((r) => { r.checked = false; });
        const maxMb = Number(form.dataset.maxMb);
        if (f.size > maxMb * 1024 * 1024) {
          file.value = "";
          showError(error, { status: 413, message: `Tệp vượt quá ${maxMb} MB.` });
        }
      }
      const isNpy = Boolean(file.files[0] && /\.npy$/i.test(f.name));
      angleBox.hidden = !isNpy;
      $$("input[name=npy_angle]", form).forEach((r) => { r.checked = false; });
      // Điền sẵn góc nếu tên tệp kết thúc bằng _90 hoặc _120; không đoán từ dữ liệu
      const hint = isNpy && f.name.match(/_(90|120)\.npy$/i);
      if (hint) $(`input[name=npy_angle][value="${hint[1]}"]`, form).checked = true;
      refresh();
    });
    angleBox.addEventListener("change", refresh);

    form.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      if (sending || runBtn.disabled) return;
      const data = new FormData();
      const radio = chosen();
      if (radio) data.set("sample_id", radio.value);
      else {
        data.set("file", file.files[0]);
        if (!angleBox.hidden && angle()) data.set("npy_angle", angle().value);
      }
      sending = true;
      error.hidden = true;
      refresh();
      try {
        location.href = (await api("/api/runs", { method: "POST", body: data })).url;
      } catch (err) {
        sending = false;
        // Tệp .npy bị đổi đuôi: máy chủ nhận ra và hỏi góc
        if (err.info?.code === "ANGLE_REQUIRED") angleBox.hidden = false;
        refresh();
        showError(error, err);
      }
    });

    // Bấm nút quay lại của trình duyệt: trang có thể được khôi phục nguyên trạng thái "Đang gửi…"
    window.addEventListener("pageshow", () => { sending = false; refresh(); });
    refresh();
  }

  // ---------- Trang kết quả ----------
  function initRun(stateEl) {
    let run = JSON.parse(stateEl.textContent);
    const statusBox = $("#status"), statusText = $("#status-text"), progress = $("#progress"), error = $("#run-error");
    const finished = () => ["done", "partial", "failed"].includes(run.status);
    const num = (v, digits) => v.toFixed(digits).replace(".", ",");
    const started = Date.now();
    let timer = 0, offline = false, gone = false;

    function setShot(btn, url, waitText) {
      if (url && btn.dataset.url !== url) {
        btn.dataset.url = url;
        const img = new Image();
        img.alt = btn.dataset.alt;
        img.src = url;
        btn.replaceChildren(img);
        btn.disabled = false;
      } else if (!url && !btn.dataset.url) {
        $(".wait", btn).textContent = waitText;
      }
    }

    function render() {
      // Ảnh dùng chung (ảnh gốc, sinogram) và ảnh của từng phương pháp
      const urls = { ...run.images };
      const failed = {};
      for (const r of run.results) {
        const key = `${r.angle}_${r.method}`;
        if (r.image) urls[key] = r.image;
        if (r.error_image) urls[`${key}_err`] = r.error_image;
        if (r.status === "failed") failed[key] = r.error || "Lỗi";
      }
      $$(".shot").forEach((btn) => {
        const slot = btn.dataset.slot;
        const why = failed[slot.replace(/_err$/, "").replace("sino_solar", "solar")];
        // Ảnh gốc xuất hiện ở cả hai góc nên điền theo từng nút, không tra theo slot
        setShot(btn, urls[slot], why || (finished() ? "Không có" : "Đang chờ"));
      });

      for (const r of run.results) {
        const row = $(`[data-row="${r.angle}_${r.method}"]`);
        const cell = (name) => $(`[data-metric="${name}"]`, row);
        for (const [name, digits] of [["psnr", 2], ["ssim", 4], ["rmse", 4]]) {
          const td = cell(name);
          if (!td) continue;
          td.textContent = r[name] == null ? "–" : num(r[name], digits);
          const best = r.best.includes(name);
          td.classList.toggle("best", best);
          if (best) {
            const mark = document.createElement("span");
            mark.className = "sr-only";
            mark.textContent = " (tốt nhất)";
            td.append(mark);
          }
        }
        const td = cell("time");
        td.textContent = r.seconds == null ? (r.error || "–")
          : r.seconds < 0.1 ? `${num(r.seconds * 1000, 0)} mili giây` : `${num(r.seconds, 2)} giây`;
        if (r.device) {
          const small = document.createElement("small");
          small.textContent = r.device;
          td.append(small);
        }
      }
      if (finished()) $$("[data-metric]").forEach((td) => { if (td.textContent === "…") td.textContent = "–"; });

      progress.value = run.completed;
      statusBox.hidden = finished() && !gone;
      statusText.textContent = gone ? "Lần chạy này đã bị xóa."
        : offline ? "Mất kết nối. Đang thử lại…"
        : run.status === "queued"
          ? (run.worker_ready ? `Bạn đang ở vị trí thứ ${run.queue_position}` : "Mô hình đang khởi động, xin chờ một chút")
          : `${run.completed}/${run.expected} kết quả đã xong`;
      error.hidden = !run.error;
      if (run.error) error.textContent = run.error.message;
    }

    // Hỏi trạng thái: 1,5 giây một lần trong 15 giây đầu, sau đó 4 giây; dừng khi xong hoặc tab bị ẩn
    function schedule() {
      clearTimeout(timer);
      if (finished() || gone || document.hidden) return;
      timer = setTimeout(poll, Date.now() - started < 15000 && !offline ? 1500 : 4000);
    }

    async function poll() {
      clearTimeout(timer);
      try {
        run = await api(`/api/runs/${run.id}`);
        offline = false;
      } catch (err) {
        gone = err.status === 404;
        offline = !gone;
      }
      render();
      schedule();
    }

    document.addEventListener("visibilitychange", () => { if (!document.hidden && !finished() && !gone) poll(); });
    window.addEventListener("online", () => { if (!finished() && !gone) poll(); });
    render();
    schedule();

    $("#copy-link").addEventListener("click", async (ev) => {
      const btn = ev.currentTarget;
      const url = location.origin + run.url;
      try {
        await navigator.clipboard.writeText(url);
        btn.textContent = "Đã sao chép";
        setTimeout(() => { btn.textContent = "Sao chép link"; }, 2000);
      } catch {
        window.prompt("Sao chép link này:", url);   // trình duyệt không cho ghi bộ nhớ tạm
      }
    });
    initViewer(() => run, num);
  }

  /** Xem toàn màn hình; lật qua lại trong cùng nhóm mà vẫn giữ vị trí đang phóng to. */
  function initViewer(getRun, num) {
    const dlg = $("#viewer"), stage = $("#viewer-stage"), img = $("#viewer-img"), zoomBtn = $("#viewer-zoom");
    let group = [], pos = 0, zoom = 1, touch = null;

    function fit() {
      const btn = group[pos];
      if (!btn) return;
      const ratio = btn.classList.contains("shot-wide") ? 4 : 1;
      const w = Math.min(stage.clientWidth, stage.clientHeight * ratio) * zoom;
      img.style.width = `${w}px`;
      img.style.height = `${w / ratio}px`;
    }

    function show() {
      const btn = group[pos];
      img.src = btn.dataset.url;
      img.alt = btn.dataset.alt;
      const [angle, method] = btn.dataset.slot.split("_");
      const r = btn.dataset.group.endsWith("-recon")
        && getRun().results.find((x) => String(x.angle) === angle && x.method === method);
      $("#viewer-title").textContent = btn.dataset.caption
        + (r && r.psnr != null ? ` · ${num(r.psnr, 2)} dB` : "");
      $("#viewer-count").textContent = `${pos + 1}/${group.length}`;
      fit();
    }

    function move(step) {
      pos = (pos + step + group.length) % group.length;
      show();
    }

    function setZoom(value) {
      // Giữ tâm khung nhìn khi đổi mức phóng
      const cx = (stage.scrollLeft + stage.clientWidth / 2) / Math.max(stage.scrollWidth, 1);
      const cy = (stage.scrollTop + stage.clientHeight / 2) / Math.max(stage.scrollHeight, 1);
      zoom = value;
      zoomBtn.setAttribute("aria-pressed", String(zoom > 1));
      zoomBtn.textContent = zoom > 1 ? "Vừa màn hình" : "Phóng 3×";
      fit();
      stage.scrollTo({ left: cx * stage.scrollWidth - stage.clientWidth / 2,
        top: cy * stage.scrollHeight - stage.clientHeight / 2, behavior: "instant" });
    }

    $$(".shot").forEach((btn) => btn.addEventListener("click", () => {
      group = $$(`.shot[data-group="${btn.dataset.group}"]`).filter((b) => b.dataset.url);
      pos = group.indexOf(btn);
      dlg.showModal();
      setZoom(1);
      show();
    }));
    $("#viewer-prev").addEventListener("click", () => move(-1));
    $("#viewer-next").addEventListener("click", () => move(1));
    $("#viewer-close").addEventListener("click", () => dlg.close());
    zoomBtn.addEventListener("click", () => setZoom(zoom > 1 ? 1 : 3));
    dlg.addEventListener("keydown", (ev) => {
      // Khi đang phóng to và đứng trong khung ảnh, phím mũi tên dùng để cuộn
      if (zoom > 1 && document.activeElement === stage) return;
      if (ev.key === "ArrowLeft") move(-1);
      if (ev.key === "ArrowRight") move(1);
    });
    // Vuốt ngang để đổi ảnh; khi đang phóng to thì vuốt là di chuyển ảnh
    stage.addEventListener("touchstart", (ev) => {
      touch = zoom === 1 && ev.touches.length === 1 ? [ev.touches[0].clientX, ev.touches[0].clientY] : null;
    }, { passive: true });
    stage.addEventListener("touchend", (ev) => {
      if (!touch) return;
      const dx = ev.changedTouches[0].clientX - touch[0], dy = ev.changedTouches[0].clientY - touch[1];
      if (Math.abs(dx) > 40 && Math.abs(dx) > 1.5 * Math.abs(dy)) move(dx < 0 ? 1 : -1);
      touch = null;
    });
    window.addEventListener("resize", () => { if (dlg.open) fit(); });
  }

  // ---------- Lịch sử ----------
  function initHistory(dlg) {
    const error = $("#confirm-error"), yes = $("#confirm-yes");
    let id = null;
    $$(".delete").forEach((btn) => btn.addEventListener("click", () => {
      id = btn.dataset.id;
      $("#confirm-name").textContent = btn.dataset.name;
      error.hidden = true;
      dlg.showModal();
      $("#confirm-no").focus();
    }));
    $("#confirm-no").addEventListener("click", () => dlg.close());
    yes.addEventListener("click", async () => {
      yes.disabled = true;
      try {
        await api(`/api/runs/${id}`, { method: "DELETE" });
        location.reload();
      } catch (err) {
        if (err.status === 404) location.reload();   // đã bị xóa từ tab khác
        else showError(error, err);
      } finally {
        yes.disabled = false;
      }
    });
  }

  const form = $("#run-form"), state = $("#run-state"), confirmDlg = $("#confirm");
  if (form) initIndex(form);
  if (state) initRun(state);
  if (confirmDlg) initHistory(confirmDlg);
})();
