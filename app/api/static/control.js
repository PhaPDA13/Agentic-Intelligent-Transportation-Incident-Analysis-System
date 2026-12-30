/* Dashboard camera controls. All source credentials stay on the server. */
window.TrafficControl = (() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const wizard = $("setupDialog");
  const canvas = $("previewCanvas");
  const ctx = canvas.getContext("2d");
  const statusNames = {
    starting: "Đang mở", loading: "Đang tải AI", paused: "Tạm dừng",
    reconnecting: "Đang kết nối lại", running: "Đang chờ hình",
    stopped: "Đã dừng", stopping: "Đang dừng", ended: "Hết video", error: "Lỗi nguồn"
  };
  const actions = {
    start: "Bắt đầu", stop: "Dừng", pause: "Tạm dừng", resume: "Tiếp tục",
    restart: "Khởi động lại", edit: "Chỉnh sửa", full: "Toàn màn hình"
  };
  const actionIcons = {
    start:"play", resume:"play", pause:"pause", restart:"refresh", stop:"stop", edit:"edit", full:"expand"
  };
  const sourceNames = { video: "Video MP4", webcam: "Webcam", ip: "Camera IP", rtsp: "RTSP" };
  const flags = {
    detection: "detectVehicles", collisions: "detectCollisions", congestion: "detectCongestion",
    stops: "detectStops", use_vlm: "useVlm", loop: "loopVideo"
  };
  let info = { cameras: [], sessions: [] };
  let selection = "", initialized = false, revision = 0;
  let editId, kind, picture, step, roi, quad, drawing, busy = false;
  const pending = new Set();

  async function request(path = "", data, method = "POST") {
    const options = { cache: "no-store" };
    if (data !== undefined) {
      const file = data instanceof File;
      options.method = method;
      options.headers = { "Content-Type": file ? "video/mp4" : "application/json", "X-Traffic-Control": "1" };
      if (method !== "DELETE") options.body = file ? data : JSON.stringify(data);
    }
    const res = await fetch("/api/v1/control" + path, options);
    if (!res.ok) {
      const { detail } = await res.json().catch(() => ({}));
      const message = Array.isArray(detail) ? detail[0]?.msg : detail;
      throw new Error(String(message || "Không thể thực hiện thao tác. Kiểm tra kết nối.").replace(/^Value error, /, ""));
    }
    return path === "/preview" ? res.blob() : res.json();
  }

  function changeSession(value) {
    selection = value;
    $("sessionSelect").value = value;
    state.selectedEventId = state.detailVersion = null;
    state.incidents = [];
    $("detailContainer").textContent = "Chọn một sự kiện trong nhật ký của phiên này.";
    $("chatBox").replaceChildren();
    $("chatInput").value = "";
    for (const id of ["filterSearch", "filterCamera", "filterSeverity", "filterType"]) $(id).value = "";
    previewIncident(null);
    resetFiltersPage();
  }

  async function sync() {
    const version = ++revision;
    const latest = await request();
    if (revision !== version) return;
    const previous = String(info.sessions[0]?.id ?? "");
    info = latest;
    $("monitorTools").hidden = $("openMap").hidden = false;
    $("tryVideo").hidden = !info.operator || !sampleVideo();
    for (const id of ["btnSetup", "emptySetup", "newSession"]) $(id).hidden = !info.operator;
    $("operatorMode").textContent = info.operator ? "Điều hành" : "Chỉ xem";
    $("sourceIntro").textContent = info.operator
      ? "Chọn video MP4, webcam hoặc luồng RTSP/IP để bắt đầu giám sát."
      : "Hình ảnh sẽ xuất hiện khi người điều hành kết nối camera.";
    const now = String(info.sessions[0]?.id ?? "");
    if (!initialized || now !== previous) {
      $("sessionSelect").replaceChildren(new Option("Tất cả lịch sử", ""));
      info.sessions.forEach(({id, name}, index) => {
        $("sessionSelect").add(new Option((index ? "" : "Hiện tại · ") + name, String(id)));
      });
      if (!initialized) selection = now;
      else if (selection === previous) changeSession(now);
      $("sessionSelect").value = selection;
    }
    initialized = true;
  }

  $("sessionSelect").onchange = e => changeSession(e.target.value);
  $("newSession").onclick = () => {
    $("sessionName").value = "Phiên " + new Date().toLocaleString("vi-VN");
    $("sessionMessage").textContent = "";
    $("sessionDialog").showModal();
    $("sessionName").select();
  };
  $("startSession").onclick = async () => {
    const name = $("sessionName").value.trim();
    if (!name) return void ($("sessionMessage").textContent = "Nhập tên phiên.");
    $("startSession").disabled = true;
    try {
      const result = await request("/sessions", {name});
      $("sessionDialog").close();
      await sync();
      if (selection !== String(result.id)) changeSession(String(result.id));
      showToast("Đã mở phiên mới", "Các sự kiện cũ vẫn có trong lịch sử.");
    } catch (e) { $("sessionMessage").textContent = e.message; }
    finally { $("startSession").disabled = false; }
  };

  function describe(cam) {
    return cam.is_live ? "Đang phát" : (statusNames[cam.state] || "Chưa phát");
  }

  async function operate(key, action) {
    if (pending.has(key)) return;
    pending.add(key);
    applyCameraWallLayout();
    try {
      await request("/cameras/" + encodeURIComponent(key) + "/" + action, {});
    } catch (e) { showToast("Chưa thể điều khiển camera", e.message, "high"); }
    finally {
      pending.delete(key);
      await loadCameras();
      setTimeout(loadCameras, 1100);
    }
  }

  function tile(cam, card) {
    const key = cam.camera_id;
    const managed = cam.managed && info.operator;
    const name = card.querySelector(".cam-id-pill span");
    name.textContent = cam.name || key;
    name.title = key;
    if (cam.managed && !cam.is_live) {
      const label = describe(cam);
      card.querySelector('[data-role="livetag"]').textContent = label.toUpperCase();
      card.querySelector('[data-role="placeholder"]').textContent = cam.message || label;
      card.querySelector('[data-role="offlineBanner"]').textContent = (cam.message || label) + " · Khung hình cuối";
    }
    if (cam.detection === false) {
      card.querySelector('[data-role="badge"]').textContent = "Chỉ xem";
      for (const role of ["speed", "count"]) card.querySelector('[data-role="' + role + '"]').textContent = "—";
    }
    let note = card.querySelector(".cam-error");
    if (cam.managed && cam.message && !note) {
      note = document.createElement("p");
      note.className = "cam-error";
      note.setAttribute("role","status");
      card.append(note);
    }
    if (note) {
      note.textContent = cam.message || "";
      note.hidden = !cam.message || !cam.is_live;
    }
    let row = card.querySelector(".cam-actions");
    if (!row) {
      row = document.createElement("div");
      row.className = "cam-actions";
      card.append(row);
    }
    const list = [];
    if (managed) {
      if (["stopped", "ended", "error"].includes(cam.state)) list.push("start", "edit");
      else if (cam.state !== "stopping") {
        if (["running","reconnecting"].includes(cam.state)) list.push("pause");
        if (cam.state === "paused") list.push("resume");
        list.push("restart", "stop");
      }
    }
    if (cam.has_video) list.push("full");
    row.hidden = !list.length;
    const signature = list.join() + pending.has(key);
    if (row.dataset.signature === signature) return;
    row.dataset.signature = signature;
    row.replaceChildren();
    for (const action of list) {
      const btn = document.createElement("button");
      btn.className = "btn-sm";
      btn.dataset.action = action;
      btn.innerHTML = icon(actionIcons[action]);
      btn.append(actions[action]);
      btn.disabled = pending.has(key);
      btn.onclick = async () => {
        if (action === "full") {
          if (document.fullscreenElement) return document.exitFullscreen();
          try { await card.requestFullscreen(); }
          catch { card.querySelector("img").click(); }
        } else if (action === "edit") {
          try {
            await sync();
            const profile = info.cameras.find(c => c.camera_id === key);
            if (profile?.source) openWizard(profile);
          } catch (e) { showToast("Không tải được cấu hình", e.message, "high"); }
        } else await operate(key, action);
      };
      row.append(btn);
    }
  }

  function clearImage(clearPoints = true) {
    picture = null;
    canvas.hidden = true;
    $("previewHint").hidden = false;
    $("wizardNext").disabled = true;
    if (clearPoints) { roi = []; quad = []; $("widthM").value = $("lengthM").value = ""; }
    $("wizardMessage").textContent = "";
  }

  function sourceOptions(type, value = "") {
    kind = type;
    clearImage();
    document.querySelectorAll("#sourceKinds button").forEach(btn => {
      btn.setAttribute("aria-pressed", String(btn.dataset.kind === type));
    });
    const picker = $("sourceValue");
    const choices = type === "video" ? info.videos : type === "webcam"
      ? Array.from({length:10}, (_, i) => String(i))
      : info.streams.filter(s => s.kind === type).map(s => s.name);
    picker.replaceChildren();
    for (const item of choices) picker.add(new Option(type === "webcam" ? "Thiết bị " + item : item, item));
    if (choices.includes(value)) picker.value = value;
    else if (value && choices.length) {
      picker.add(new Option("Nguồn cũ không còn. Chọn nguồn khác", ""), 0);
      picker.value = "";
    }
    if (!choices.length) picker.add(new Option("Chưa có nguồn", ""));
    picker.disabled = !choices.length;
    $("previewBtn").disabled = !picker.value;
    $("uploadBtn").hidden = type !== "video";
    $("loopVideo").closest("label").hidden = type !== "video";
    $("sourceHint").textContent = type === "video" ? "Video trên máy chủ hoặc tệp MP4 tải lên, tối đa 512 MiB."
      : type === "webcam" ? "Chọn số thiết bị trên máy chạy hệ thống. Trình duyệt không sử dụng webcam cá nhân."
      : choices.length ? "Chọn luồng đã đăng ký trên máy chủ. Địa chỉ và mật khẩu được giữ kín."
      : "Quản trị viên cần thêm tên luồng vào CAMERA_STREAMS trong .env và khởi động lại máy chủ.";
  }

  function toggleSettings() {
    const detect = $("detectVehicles").checked;
    for (const id of ["detectStops","detectCollisions","detectCongestion","useVlm"]) $(id).disabled = !detect;
    $("geometry").hidden = !detect || step !== 1;
    $("privacyHint").textContent = !info.model ? "Chưa có models/best.pt. Hiện chỉ xem video."
      : detect && $("useVlm").checked ? "VLM (" + info.provider + ") có thể gửi ảnh sự kiện đến dịch vụ bên ngoài."
      : detect ? "Nhận diện và phân tích sự kiện trên máy chủ." : "Chỉ phát hình ảnh, không tạo sự kiện.";
    paint();
  }

  function showStep(index) {
    step = index;
    ["sourceStep", "configStep", "reviewStep"].forEach((id, i) => $(id).hidden = index !== i);
    wizard.dataset.step = index;
    wizard.querySelectorAll(".steps li").forEach((li, i) => {
      if (index === i) li.setAttribute("aria-current", "step");
      else li.removeAttribute("aria-current");
    });
    $("removeCamera").hidden = !editId || index !== 0;
    $("wizardBack").textContent = index ? "Quay lại" : "Hủy";
    $("wizardNext").textContent = index === 2 ? "Lưu và bắt đầu" : "Tiếp tục";
    $("wizardNext").disabled = !picture;
    $("saveOnly").hidden = index !== 2;
    $("wizardMessage").textContent = "";
    wizard.scrollTop = 0;
    toggleSettings();
  }

  function openWizard(profile = null) {
    if (busy || !info.operator) return;
    editId = profile?.camera_id || null;
    let number = 1;
    while (state.cameras["cam_" + String(number).padStart(2,"0")]) number++;
    const suffix = String(number).padStart(2,"0");
    $("setupLabel").textContent = editId ? "Chỉnh sửa camera" : "Thêm camera";
    $("camId").value = editId || "cam_" + suffix;
    $("camId").disabled = Boolean(editId);
    $("camName").value = profile?.name || "Camera " + suffix;
    for (const id of ["latitude","longitude"]) $(id).value = profile?.[id] ?? "";
    for (const [key, id] of Object.entries(flags)) {
      $(id).checked = profile?.[key] ?? (key !== "use_vlm" && key !== "loop");
    }
    $("detectVehicles").disabled = !info.model;
    if (!info.model) $("detectVehicles").checked = false;
    sourceOptions(profile?.source.kind || "video", profile?.source.value);
    if (profile && $("sourceValue").value === profile.source.value) {
      roi = profile.roi.slice();
      quad = profile.calibration?.points.slice() || [];
      $("widthM").value = profile.calibration?.width_m ?? "";
      $("lengthM").value = profile.calibration?.length_m ?? "";
    }
    drawing = "roi";
    showStep(0);
    wizard.showModal();
  }

  wizard.addEventListener("cancel", e => { if (busy) e.preventDefault(); });
  wizard.addEventListener("click", e => {
    if (busy && e.target === wizard) e.stopImmediatePropagation();
  }, true);

  async function working(label, task) {
    if (busy) return;
    busy = true;
    wizard.setAttribute("aria-busy", "true");
    for (const el of wizard.querySelectorAll("section, .dialog-actions")) el.inert = true;
    $("wizardMessage").textContent = label;
    wizard.querySelector("[data-close-dialog]").disabled = true;
    try {
      await task();
      $("wizardMessage").textContent = "";
    } catch (err) { $("wizardMessage").textContent = err.message; }
    finally {
      busy = false;
      wizard.removeAttribute("aria-busy");
      wizard.querySelector("[data-close-dialog]").disabled = false;
      for (const el of wizard.querySelectorAll("section, .dialog-actions")) el.inert = false;
    }
  }

  const source = () => ({ kind, value: $("sourceValue").value });
  async function preview() {
    clearImage(false);
    $("wizardMessage").textContent = "Đang đọc khung hình đầu tiên…";
    const url = URL.createObjectURL(await request("/preview", source()));
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      picture = img;
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      canvas.hidden = false;
      $("previewHint").hidden = true;
      $("wizardNext").disabled = false;
      paint();
    } finally { URL.revokeObjectURL(url); }
  }

  $("sourceValue").onchange = () => {
    clearImage();
    $("previewBtn").disabled = !$("sourceValue").value;
  };
  $("sourceKinds").onclick = e => {
    const choice = e.target.closest("[data-kind]")?.dataset.kind;
    if (choice && choice !== kind) sourceOptions(choice);
  };
  $("previewBtn").onclick = () => working("", preview);
  $("uploadBtn").onclick = () => $("videoFile").click();
  $("videoFile").onchange = async e => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    await working("Đang tải và kiểm tra video…", async () => {
      if (!/\.mp4$/i.test(file.name) || file.size > 512 * 1024 ** 2) throw new Error("Chọn tệp MP4 tối đa 512 MiB.");
      const result = await request("/videos?name=" + encodeURIComponent(file.name), file);
      info.videos.push(result.name);
      sourceOptions("video", result.name);
      await preview();
    });
  };
  $("detectVehicles").onchange = $("useVlm").onchange = toggleSettings;

  function paint() {
    if (!picture) return;
    const {width, height} = canvas;
    ctx.drawImage(picture, 0, 0);
    const calibrating = drawing === "cal";
    $("drawROI").setAttribute("aria-pressed", String(!calibrating));
    $("drawCal").setAttribute("aria-pressed", String(calibrating));
    $("dimensionFields").hidden = !calibrating && !quad.length;
    $("drawHint").textContent = calibrating
      ? "Chọn 4 góc hình chữ nhật trên mặt đường theo thứ tự trên trái → trên phải → dưới phải → dưới trái. Nhập kích thước thực để ước tính km/h."
      : "Bấm 3–32 điểm liên tiếp quanh vùng cần theo dõi. Để trống để dùng toàn khung hình.";
    if (!$("detectVehicles").checked) return;
    for (const [points, color] of [[roi, "#40dfbf"], [quad, "#ffc45f"]]) {
      if (!points.length) continue;
      const scale = width / Math.max(220, canvas.clientWidth || 480);
      ctx.lineWidth = scale * 2;
      ctx.strokeStyle = color;
      ctx.fillStyle = color + "28";
      ctx.beginPath();
      points.forEach(([x,y]) => ctx.lineTo(x * width, y * height));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      points.forEach(([x, y], i) => {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x * width, y * height, scale * 10, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#091421";
        ctx.font = "bold " + 12 * scale + "px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(i + 1, x * width, y * height);
      });
    }
  }

  if (window.ResizeObserver) {
    new ResizeObserver(() => { if (wizard.open && picture) paint(); }).observe(canvas);
  }
  const currentPoints = () => drawing === "cal" ? quad : roi;
  $("drawROI").onclick = () => { drawing = "roi"; paint(); };
  $("drawCal").onclick = () => { drawing = "cal"; paint(); };
  $("undoPoint").onclick = () => { currentPoints().pop(); paint(); };
  $("resetPoints").onclick = () => { currentPoints().length = 0; paint(); };
  canvas.onclick = e => {
    if (step !== 1 || !$("detectVehicles").checked) return;
    const points = currentPoints();
    if (points.length >= (drawing === "cal" ? 4 : 32)) return;
    const rect = canvas.getBoundingClientRect();
    const unit = n => Math.max(0, Math.min(1, n));
    points.push([unit((e.clientX - rect.left) / rect.width), unit((e.clientY - rect.top) / rect.height)]);
    $("wizardMessage").textContent = "";
    paint();
  };

  function config() {
    const name = $("camName").value.trim(), camera_id = $("camId").value.trim();
    if (!name || !/^[\w-]{1,80}$/.test(camera_id)) throw new Error("Nhập tên và mã camera. Mã chỉ dùng chữ không dấu, số, dấu gạch ngang hoặc gạch dưới.");
    if (!editId && state.cameras[camera_id]) throw new Error("Mã camera này đang được sử dụng.");
    const data = {name, camera_id, source:source(), roi, calibration:null};
    for (const key of ["latitude","longitude"]) {
      if (!$(key).checkValidity()) throw new Error("Tọa độ nằm ngoài phạm vi.");
      data[key] = $(key).value === "" ? null : $(key).valueAsNumber;
    }
    if ((data.latitude === null) !== (data.longitude === null)) throw new Error("Nhập đủ vĩ độ và kinh độ.");
    for (const [key, id] of Object.entries(flags)) data[key] = $(id).checked;
    if (kind !== "video") data.loop = false;
    if (!data.detection) {
      data.collisions = data.congestion = data.stops = data.use_vlm = false;
      if (roi.length < 3) data.roi = [];
    }
    if (data.roi.length && data.roi.length < 3) throw new Error("Chọn ít nhất 3 điểm cho vùng giám sát.");
    if (quad.length && (data.detection || quad.length === 4)) {
      if (quad.length !== 4 || ["widthM","lengthM"].some(id => !$(id).value || !$(id).checkValidity())) {
        drawing = "cal";
        paint();
        throw new Error("Chọn đủ 4 góc và nhập chiều rộng, chiều dài thực từ 0,1 đến 10.000 m.");
      }
      data.calibration = {points:quad, width_m:$("widthM").valueAsNumber, length_m:$("lengthM").valueAsNumber};
    }
    return data;
  }

  function review(data) {
    const rows = [
      ["Camera", data.name + " · " + data.camera_id],
      ["Nguồn", sourceNames[kind] + " · " + data.source.value + (data.loop ? " · Lặp lại" : "")],
      ["Vị trí", data.latitude == null ? "Chưa đặt" : data.latitude + ", " + data.longitude],
      ["Nhận diện", data.detection ? "Phương tiện" : "Chỉ xem"]
    ];
    if (data.detection) {
      const alerts = [data.collisions && "Va chạm", data.congestion && "Ùn tắc", data.stops && "Dừng đỗ"];
      rows.push(["Cảnh báo", alerts.filter(Boolean).join(", ") || "Đã tắt"],
        ["Vùng", roi.length ? roi.length + " điểm" : "Toàn khung hình"],
        ["Tốc độ", quad.length ? "km/h · " + data.calibration.width_m + " × " + data.calibration.length_m + " m" : "px/s"]);
    }
    $("configSummary").replaceChildren();
    for (const [label, value] of rows) {
      const dt = document.createElement("dt"), dd = document.createElement("dd");
      dt.textContent = label;
      dd.textContent = value;
      $("configSummary").append(dt, dd);
    }
    $("reviewHint").textContent = data.use_vlm
      ? "Đã bật VLM. Ảnh sự kiện có thể được gửi tới dịch vụ bên ngoài."
      : "Cấu hình được lưu trên máy chủ. VLM đang tắt.";
  }

  async function save(start) {
    const data = config();
    await request("/cameras" + (editId ? "/" + editId : ""), data, editId ? "PUT" : "POST");
    wizard.close();
    state.selectedCameras.add(data.camera_id);
    if (state.layout === "single") state.focusedCameraId = data.camera_id;
    if (start) await operate(data.camera_id, "start");
    else await loadCameras();
    sync().catch(() => {});
    showToast("Đã lưu camera", data.name + " · " + data.camera_id);
  }

  $("removeCamera").onclick = () => {
    $("removeHint").textContent = "Gỡ cấu hình của " + editId + " khỏi dashboard?";
    $("removeMessage").textContent = "";
    $("removeDialog").showModal();
  };
  $("confirmRemoval").onclick = async () => {
    if (!editId) return;
    $("confirmRemoval").disabled = true;
    try {
      await request("/cameras/" + encodeURIComponent(editId), {}, "DELETE");
      $("removeDialog").close();
      wizard.close();
      showToast("Đã gỡ cấu hình", "Lịch sử và ảnh của " + editId + " vẫn được giữ lại.");
      await loadCameras();
      sync().catch(() => {});
    } catch (err) { $("removeMessage").textContent = err.message; }
    finally { $("confirmRemoval").disabled = false; }
  };

  $("wizardNext").onclick = () => {
    try {
      if (!picture) return;
      if (step === 2) return working("Đang lưu camera…", () => save(true));
      if (step === 1) review(config());
      showStep(step + 1);
    } catch (err) { $("wizardMessage").textContent = err.message; }
  };
  $("saveOnly").onclick = () => working("Đang lưu camera…", () => save(false));
  $("wizardBack").onclick = () => step ? showStep(step - 1) : wizard.close();

  // Display local coordinates first. Load street tiles only on explicit opt-in.
  const map = $("geoMap");
  let center, zoom, locations;
  function project(cam) {
    const lat = Math.max(-85.051129, Math.min(85.051129, cam.latitude)) * Math.PI / 180;
    return [(cam.longitude + 180) / 360, (1 - Math.asinh(Math.tan(lat)) / Math.PI) / 2];
  }
  function visit(cam) {
    $("mapDialog").close();
    setView("cameras");
    focusSingleCamera(cam.camera_id);
  }
  function drawMap() {
    const size = 2 ** zoom;
    const left = center[0] * size * 256 - map.clientWidth / 2;
    const top = center[1] * size * 256 - map.clientHeight / 2;
    const streets = $("showStreets").checked && locations.length > 0;
    $("mapCredit").hidden = !streets;
    $("baseTiles").replaceChildren();
    if (streets) {
      for (let x = Math.floor(left / 256); x < (left + map.clientWidth) / 256; ++x) {
        for (let y = Math.floor(top / 256); y < (top + map.clientHeight) / 256; ++y) {
          if (x < 0 || y < 0 || x >= size || y >= size) continue;
          const image = new Image(256, 256);
          image.alt = "";
          image.style.left = Math.round(x * 256 - left) + "px";
          image.style.top = Math.round(y * 256 - top) + "px";
          image.onerror = () => image.hidden = true;
          image.src = "https://tile.openstreetmap.org/" + zoom + "/" + x + "/" + y + ".png";
          $("baseTiles").append(image);
        }
      }
    }
    $("cameraPins").replaceChildren();
    for (const cam of locations) {
      const [x,y] = project(cam);
      const pin = document.createElement("button");
      pin.className = "map-pin";
      pin.classList.toggle("online", Boolean(state.cameras[cam.camera_id]?.is_live));
      pin.textContent = cam.name;
      pin.style.left = (x * size * 256 - left) + "px";
      pin.style.top = (y * size * 256 - top) + "px";
      pin.onclick = () => visit(cam);
      $("cameraPins").append(pin);
    }
    $("mapLegend").textContent = locations.length ? locations.length + " vị trí · Chọn ghim để xem camera."
      : "Chưa có vị trí. Thêm vĩ độ và kinh độ trong cấu hình camera.";
  }
  function fit() {
    const points = locations.map(project);
    if (!points.length) points.push([0.5,0.5]);
    const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
    const dx = Math.max(...xs) - Math.min(...xs), dy = Math.max(...ys) - Math.min(...ys);
    center = [Math.min(...xs) + dx / 2, Math.min(...ys) + dy / 2];
    zoom = 16;
    while (zoom > 0 && (dx * 256 * 2 ** zoom > map.clientWidth - 150 || dy * 256 * 2 ** zoom > map.clientHeight - 120)) zoom--;
    drawMap();
  }
  $("openMap").onclick = async () => {
    try { await sync(); }
    catch (e) { return showToast("Không tải được vị trí", e.message, "high"); }
    locations = info.cameras.filter(cam => cam.latitude != null && cam.longitude != null);
    $("showStreets").checked = false;
    $("showStreets").disabled = !locations.length;
    $("mapList").replaceChildren();
    for (const cam of locations) {
      const item = document.createElement("button");
      item.textContent = cam.name + " · " + cam.latitude + ", " + cam.longitude;
      item.onclick = () => { center = project(cam); zoom = 17; drawMap(); };
      $("mapList").append(item);
    }
    $("mapDialog").showModal();
    fit();
  };
  $("fitMap").onclick = fit;
  $("zoomIn").onclick = () => { zoom = Math.min(19, zoom + 1); drawMap(); };
  $("zoomOut").onclick = () => { zoom = Math.max(0, zoom - 1); drawMap(); };
  $("showStreets").onchange = drawMap;
  $("mapDialog").onclose = () => $("baseTiles").replaceChildren();
  window.addEventListener("resize", () => { if ($("mapDialog").open) fit(); });

  function sampleVideo() {
    // Only use bundled demo names. Never open an arbitrary uploaded recording.
    return ["highway.mp4","demo2.mp4","demo.mp4"].find(name => info.videos?.includes(name));
  }

  async function addCamera(sample = false) {
    try {
      await sync();
      if (wizard.open || !info.operator) return;
      openWizard();
      if (sample && sampleVideo()) {
        sourceOptions("video", sampleVideo());
        await working("", preview);
      }
    } catch (err) { showToast("Không tải được danh sách nguồn", err.message, "high"); }
  }

  async function init() {
    await sync();
    setInterval(() => { if (!document.hidden) sync().catch(() => {}); }, 15000);
  }
  return {init, tile, addCamera, get session() { return selection; }};
})();
