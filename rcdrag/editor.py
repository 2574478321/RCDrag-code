from __future__ import annotations

EDITOR_HTML = r"""
<div id="fabric-demo-root" style="width:100%; overflow:auto;">
  <div id="fabric-init-status" style="font-size:12px; margin-bottom:8px;">Initializing editor...</div>
  <div id="fabric-controls" style="display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:8px;">
    <label style="display:inline-flex; align-items:center; gap:6px;">
      <span>Load image</span>
      <input id="fabric-upload" type="file" accept="image/*" />
    </label>
    <button id="fabric-add-pair" type="button">Add mapping pair</button>
    <button id="fabric-del-pair" type="button">Delete active pair</button>
    <span id="fabric-pair-status" style="font-size:12px;">Mapping pairs: 0</span>
  </div>
  <canvas id="fabric-canvas" width="800" height="600" style="max-width:100%; border:1px solid #d1d5db;"></canvas>
  <p style="font-size:12px; margin-top:8px;">Solid boxes mark source regions; dashed boxes mark target regions. Move, resize, or rotate either box.</p>
</div>
"""


def build_editor_head():
    return f"""
<script>
(() => {{
  const fabricUrls = ["https://cdn.jsdelivr.net/npm/fabric@5.3.0/dist/fabric.min.js"];
  let appInitialized = false;
  let statusEl = null;

  function setStatus(text, isError = false) {{
    if (!statusEl) {{
      statusEl = document.getElementById("fabric-init-status");
      if (!statusEl) {{
        const root = document.getElementById("fabric-demo-root");
        if (!root) return;
        statusEl = document.createElement("div");
        statusEl.id = "fabric-init-status";
        statusEl.style.fontSize = "12px";
        statusEl.style.margin = "0 0 8px 0";
        root.insertBefore(statusEl, root.firstChild);
      }}
    }}
    statusEl.textContent = text;
    statusEl.style.color = isError ? "#b91c1c" : "#0f766e";
  }}

  function loadFabric(urls, onReady) {{
    if (window.fabric) {{
      setStatus("Fabric is ready", false);
      onReady();
      return;
    }}

    const tryLoad = (index) => {{
      if (index >= urls.length) {{
        console.error("[fabric-demo] fabric.min.js load failed");
        setStatus("Failed to load Fabric. Check the network connection or static asset path.", true);
        return;
      }}

      const script = document.createElement("script");
      script.src = urls[index];
      script.async = false;
      script.onload = () => {{
        setStatus(`Fabric loaded: ${{urls[index]}}`, false);
        onReady();
      }};
      script.onerror = () => {{
        setStatus(`Fabric failed to load; trying the next source: ${{urls[index]}}`, true);
        tryLoad(index + 1);
      }};
      document.head.appendChild(script);
    }};

    setStatus("Loading Fabric...", false);
    tryLoad(0);
  }}

  function setTextboxValue(textarea, value) {{
    if (!textarea) return;
    const setter = Object.getOwnPropertyDescriptor(
      window.HTMLTextAreaElement.prototype,
      "value"
    )?.set;

    if (setter) {{
      setter.call(textarea, value);
    }} else {{
      textarea.value = value;
    }}

    textarea.dispatchEvent(new Event("input", {{ bubbles: true }}));
    textarea.dispatchEvent(new Event("change", {{ bubbles: true }}));
  }}

  function findDataBox() {{
    const direct = document.querySelector("#fabric-data textarea");
    if (direct) return direct;

    const host = document.getElementById("fabric-data");
    if (!host) return null;
    if (host.tagName === "TEXTAREA") return host;

    if (host.shadowRoot) {{
      const inShadow = host.shadowRoot.querySelector("textarea");
      if (inShadow) return inShadow;
    }}

    return host.querySelector("textarea");
  }}

  function findSourceBox() {{
    const direct = document.querySelector("#fabric-source textarea");
    if (direct) return direct;

    const host = document.getElementById("fabric-source");
    if (!host) return null;
    if (host.tagName === "TEXTAREA") return host;

    if (host.shadowRoot) {{
      const inShadow = host.shadowRoot.querySelector("textarea");
      if (inShadow) return inShadow;
    }}

    return host.querySelector("textarea");
  }}

  function findMappingsBox() {{
    const direct = document.querySelector("#fabric-mappings textarea");
    if (direct) return direct;

    const host = document.getElementById("fabric-mappings");
    if (!host) return null;
    if (host.tagName === "TEXTAREA") return host;

    if (host.shadowRoot) {{
      const inShadow = host.shadowRoot.querySelector("textarea");
      if (inShadow) return inShadow;
    }}

    return host.querySelector("textarea");
  }}

  function initApp() {{
    if (appInitialized) {{
      return true;
    }}

    const root = document.getElementById("fabric-demo-root");
    const upload = document.getElementById("fabric-upload");
    const canvasEl = document.getElementById("fabric-canvas");

    if (!root || !upload || !canvasEl) {{
      return false;
    }}

    if (!window.fabric) {{
      setStatus("Waiting for Fabric initialization...", true);
      return false;
    }}

    appInitialized = true;
    console.info("[fabric-demo] fabric.min.js loaded", window.fabric.version);
    setStatus(`Fabric version: ${{window.fabric.version}}`, false);

    const canvas = new window.fabric.Canvas("fabric-canvas");
    let imgInstance = null;
    let pairCounter = 0;
    const pairs = [];
    let lastSourceValue = "";
    let pendingMappingsRaw = "";
    let lastMappingsValue = "";

    const palette = [
      {{ base: "rgba(239,68,68,0.24)", stroke: "rgba(185,28,28,0.9)", target: "rgba(239,68,68,0.12)", targetStroke: "rgba(185,28,28,0.9)" }},
      {{ base: "rgba(59,130,246,0.24)", stroke: "rgba(30,64,175,0.9)", target: "rgba(59,130,246,0.12)", targetStroke: "rgba(30,64,175,0.9)" }},
      {{ base: "rgba(16,185,129,0.24)", stroke: "rgba(4,120,87,0.9)", target: "rgba(16,185,129,0.12)", targetStroke: "rgba(4,120,87,0.9)" }},
      {{ base: "rgba(249,115,22,0.24)", stroke: "rgba(154,52,18,0.9)", target: "rgba(249,115,22,0.12)", targetStroke: "rgba(154,52,18,0.9)" }},
      {{ base: "rgba(168,85,247,0.24)", stroke: "rgba(107,33,168,0.9)", target: "rgba(168,85,247,0.12)", targetStroke: "rgba(107,33,168,0.9)" }},
      {{ base: "rgba(14,165,233,0.24)", stroke: "rgba(3,105,161,0.9)", target: "rgba(14,165,233,0.12)", targetStroke: "rgba(3,105,161,0.9)" }}
    ];

    canvas.setWidth(800);
    canvas.setHeight(600);

    let controls = document.getElementById("fabric-controls");
    let addBtn = document.getElementById("fabric-add-pair");
    let delBtn = document.getElementById("fabric-del-pair");
    let status = document.getElementById("fabric-pair-status");

    if (!controls || !addBtn || !delBtn || !status) {{
      controls = document.createElement("div");
      controls.style.margin = "8px 0";
      controls.style.display = "flex";
      controls.style.gap = "8px";
      controls.style.flexWrap = "wrap";

      addBtn = document.createElement("button");
      addBtn.type = "button";
      addBtn.textContent = "Add mapping pair";

      delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.textContent = "Delete active pair";

      status = document.createElement("span");
      status.style.fontSize = "12px";
      status.style.color = "#555";
      status.textContent = "Mapping pairs: 0";

      controls.appendChild(addBtn);
      controls.appendChild(delBtn);
      controls.appendChild(status);
      root.insertBefore(controls, canvasEl);
    }}

    function makeRect(left, top, fill, stroke, isTarget = false) {{
      return new window.fabric.Rect({{
        left,
        top,
        fill,
        stroke,
        strokeWidth: isTarget ? 3 : 2,
        strokeDashArray: isTarget ? [8, 4] : null,
        width: 120,
        height: 80,
        angle: 0,
        originX: "center",
        originY: "center",
      }});
    }}

    function getObjectPair(obj) {{
      if (!obj) return null;
      const pairId = obj.pairId;
      return pairs.find((p) => p.id === pairId) || null;
    }}

    function updateStatus() {{
      const active = canvas.getActiveObject();
      const pair = getObjectPair(active);
      if (pair) {{
        status.textContent = `Mapping pairs: ${{pairs.length}} | Active: #${{pair.id}}`;
      }} else {{
        status.textContent = `Mapping pairs: ${{pairs.length}}`;
      }}
    }}

    function createPair() {{
      pairCounter += 1;
      const idx = pairCounter - 1;
      const colors = palette[idx % palette.length];
      const dx = (idx % 4) * 18;
      const dy = Math.floor(idx / 4) * 18;

      const rect = makeRect(
        120 + dx,
        120 + dy,
        colors.base,
        colors.stroke,
        false
      );
      rect.pairId = pairCounter;
      rect.role = "rect";

      const target = makeRect(
        320 + dx,
        220 + dy,
        colors.target,
        colors.targetStroke,
        true
      );
      target.pairId = pairCounter;
      target.role = "target";

      canvas.add(rect);
      canvas.add(target);

      pairs.push({{ id: pairCounter, rect, target }});
      canvas.setActiveObject(rect);
      canvas.requestRenderAll();
      updateStatus();
      syncData();
    }}

    function payloadToCenter(obj) {{
      const w = Number(obj?.w || 0);
      const h = Number(obj?.h || 0);
      const angle = Number(obj?.angle || 0);
      let cx = 0;
      let cy = 0;
      if (obj && "cx" in obj && "cy" in obj) {{
        cx = Number(obj.cx);
        cy = Number(obj.cy);
      }} else {{
        const x = Number(obj?.x || 0);
        const y = Number(obj?.y || 0);
        cx = x + w / 2.0;
        cy = y + h / 2.0;
      }}
      return {{ cx, cy, w, h, angle }};
    }}

    function makeRectFromPayload(payload, fill, stroke, isTarget = false) {{
      const data = payloadToCenter(payload || {{}});
      const width = data.w > 0 ? data.w : 120;
      const height = data.h > 0 ? data.h : 80;
      return new window.fabric.Rect({{
        left: data.cx || 120,
        top: data.cy || 120,
        fill,
        stroke,
        strokeWidth: isTarget ? 3 : 2,
        strokeDashArray: isTarget ? [8, 4] : null,
        width,
        height,
        angle: data.angle || 0,
        originX: "center",
        originY: "center",
      }});
    }}

    function createPairFromMapping(mapping) {{
      if (!mapping || !mapping.rect || !mapping.target) return;
      pairCounter += 1;
      const colors = palette[(pairCounter - 1) % palette.length];

      const rect = makeRectFromPayload(mapping.rect, colors.base, colors.stroke, false);
      rect.pairId = pairCounter;
      rect.role = "rect";

      const target = makeRectFromPayload(mapping.target, colors.target, colors.targetStroke, true);
      target.pairId = pairCounter;
      target.role = "target";

      canvas.add(rect);
      canvas.add(target);
      pairs.push({{ id: pairCounter, rect, target }});
    }}

    function clearPairs() {{
      const objects = canvas.getObjects().slice();
      objects.forEach((obj) => canvas.remove(obj));
      pairs.splice(0, pairs.length);
      pairCounter = 0;
      canvas.discardActiveObject();
      canvas.requestRenderAll();
    }}

    function parseMappings(raw) {{
      try {{
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed;
        if (parsed && Array.isArray(parsed.mappings)) return parsed.mappings;
      }} catch (e) {{
        return null;
      }}
      return null;
    }}

    function applyMappings(raw) {{
      const mappings = parseMappings(raw);
      if (!mappings) return false;
      clearPairs();
      mappings.forEach((mapping) => createPairFromMapping(mapping));
      if (pairs.length === 0) createPair();
      updateStatus();
      syncData();
      return true;
    }}

    function deleteActivePair() {{
      const active = canvas.getActiveObject();
      const pair = getObjectPair(active);
      if (!pair) {{
        return;
      }}

      canvas.remove(pair.rect);
      canvas.remove(pair.target);
      const index = pairs.findIndex((p) => p.id === pair.id);
      if (index >= 0) {{
        pairs.splice(index, 1);
      }}

      canvas.discardActiveObject();
      canvas.requestRenderAll();
      updateStatus();
      syncData();
    }}

    function syncData() {{
      if (!imgInstance) {{
        return;
      }}

      const payload = {{
        image: imgInstance,
        mappings: pairs.map((pair) => ({{
          rect: {{
            cx: pair.rect.getCenterPoint().x,
            cy: pair.rect.getCenterPoint().y,
            w: pair.rect.getScaledWidth(),
            h: pair.rect.getScaledHeight(),
            angle: pair.rect.angle
          }},
          target: {{
            cx: pair.target.getCenterPoint().x,
            cy: pair.target.getCenterPoint().y,
            w: pair.target.getScaledWidth(),
            h: pair.target.getScaledHeight(),
            angle: pair.target.angle
          }}
        }}))
      }};

      const dataBox = findDataBox();
      if (!dataBox) {{
        setStatus("Initialized, but the data input is not mounted yet. Waiting for Gradio...", true);
      }}
      setTextboxValue(dataBox, JSON.stringify(payload));
      updateStatus();
    }}

    function applyExternalImage(dataUrl) {{
      if (!dataUrl) return;
      if (dataUrl === lastSourceValue) return;
      lastSourceValue = dataUrl;

      window.fabric.Image.fromURL(dataUrl, (img) => {{
        canvas.setWidth(img.width || canvas.getWidth());
        canvas.setHeight(img.height || canvas.getHeight());

        try {{
          const ret = canvas.setBackgroundImage(
            img,
            canvas.requestRenderAll.bind(canvas)
          );
          if (ret && typeof ret.then === "function") {{
            ret.then(() => canvas.requestRenderAll());
          }}
        }} catch (e) {{
          canvas.backgroundImage = img;
          canvas.requestRenderAll();
        }}

        imgInstance = dataUrl;
        setStatus("External image loaded", false);
        if (pendingMappingsRaw) {{
          applyMappings(pendingMappingsRaw);
          pendingMappingsRaw = "";
        }}
        syncData();
      }}, {{ crossOrigin: "anonymous" }});
    }}

    upload.addEventListener("change", (event) => {{
      const file = event.target.files && event.target.files[0];
      if (!file) {{
        return;
      }}

      const reader = new FileReader();
      reader.onload = (readerEvent) => {{
        const imageUrl = readerEvent.target.result;
        window.fabric.Image.fromURL(imageUrl, (img) => {{
          canvas.setWidth(img.width || canvas.getWidth());
          canvas.setHeight(img.height || canvas.getHeight());

          try {{
            const ret = canvas.setBackgroundImage(
              img,
              canvas.requestRenderAll.bind(canvas)
            );
            if (ret && typeof ret.then === "function") {{
              ret.then(() => canvas.requestRenderAll());
            }}
          }} catch (e) {{
            canvas.backgroundImage = img;
            canvas.requestRenderAll();
          }}

          imgInstance = imageUrl;
          setStatus("Image loaded. You can now edit the mapping regions.", false);
          syncData();
        }}, {{ crossOrigin: "anonymous" }});
      }};
      reader.readAsDataURL(file);
    }});

    const sourceBox = findSourceBox();
    if (sourceBox) {{
      sourceBox.addEventListener("input", () => applyExternalImage(sourceBox.value));
      sourceBox.addEventListener("change", () => applyExternalImage(sourceBox.value));
      if (sourceBox.value) {{
        applyExternalImage(sourceBox.value);
      }}

      const pollSource = () => {{
        if (sourceBox.value && sourceBox.value !== lastSourceValue) {{
          applyExternalImage(sourceBox.value);
        }}
      }};
      setInterval(pollSource, 500);
    }}

    const mappingsBox = findMappingsBox();
    if (mappingsBox) {{
      const onMappingsChange = () => {{
        const raw = mappingsBox.value || "";
        if (!raw || raw === lastMappingsValue) return;
        lastMappingsValue = raw;
        if (imgInstance) {{
          applyMappings(raw);
        }} else {{
          pendingMappingsRaw = raw;
        }}
      }};
      mappingsBox.addEventListener("input", onMappingsChange);
      mappingsBox.addEventListener("change", onMappingsChange);
      onMappingsChange();

      const pollMappings = () => {{
        const raw = mappingsBox.value || "";
        if (raw && raw !== lastMappingsValue) {{
          onMappingsChange();
        }}
      }};
      setInterval(pollMappings, 500);
    }}

    addBtn.addEventListener("click", createPair);
    delBtn.addEventListener("click", deleteActivePair);

    canvas.on("selection:created", updateStatus);
    canvas.on("selection:updated", updateStatus);
    canvas.on("selection:cleared", updateStatus);
    canvas.on("object:modified", syncData);
    canvas.on("mouse:up", syncData);

    if (!applyMappings(lastMappingsValue)) {{
      createPair();
    }}
    window.__fabricDemo = {{ canvas, pairs, createPair, deleteActivePair, syncData }};
    return true;
  }}

  function boot() {{
    if (initApp()) {{
      return;
    }}

    const observer = new MutationObserver(() => {{
      if (initApp()) {{
        observer.disconnect();
      }}
    }});

    observer.observe(document.body, {{ childList: true, subtree: true }});
    window.addEventListener("beforeunload", () => observer.disconnect(), {{ once: true }});
  }}

  loadFabric(fabricUrls, boot);
}})();
</script>
<style>
  #fabric-data,
  #fabric-source,
  #fabric-mappings {{
    display: none;
  }}
  #drag-output img,
  #final-output img {{
    width: 100%;
    height: auto;
  }}
</style>
"""
