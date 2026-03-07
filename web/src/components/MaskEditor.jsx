import { useCallback, useEffect, useRef, useState } from "react";

const PALETTE = [
  { name: "head",      rgb: [229, 22,  22 ], label: "Head",      cssColor: "rgb(229,22,22)"   },
  { name: "body",      rgb: [22, 105, 229 ], label: "Body",      cssColor: "rgb(22,105,229)"  },
  { name: "left_arm",  rgb: [22, 229, 105 ], label: "L.Arm",     cssColor: "rgb(22,229,105)"  },
  { name: "right_arm", rgb: [229, 229, 22 ], label: "R.Arm",     cssColor: "rgb(229,229,22)"  },
  { name: "left_leg",  rgb: [229, 22, 229 ], label: "L.Leg",     cssColor: "rgb(229,22,229)"  },
  { name: "right_leg", rgb: [22, 229, 229 ], label: "R.Leg",     cssColor: "rgb(22,229,229)"  },
];

const ERASER = { name: "eraser", rgb: [0, 0, 0], label: "Eraser", cssColor: "rgb(0,0,0)" };

// --------------- Flood fill (BFS) ---------------
function floodFill(ctx, startX, startY, fillRgb, tolerance = 50) {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  const imageData = ctx.getImageData(0, 0, w, h);
  const data = imageData.data;

  const sx = Math.round(startX);
  const sy = Math.round(startY);
  if (sx < 0 || sx >= w || sy < 0 || sy >= h) return;

  const idx = (sy * w + sx) * 4;
  const srcR = data[idx], srcG = data[idx + 1], srcB = data[idx + 2];
  const [fR, fG, fB] = fillRgb;

  if (srcR === fR && srcG === fG && srcB === fB) return;

  const matches = (i) => {
    const dr = data[i] - srcR;
    const dg = data[i + 1] - srcG;
    const db = data[i + 2] - srcB;
    return dr * dr + dg * dg + db * db <= tolerance * tolerance;
  };

  const visited = new Uint8Array(w * h);
  const queue = [sx + sy * w];
  visited[sx + sy * w] = 1;

  while (queue.length > 0) {
    const pos = queue.pop();
    const px = pos % w;
    const py = (pos - px) / w;
    const pi = pos * 4;

    data[pi] = fR;
    data[pi + 1] = fG;
    data[pi + 2] = fB;
    data[pi + 3] = 255;

    const neighbours = [];
    if (px > 0) neighbours.push(pos - 1);
    if (px < w - 1) neighbours.push(pos + 1);
    if (py > 0) neighbours.push(pos - w);
    if (py < h - 1) neighbours.push(pos + w);

    for (const n of neighbours) {
      if (!visited[n] && matches(n * 4)) {
        visited[n] = 1;
        queue.push(n);
      }
    }
  }

  ctx.putImageData(imageData, 0, 0);
}

// --------------- Magic wand BFS — returns selection mask ---------------
function magicSelect(ctx, startX, startY, tolerance = 50) {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  const data = ctx.getImageData(0, 0, w, h).data;

  const sx = Math.round(startX);
  const sy = Math.round(startY);
  if (sx < 0 || sx >= w || sy < 0 || sy >= h) return null;

  const idx = (sy * w + sx) * 4;
  const srcR = data[idx], srcG = data[idx + 1], srcB = data[idx + 2];

  const matches = (i) => {
    const dr = data[i] - srcR;
    const dg = data[i + 1] - srcG;
    const db = data[i + 2] - srcB;
    return dr * dr + dg * dg + db * db <= tolerance * tolerance;
  };

  const selected = new Uint8Array(w * h);
  const queue = [sx + sy * w];
  selected[sx + sy * w] = 1;

  while (queue.length > 0) {
    const pos = queue.pop();
    const px = pos % w;
    const py = (pos - px) / w;

    if (px > 0 && !selected[pos - 1] && matches((pos - 1) * 4)) {
      selected[pos - 1] = 1;
      queue.push(pos - 1);
    }
    if (px < w - 1 && !selected[pos + 1] && matches((pos + 1) * 4)) {
      selected[pos + 1] = 1;
      queue.push(pos + 1);
    }
    if (py > 0 && !selected[pos - w] && matches((pos - w) * 4)) {
      selected[pos - w] = 1;
      queue.push(pos - w);
    }
    if (py < h - 1 && !selected[pos + w] && matches((pos + w) * 4)) {
      selected[pos + w] = 1;
      queue.push(pos + w);
    }
  }

  return selected;
}

// --------------- Component ---------------
export default function MaskEditor({ imageUrl, maskUrl, jobId, onContinue }) {
  const canvasRef = useRef(null);
  const overlayRef = useRef(null);
  const [activeColor, setActiveColor] = useState(PALETTE[0]);
  const [tool, setTool] = useState("brush"); // "brush" | "fill" | "lasso" | "magic"
  const [brushSize, setBrushSize] = useState(20);
  const [opacity, setOpacity] = useState(70);
  const [painting, setPainting] = useState(false);
  const lastPos = useRef(null);
  const [loaded, setLoaded] = useState(false);
  const [minRegion, setMinRegion] = useState(500);
  const [recalcLoading, setRecalcLoading] = useState(false);

  // Lasso state
  const lassoPoints = useRef([]);
  const [isLassoing, setIsLassoing] = useState(false);

  // Magic wand selection state
  const selectionRef = useRef(null); // Uint8Array (w*h), 1=selected
  const [hasSelection, setHasSelection] = useState(false);
  const marchAnimRef = useRef(null);
  const marchOffsetRef = useRef(0);
  const [isDeselecting, setIsDeselecting] = useState(false); // Ctrl+drag eraser on selection

  // Alpha mask from original image — prevents painting on transparent areas
  const alphaMaskRef = useRef(null); // Uint8Array (w*h), 1=opaque, 0=transparent


  // Dirty flag — true once the user modifies the mask
  const [dirty, setDirty] = useState(false);

  // API error display
  const [apiError, setApiError] = useState(null);

  // Undo stack
  const undoStack = useRef([]);
  const saveUndo = useCallback(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    undoStack.current.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    if (undoStack.current.length > 30) undoStack.current.shift();
    setDirty(true);
  }, []);

  const handleUndo = useCallback(() => {
    if (undoStack.current.length === 0) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    ctx.putImageData(undoStack.current.pop(), 0, 0);
  }, []);

  // Clear mask pixels wherever the original image is transparent
  const applyAlphaMask = useCallback(() => {
    const alpha = alphaMaskRef.current;
    const canvas = canvasRef.current;
    if (!alpha || !canvas) return;

    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const imageData = ctx.getImageData(0, 0, w, h);
    const data = imageData.data;

    for (let i = 0; i < alpha.length; i++) {
      if (!alpha[i]) {
        const pi = i * 4;
        data[pi] = 0;
        data[pi + 1] = 0;
        data[pi + 2] = 0;
        data[pi + 3] = 255;
      }
    }
    ctx.putImageData(imageData, 0, 0);
  }, []);

  // Load (or reload) mask onto canvas
  const loadMaskOnCanvas = useCallback((url) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      canvas.width = img.width;
      canvas.height = img.height;
      if (overlayRef.current) {
        overlayRef.current.width = img.width;
        overlayRef.current.height = img.height;
      }
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0);
      setLoaded(true);
    };
    img.src = url;
  }, []);

  useEffect(() => {
    if (!maskUrl) return;
    loadMaskOnCanvas(maskUrl);
  }, [maskUrl]);

  // Extract alpha channel from original image for paint restriction
  useEffect(() => {
    if (!imageUrl) return;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const tmp = document.createElement("canvas");
      tmp.width = img.width;
      tmp.height = img.height;
      const ctx = tmp.getContext("2d");
      ctx.drawImage(img, 0, 0);
      const data = ctx.getImageData(0, 0, img.width, img.height).data;
      const mask = new Uint8Array(img.width * img.height);
      for (let i = 0; i < mask.length; i++) {
        mask[i] = data[i * 4 + 3] > 10 ? 1 : 0; // alpha > 10 = opaque
      }
      alphaMaskRef.current = mask;
    };
    img.src = imageUrl;
  }, [imageUrl]);

  // Ctrl+Z
  useEffect(() => {
    const handler = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "z") {
        e.preventDefault();
        handleUndo();
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [handleUndo]);

  // --------------- Selection overlay drawing (marching ants) ---------------
  const drawSelectionOverlay = useCallback(() => {
    const overlay = overlayRef.current;
    const sel = selectionRef.current;
    if (!overlay || !sel) return;

    const ctx = overlay.getContext("2d");
    const w = overlay.width;
    const h = overlay.height;
    ctx.clearRect(0, 0, w, h);

    // Draw semi-transparent highlight on selected pixels
    const imgData = ctx.createImageData(w, h);
    const d = imgData.data;
    for (let i = 0; i < sel.length; i++) {
      if (sel[i]) {
        const pi = i * 4;
        d[pi] = 255;
        d[pi + 1] = 255;
        d[pi + 2] = 255;
        d[pi + 3] = 50; // subtle highlight
      }
    }
    ctx.putImageData(imgData, 0, 0);

    // Draw marching ants border around selection
    // Find border pixels: selected pixel that has a non-selected neighbour
    ctx.strokeStyle = "white";
    ctx.lineWidth = 1;
    const offset = marchOffsetRef.current;
    ctx.setLineDash([4, 4]);
    ctx.lineDashOffset = offset;
    ctx.beginPath();

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (!sel[idx]) continue;
        // Check if border pixel
        const isEdge =
          x === 0 || x === w - 1 || y === 0 || y === h - 1 ||
          !sel[idx - 1] || !sel[idx + 1] || !sel[idx - w] || !sel[idx + w];
        if (isEdge) {
          ctx.rect(x, y, 1, 1);
        }
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }, []);

  // Animate marching ants
  useEffect(() => {
    if (!hasSelection) {
      if (marchAnimRef.current) {
        cancelAnimationFrame(marchAnimRef.current);
        marchAnimRef.current = null;
      }
      return;
    }

    let running = true;
    const animate = () => {
      if (!running) return;
      marchOffsetRef.current = (marchOffsetRef.current + 0.5) % 8;
      drawSelectionOverlay();
      marchAnimRef.current = requestAnimationFrame(animate);
    };
    animate();

    return () => {
      running = false;
      if (marchAnimRef.current) cancelAnimationFrame(marchAnimRef.current);
    };
  }, [hasSelection, drawSelectionOverlay]);

  // --------------- Clear selection ---------------
  const clearSelection = useCallback(() => {
    selectionRef.current = null;
    setHasSelection(false);
    const overlay = overlayRef.current;
    if (overlay) {
      const ctx = overlay.getContext("2d");
      ctx.clearRect(0, 0, overlay.width, overlay.height);
    }
  }, []);

  // --------------- Brush-erase selection pixels in a circle ---------------
  const deselectBrushAt = useCallback((pos) => {
    const sel = selectionRef.current;
    if (!sel) return;
    const w = canvasRef.current.width;
    const h = canvasRef.current.height;
    const r = brushSize / 2;
    const cx = Math.round(pos.x);
    const cy = Math.round(pos.y);
    const r2 = r * r;

    const x0 = Math.max(0, Math.floor(cx - r));
    const x1 = Math.min(w - 1, Math.ceil(cx + r));
    const y0 = Math.max(0, Math.floor(cy - r));
    const y1 = Math.min(h - 1, Math.ceil(cy + r));

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx;
        const dy = y - cy;
        if (dx * dx + dy * dy <= r2) {
          sel[y * w + x] = 0;
        }
      }
    }
    setHasSelection(sel.some((v) => v));
  }, [brushSize]);

  // --------------- Fill selection on mask ---------------
  const fillSelection = useCallback(() => {
    const sel = selectionRef.current;
    if (!sel) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;

    saveUndo();
    const imageData = ctx.getImageData(0, 0, w, h);
    const data = imageData.data;
    const [fR, fG, fB] = activeColor.rgb;

    for (let i = 0; i < sel.length; i++) {
      if (sel[i]) {
        const pi = i * 4;
        data[pi] = fR;
        data[pi + 1] = fG;
        data[pi + 2] = fB;
        data[pi + 3] = 255;
      }
    }

    ctx.putImageData(imageData, 0, 0);
    applyAlphaMask();
    clearSelection();
  }, [activeColor, saveUndo, clearSelection, applyAlphaMask]);

  // Translate mouse → canvas coords
  const toCanvasCoords = useCallback((e) => {
    const el = overlayRef.current || canvasRef.current;
    const rect = el.getBoundingClientRect();
    const scaleX = canvasRef.current.width / rect.width;
    const scaleY = canvasRef.current.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  }, []);

  const colorStr = useCallback(() => {
    const [r, g, b] = activeColor.rgb;
    return `rgb(${r},${g},${b})`;
  }, [activeColor]);

  const drawDot = useCallback((pos) => {
    const ctx = canvasRef.current.getContext("2d");
    ctx.fillStyle = colorStr();
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
  }, [brushSize, colorStr]);

  const drawLine = useCallback((from, to) => {
    const ctx = canvasRef.current.getContext("2d");
    ctx.strokeStyle = colorStr();
    ctx.lineWidth = brushSize;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
  }, [brushSize, colorStr]);

  // Lasso preview
  const drawLassoPreview = useCallback((points) => {
    const overlay = overlayRef.current;
    if (!overlay) return;
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);

    if (points.length < 2) return;

    ctx.strokeStyle = "white";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
    ctx.stroke();

    ctx.strokeStyle = "black";
    ctx.lineDashOffset = 6;
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
    ctx.stroke();

    ctx.setLineDash([]);
    ctx.lineDashOffset = 0;
  }, []);

  const fillLasso = useCallback((points) => {
    if (points.length < 3) return;
    const ctx = canvasRef.current.getContext("2d");
    ctx.fillStyle = colorStr();
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
    ctx.closePath();
    ctx.fill();
  }, [colorStr]);

  const clearOverlay = useCallback(() => {
    const overlay = overlayRef.current;
    if (!overlay) return;
    overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
  }, []);

  // --------------- Mouse handlers ---------------
  const onMouseDown = useCallback((e) => {
    const pos = toCanvasCoords(e);

    if (tool === "magic") {
      if (e.ctrlKey && selectionRef.current) {
        // Ctrl+drag: start brush-erasing from selection
        setIsDeselecting(true);
        lastPos.current = pos;
        deselectBrushAt(pos);
        return;
      }

      // Normal click: magic wand add to selection
      const ctx = canvasRef.current.getContext("2d");
      const newSel = magicSelect(ctx, pos.x, pos.y);
      if (!newSel) return;

      if (selectionRef.current) {
        for (let i = 0; i < newSel.length; i++) {
          if (newSel[i]) selectionRef.current[i] = 1;
        }
      } else {
        selectionRef.current = newSel;
      }

      setHasSelection(selectionRef.current.some((v) => v));
      return;
    }

    // Clear magic selection if switching to other tools
    if (hasSelection) clearSelection();

    if (tool === "fill") {
      saveUndo();
      const ctx = canvasRef.current.getContext("2d");
      floodFill(ctx, pos.x, pos.y, activeColor.rgb);
      applyAlphaMask();
      return;
    }

    if (tool === "lasso") {
      setIsLassoing(true);
      lassoPoints.current = [pos];
      drawLassoPreview([pos]);
      return;
    }

    // Brush mode
    saveUndo();
    setPainting(true);
    lastPos.current = pos;
    drawDot(pos);
  }, [toCanvasCoords, drawDot, tool, activeColor, saveUndo, drawLassoPreview, hasSelection, clearSelection, deselectBrushAt, applyAlphaMask]);

  const onMouseMove = useCallback((e) => {
    const pos = toCanvasCoords(e);

    if (tool === "magic" && isDeselecting) {
      deselectBrushAt(pos);
      lastPos.current = pos;
      return;
    }

    if (tool === "lasso" && isLassoing) {
      lassoPoints.current.push(pos);
      drawLassoPreview(lassoPoints.current);
      return;
    }

    if (tool === "brush" && painting) {
      drawLine(lastPos.current, pos);
      lastPos.current = pos;
    }
  }, [painting, isLassoing, isDeselecting, tool, toCanvasCoords, drawLine, drawLassoPreview, deselectBrushAt]);

  const onMouseUp = useCallback(() => {
    if (tool === "magic" && isDeselecting) {
      setIsDeselecting(false);
      lastPos.current = null;
      return;
    }

    if (tool === "lasso" && isLassoing) {
      setIsLassoing(false);
      clearOverlay();
      if (lassoPoints.current.length >= 3) {
        saveUndo();
        fillLasso(lassoPoints.current);
        applyAlphaMask();
      }
      lassoPoints.current = [];
      return;
    }

    // Brush stroke ended — apply alpha mask
    if (painting) applyAlphaMask();

    setPainting(false);
    lastPos.current = null;
  }, [tool, isLassoing, isDeselecting, painting, fillLasso, saveUndo, clearOverlay, applyAlphaMask]);

  const handleContinue = useCallback(() => {
    if (dirty) {
      canvasRef.current.toBlob((blob) => onContinue(blob), "image/png");
    } else {
      onContinue(null);
    }
  }, [onContinue, dirty]);

  const handleRecalc = useCallback(async () => {
    if (!jobId) return;
    setRecalcLoading(true);
    setApiError(null);
    try {
      const form = new FormData();
      form.append("min_region", minRegion);
      const res = await fetch(`/api/recalc-mask/${jobId}`, {
        method: "POST",
        body: form,
      });
      const data = await res.json();
      if (data.error) {
        setApiError(data.error);
      } else if (data.ok) {
        loadMaskOnCanvas(`/api/results/${jobId}/mask.png?t=${Date.now()}`);
        setDirty(false);
        undoStack.current = [];
      }
    } catch (err) {
      setApiError("Network error: " + err.message);
    } finally {
      setRecalcLoading(false);
    }
  }, [jobId, minRegion, loadMaskOnCanvas]);

  const [fillLoading, setFillLoading] = useState(false);
  const handleFillUnmapped = useCallback(async () => {
    if (!jobId) return;
    setFillLoading(true);
    setApiError(null);
    try {
      const res = await fetch(`/api/fill-unmapped/${jobId}`, { method: "POST" });
      const data = await res.json();
      if (data.error) {
        setApiError(data.error);
      } else if (data.ok) {
        loadMaskOnCanvas(`/api/results/${jobId}/mask.png?t=${Date.now()}`);
        setDirty(false);
        undoStack.current = [];
      }
    } catch (err) {
      setApiError("Network error: " + err.message);
    } finally {
      setFillLoading(false);
    }
  }, [jobId, loadMaskOnCanvas]);

  const [colorTolerance, setColorTolerance] = useState(30);
  const [colorPropLoading, setColorPropLoading] = useState(false);
  const handleColorPropagate = useCallback(async () => {
    if (!jobId) return;
    setColorPropLoading(true);
    setApiError(null);
    try {
      // Send current canvas mask so server uses it to guide part assignment
      const blob = await new Promise((resolve) =>
        canvasRef.current.toBlob(resolve, "image/png")
      );
      const form = new FormData();
      form.append("mask", blob, "mask.png");
      form.append("tolerance", colorTolerance);
      const res = await fetch(`/api/color-propagate/${jobId}`, {
        method: "POST",
        body: form,
      });
      const data = await res.json();
      if (data.error) {
        setApiError(data.error);
      } else if (data.ok) {
        loadMaskOnCanvas(`/api/results/${jobId}/mask.png?t=${Date.now()}`);
        setDirty(false);
        undoStack.current = [];
      }
    } catch (err) {
      setApiError("Network error: " + err.message);
    } finally {
      setColorPropLoading(false);
    }
  }, [jobId, colorTolerance, loadMaskOnCanvas]);

  const [recalcEditLoading, setRecalcEditLoading] = useState(false);

  const handleRecalcFromEdit = useCallback(async () => {
    if (!jobId) return;
    setRecalcEditLoading(true);
    setApiError(null);
    try {
      // Export current canvas as the base mask
      const blob = await new Promise((resolve) =>
        canvasRef.current.toBlob(resolve, "image/png")
      );
      const form = new FormData();
      form.append("mask", blob, "mask.png");
      form.append("min_region", minRegion);
      form.append("fill_gaps", "true");

      const res = await fetch(`/api/recalc-from-edit/${jobId}`, {
        method: "POST",
        body: form,
      });
      const data = await res.json();
      if (data.error) {
        setApiError(data.error);
      } else if (data.ok) {
        loadMaskOnCanvas(`/api/results/${jobId}/mask.png?t=${Date.now()}`);
        setDirty(false);
        undoStack.current = [];
      }
    } catch (err) {
      setApiError("Network error: " + err.message);
    } finally {
      setRecalcEditLoading(false);
    }
  }, [jobId, minRegion, loadMaskOnCanvas]);

  const TOOLS = [
    { id: "brush", label: "Brush" },
    { id: "fill",  label: "Bucket Fill" },
    { id: "lasso", label: "Lasso Fill" },
    { id: "magic", label: "Magic Select" },
  ];

  const toolCursor = { brush: "default", fill: "crosshair", lasso: "crosshair", magic: "crosshair" };

  return (
    <div className="space-y-4 bg-gray-900 rounded-lg p-4">
      <h3 className="text-sm font-semibold text-gray-400 uppercase tracking-wider">
        Edit Mask
      </h3>

      {/* Tool selector */}
      <div className="flex items-center gap-2 flex-wrap">
        <span className="text-xs text-gray-500 mr-1">Tool:</span>
        {TOOLS.map((t) => (
          <button
            key={t.id}
            onClick={() => setTool(t.id)}
            className={`px-3 py-1.5 rounded text-xs font-medium transition-colors ${
              tool === t.id
                ? "bg-blue-600 text-white"
                : "bg-gray-700 text-gray-300 hover:bg-gray-600"
            }`}
          >
            {t.label}
          </button>
        ))}
        <div className="mx-2 h-5 w-px bg-gray-700" />
        <button
          onClick={handleUndo}
          className="px-3 py-1.5 rounded text-xs font-medium bg-gray-700 text-gray-300 hover:bg-gray-600 transition-colors"
        >
          Undo
        </button>
      </div>

      {/* Color palette */}
      <div className="flex flex-wrap items-center gap-3">
        {PALETTE.map((c) => (
          <button
            key={c.name}
            onClick={() => setActiveColor(c)}
            title={c.label}
            className={`w-8 h-8 rounded-full border-2 transition-transform ${
              activeColor.name === c.name
                ? "border-white scale-110"
                : "border-gray-600 hover:border-gray-400"
            }`}
            style={{ backgroundColor: c.cssColor }}
          />
        ))}
        <button
          onClick={() => setActiveColor(ERASER)}
          title="Eraser (background)"
          className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
            activeColor.name === "eraser"
              ? "bg-white text-black"
              : "bg-gray-700 text-gray-300 hover:bg-gray-600"
          }`}
        >
          Eraser
        </button>
      </div>

      {/* Sliders */}
      <div className="flex flex-wrap gap-6 text-sm text-gray-300">
        {(tool === "brush" || tool === "magic") && (
          <label className="flex items-center gap-2">
            Brush
            <input
              type="range" min={1} max={100} value={brushSize}
              onChange={(e) => setBrushSize(Number(e.target.value))}
              className="w-28"
            />
            <span className="w-8 text-right">{brushSize}px</span>
          </label>
        )}
        <label className="flex items-center gap-2">
          Opacity
          <input
            type="range" min={0} max={100} value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            className="w-28"
          />
          <span className="w-8 text-right">{opacity}%</span>
        </label>
      </div>

      {/* Recalculate mask cleanup */}
      {jobId && (
        <div className="flex items-center gap-3 bg-gray-800 rounded-lg p-3">
          <label className="flex items-center gap-2 text-sm text-gray-300">
            Min Region
            <input
              type="range" min={50} max={5000} step={50} value={minRegion}
              onChange={(e) => setMinRegion(Number(e.target.value))}
              className="w-32"
            />
            <span className="w-14 text-right">{minRegion}px</span>
          </label>
          <button
            onClick={handleRecalc}
            disabled={recalcLoading}
            className="px-4 py-1.5 rounded text-xs font-semibold bg-amber-600 hover:bg-amber-500 disabled:bg-gray-700 text-white transition-colors"
          >
            {recalcLoading ? "Recalculating..." : "Recalc Mask"}
          </button>
          <span className="text-xs text-gray-500">
            Merge small regions ({"<"} {minRegion}px) into nearest body part
          </span>
          <div className="mx-2 h-5 w-px bg-gray-700" />
          <button
            onClick={handleFillUnmapped}
            disabled={fillLoading}
            className="px-4 py-1.5 rounded text-xs font-semibold bg-teal-600 hover:bg-teal-500 disabled:bg-gray-700 text-white transition-colors"
          >
            {fillLoading ? "Filling..." : "Fill Unmapped"}
          </button>
          <span className="text-xs text-gray-500">
            Fill unmasked opaque areas with nearest color
          </span>
        </div>
      )}

      {/* Color propagate from base image */}
      {jobId && (
        <div className="flex items-center gap-3 bg-gray-800 rounded-lg p-3">
          <label className="flex items-center gap-2 text-sm text-gray-300">
            Color Tol
            <input
              type="range" min={5} max={80} step={5} value={colorTolerance}
              onChange={(e) => setColorTolerance(Number(e.target.value))}
              className="w-24"
            />
            <span className="w-8 text-right">{colorTolerance}</span>
          </label>
          <button
            onClick={handleColorPropagate}
            disabled={colorPropLoading}
            className="px-4 py-1.5 rounded text-xs font-semibold bg-orange-600 hover:bg-orange-500 disabled:bg-gray-700 text-white transition-colors whitespace-nowrap"
          >
            {colorPropLoading ? "Propagating..." : "Color Propagate"}
          </button>
          <span className="text-xs text-gray-500">
            Group same-color nearby pixels into mask regions
          </span>
        </div>
      )}

      {/* Recalc from edited mask */}
      {jobId && (
        <div className="flex items-center gap-3 bg-gray-800 rounded-lg p-3">
          <button
            onClick={handleRecalcFromEdit}
            disabled={recalcEditLoading}
            className="px-4 py-1.5 rounded text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 disabled:bg-gray-700 text-white transition-colors whitespace-nowrap"
          >
            {recalcEditLoading ? "Processing..." : "Recalc from Edit"}
          </button>
          <span className="text-xs text-gray-500">
            Use current edited mask as base — cleanup small regions + fill gaps (min {minRegion}px)
          </span>
        </div>
      )}

      {/* API error */}
      {apiError && (
        <div className="bg-red-900/40 border border-red-700 text-red-300 text-sm rounded-lg p-2">
          {apiError}
        </div>
      )}

      {/* Tool hints */}
      {tool === "lasso" && (
        <p className="text-xs text-gray-500">
          Click and drag to draw a selection. Release to fill the area.
        </p>
      )}
      {tool === "magic" && (
        <p className="text-xs text-gray-500">
          Click to select same-color region. <strong>Ctrl+Drag</strong> to brush-erase from selection. Then click <strong>Fill Selection</strong>.
        </p>
      )}

      {/* Fill / Clear selection buttons for magic wand */}
      {hasSelection && (
        <div className="flex items-center gap-2">
          <button
            onClick={fillSelection}
            className="px-4 py-1.5 rounded text-xs font-semibold bg-purple-600 hover:bg-purple-500 text-white transition-colors"
          >
            Fill Selection
          </button>
          <button
            onClick={clearSelection}
            className="px-4 py-1.5 rounded text-xs font-medium bg-gray-700 text-gray-300 hover:bg-gray-600 transition-colors"
          >
            Clear Selection
          </button>
          <span className="text-xs text-gray-500">with active color</span>
        </div>
      )}

      {/* Canvas area */}
      <div className="relative inline-block" style={{ maxWidth: 700 }}>
        {imageUrl && (
          <img
            src={imageUrl}
            alt="Original"
            className="block w-full h-auto rounded"
            draggable={false}
          />
        )}
        <canvas
          ref={canvasRef}
          className="absolute top-0 left-0 w-full h-full rounded"
          style={{ opacity: opacity / 100, pointerEvents: "none" }}
        />
        <canvas
          ref={overlayRef}
          onMouseDown={onMouseDown}
          onMouseMove={onMouseMove}
          onMouseUp={onMouseUp}
          onMouseLeave={onMouseUp}
          className="absolute top-0 left-0 w-full h-full rounded"
          style={{ cursor: toolCursor[tool] || "default" }}
        />
      </div>

      {/* Active color indicator */}
      <div className="flex items-center gap-2 text-sm text-gray-400">
        Painting:
        <span
          className="inline-block w-4 h-4 rounded-full border border-gray-500"
          style={{ backgroundColor: activeColor.cssColor }}
        />
        <span>{activeColor.label}</span>
        <span className="text-gray-600">|</span>
        <span>Tool: {TOOLS.find((t) => t.id === tool)?.label}</span>
      </div>

      {/* Continue button */}
      <button
        onClick={handleContinue}
        disabled={!loaded}
        className="w-full py-3 bg-green-600 hover:bg-green-500 disabled:bg-gray-700 disabled:cursor-not-allowed text-white font-semibold rounded-lg transition-colors"
      >
        Extract Parts
      </button>
    </div>
  );
}
