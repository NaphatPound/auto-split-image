import { useCallback, useEffect, useRef, useState } from "react";
import ImageUploader from "./components/ImageUploader";
import MaskEditor from "./components/MaskEditor";
import OptionsPanel from "./components/OptionsPanel";
import ResultsPanel from "./components/ResultsPanel";

export default function App() {
  const [imageFile, setImageFile] = useState(null);
  const [fullImageFile, setFullImageFile] = useState(null);
  const [maskFile, setMaskFile] = useState(null);
  const [removeBg, setRemoveBg] = useState(true);
  const [autoMask, setAutoMask] = useState(true);

  const [jobId, setJobId] = useState(null);
  // null → "processing" → "mask_ready" → "processing" → "complete"
  const [status, setStatus] = useState(null);
  const [progress, setProgress] = useState(0);
  const [step, setStep] = useState("");
  const [parts, setParts] = useState([]);
  const [files, setFiles] = useState([]);
  const [error, setError] = useState(null);

  const pollRef = useRef(null);

  // Poll for job status
  useEffect(() => {
    if (!jobId || status !== "processing") return;

    const poll = async () => {
      try {
        const res = await fetch(`/api/status/${jobId}`);
        const data = await res.json();

        if (data.error && data.status !== "processing") {
          setStatus("error");
          setError(data.error);
          return;
        }

        setProgress(data.progress);
        setStep(data.step);
        setParts(data.parts || []);
        setFiles(data.files || []);

        if (data.status === "complete") {
          setStatus("complete");
        } else if (data.status === "mask_ready") {
          setStatus("mask_ready");
        } else if (data.status === "error") {
          setStatus("error");
          setError(data.error);
        }
      } catch {
        // Network error — keep polling
      }
    };

    poll();
    pollRef.current = setInterval(poll, 1000);
    return () => clearInterval(pollRef.current);
  }, [jobId, status]);

  // Step 1: Upload & generate mask
  const handleProcess = useCallback(async () => {
    if (!imageFile) return;
    if (!autoMask && !maskFile) {
      setError("Please upload a mask image when Auto Mask is disabled.");
      return;
    }

    setError(null);
    setStatus("processing");
    setProgress(0);
    setStep("Uploading...");
    setParts([]);
    setFiles([]);
    setJobId(null);

    const form = new FormData();
    form.append("image", imageFile);
    if (fullImageFile) form.append("full_image", fullImageFile);
    if (maskFile) form.append("mask", maskFile);
    form.append("remove_bg", removeBg);
    form.append("auto_mask", autoMask);

    try {
      const res = await fetch("/api/process", { method: "POST", body: form });
      const data = await res.json();

      if (data.error) {
        setStatus("error");
        setError(data.error);
        return;
      }

      setJobId(data.job_id);
    } catch {
      setStatus("error");
      setError("Failed to connect to the server.");
    }
  }, [imageFile, fullImageFile, maskFile, removeBg, autoMask]);

  // Step 2: Send (edited) mask and extract parts
  const handleContinue = useCallback(
    async (maskBlob) => {
      if (!jobId) return;

      setStatus("processing");
      setStep("Extracting parts...");
      setProgress(45);

      const form = new FormData();
      if (maskBlob) {
        form.append("mask", maskBlob, "mask.png");
      }

      try {
        const res = await fetch(`/api/continue/${jobId}`, {
          method: "POST",
          body: form,
        });
        const data = await res.json();

        if (data.error) {
          setStatus("error");
          setError(data.error);
        }
        // Polling resumes automatically because status is now "processing"
      } catch {
        setStatus("error");
        setError("Failed to connect to the server.");
      }
    },
    [jobId],
  );

  const isProcessing = status === "processing";
  const isBusy = isProcessing || status === "mask_ready";

  // Pick best image URL for the mask editor background (use base image)
  const editorImageUrl =
    jobId &&
    `/api/results/${jobId}/${files.includes("nobg.png") ? "nobg.png" : "_base_image.png"}`;

  return (
    <div className="max-w-3xl mx-auto px-4 py-8 space-y-6">
      <h1 className="text-2xl font-bold text-white">
        Character Part Extractor
      </h1>
      <p className="text-sm text-gray-400">
        Upload a character image to split it into body-part layers.
      </p>

      {/* Base color image upload */}
      <ImageUploader
        label="Base Color Image (for mask generation)"
        onFileSelect={setImageFile}
        required
        disabled={isBusy}
      />

      {/* Full complete image upload (optional) */}
      <ImageUploader
        label="Full Complete Image (optional — for extraction)"
        onFileSelect={setFullImageFile}
        disabled={isBusy}
      />

      {/* Options */}
      <OptionsPanel
        removeBg={removeBg}
        setRemoveBg={setRemoveBg}
        autoMask={autoMask}
        setAutoMask={setAutoMask}
        onMaskSelect={setMaskFile}
        disabled={isBusy}
      />

      {/* Process button — only show before mask is ready */}
      {status !== "mask_ready" && (
        <button
          onClick={handleProcess}
          disabled={!imageFile || isBusy}
          className="w-full py-3 bg-blue-600 hover:bg-blue-500 disabled:bg-gray-700 disabled:cursor-not-allowed text-white font-semibold rounded-lg transition-colors"
        >
          {isProcessing ? "Generating Mask..." : "Process"}
        </button>
      )}

      {/* Progress bar */}
      {isProcessing && (
        <div className="space-y-1">
          <div className="flex justify-between text-xs text-gray-400">
            <span>{step}</span>
            <span>{progress}%</span>
          </div>
          <div className="h-2 bg-gray-800 rounded-full overflow-hidden">
            <div
              className="h-full bg-blue-500 rounded-full transition-all duration-500"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>
      )}

      {/* Step 2: Mask editor — always shown after mask generation */}
      {status === "mask_ready" && jobId && (
        <MaskEditor
          imageUrl={editorImageUrl}
          maskUrl={`/api/results/${jobId}/mask.png`}
          jobId={jobId}
          onContinue={handleContinue}
        />
      )}

      {/* Error */}
      {error && (
        <div className="bg-red-900/40 border border-red-700 text-red-300 text-sm rounded-lg p-3">
          {error}
        </div>
      )}

      {/* Results */}
      {status === "complete" && jobId && (
        <ResultsPanel jobId={jobId} parts={parts} files={files} />
      )}
    </div>
  );
}
