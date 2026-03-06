import { useState } from "react";
import Lightbox from "./Lightbox";
import PartPreview from "./PartPreview";

export default function ResultsPanel({ jobId, parts, files }) {
  const baseUrl = "/api/results/" + jobId;
  const [lightboxIndex, setLightboxIndex] = useState(null);

  // Build a flat list of all viewable images for the lightbox
  const allImages = [];
  if (files.includes("nobg.png")) {
    allImages.push({ name: "No Background", src: `${baseUrl}/nobg.png` });
  }
  if (files.includes("mask.png")) {
    allImages.push({ name: "Mask", src: `${baseUrl}/mask.png` });
  }
  for (const name of parts) {
    allImages.push({ name, src: `${baseUrl}/parts/${name}.png` });
  }

  const openLightbox = (src) => {
    const idx = allImages.findIndex((img) => img.src === src);
    if (idx !== -1) setLightboxIndex(idx);
  };

  return (
    <div className="space-y-4">
      <h3 className="text-sm font-semibold text-gray-400 uppercase tracking-wider">
        Results
      </h3>

      {/* Intermediate files (nobg, mask) */}
      <div className="flex gap-4 flex-wrap">
        {files.includes("nobg.png") && (
          <div
            className="bg-gray-900 rounded-lg overflow-hidden w-40 cursor-pointer"
            onClick={() => openLightbox(`${baseUrl}/nobg.png`)}
          >
            <div className="checkerboard aspect-square flex items-center justify-center p-2">
              <img
                src={`${baseUrl}/nobg.png`}
                alt="No Background"
                className="max-w-full max-h-full object-contain"
              />
            </div>
            <div className="p-2 text-xs text-gray-400 text-center">
              No Background
            </div>
          </div>
        )}
        {files.includes("mask.png") && (
          <div
            className="bg-gray-900 rounded-lg overflow-hidden w-40 cursor-pointer"
            onClick={() => openLightbox(`${baseUrl}/mask.png`)}
          >
            <div className="aspect-square flex items-center justify-center p-2 bg-gray-800">
              <img
                src={`${baseUrl}/mask.png`}
                alt="Mask"
                className="max-w-full max-h-full object-contain"
              />
            </div>
            <div className="p-2 text-xs text-gray-400 text-center">Mask</div>
          </div>
        )}
      </div>

      {/* Parts grid */}
      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3">
        {parts.map((name) => (
          <PartPreview
            key={name}
            name={name}
            src={`${baseUrl}/parts/${name}.png`}
            onClick={() => openLightbox(`${baseUrl}/parts/${name}.png`)}
          />
        ))}
      </div>

      {/* Download buttons */}
      <div className="flex gap-3 pt-2">
        <a
          href={`/api/download-all/${jobId}`}
          className="px-4 py-2 bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium rounded-lg transition-colors"
        >
          Download All ZIP
        </a>
        {files.includes("character_layered.psd") && (
          <a
            href={`${baseUrl}/character_layered.psd`}
            className="px-4 py-2 bg-gray-700 hover:bg-gray-600 text-white text-sm font-medium rounded-lg transition-colors"
          >
            Download PSD
          </a>
        )}
      </div>

      {/* Lightbox modal */}
      {lightboxIndex !== null && (
        <Lightbox
          images={allImages}
          currentIndex={lightboxIndex}
          onClose={() => setLightboxIndex(null)}
          onNavigate={setLightboxIndex}
        />
      )}
    </div>
  );
}
