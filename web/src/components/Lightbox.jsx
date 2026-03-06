import { useCallback, useEffect } from "react";

export default function Lightbox({ images, currentIndex, onClose, onNavigate }) {
  const current = images[currentIndex];

  const goPrev = useCallback(
    () => onNavigate((currentIndex - 1 + images.length) % images.length),
    [currentIndex, images.length, onNavigate],
  );

  const goNext = useCallback(
    () => onNavigate((currentIndex + 1) % images.length),
    [currentIndex, images.length, onNavigate],
  );

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft") goPrev();
      else if (e.key === "ArrowRight") goNext();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, goPrev, goNext]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm"
      onClick={onClose}
    >
      {/* Close button */}
      <button
        onClick={onClose}
        className="absolute top-4 right-4 text-gray-400 hover:text-white text-3xl leading-none z-10"
      >
        &times;
      </button>

      {/* Prev arrow */}
      <button
        onClick={(e) => { e.stopPropagation(); goPrev(); }}
        className="absolute left-4 top-1/2 -translate-y-1/2 w-10 h-10 flex items-center justify-center rounded-full bg-gray-800/70 hover:bg-gray-700 text-white text-xl z-10"
      >
        &#8249;
      </button>

      {/* Image + label */}
      <div
        className="flex flex-col items-center max-w-[85vw] max-h-[85vh]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="checkerboard rounded-lg overflow-hidden flex items-center justify-center">
          <img
            src={current.src}
            alt={current.name}
            className="max-w-[85vw] max-h-[75vh] object-contain"
          />
        </div>
        <div className="mt-3 flex items-center gap-4">
          <span className="text-sm font-medium text-gray-200">
            {current.name}
          </span>
          <span className="text-xs text-gray-500">
            {currentIndex + 1} / {images.length}
          </span>
          <a
            href={current.src}
            download={`${current.name}.png`}
            className="text-xs text-blue-400 hover:text-blue-300"
          >
            Download
          </a>
        </div>
      </div>

      {/* Next arrow */}
      <button
        onClick={(e) => { e.stopPropagation(); goNext(); }}
        className="absolute right-4 top-1/2 -translate-y-1/2 w-10 h-10 flex items-center justify-center rounded-full bg-gray-800/70 hover:bg-gray-700 text-white text-xl z-10"
      >
        &#8250;
      </button>
    </div>
  );
}
