export default function PartPreview({ name, src, onClick }) {
  return (
    <div className="bg-gray-900 rounded-lg overflow-hidden">
      <div
        className="checkerboard aspect-square flex items-center justify-center p-2 cursor-pointer"
        onClick={onClick}
      >
        <img
          src={src}
          alt={name}
          className="max-w-full max-h-full object-contain"
        />
      </div>
      <div className="p-2 flex items-center justify-between">
        <span className="text-xs font-medium text-gray-300 truncate">
          {name}
        </span>
        <a
          href={src}
          download={`${name}.png`}
          className="text-xs text-blue-400 hover:text-blue-300 shrink-0 ml-2"
        >
          Save
        </a>
      </div>
    </div>
  );
}
