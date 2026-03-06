import ImageUploader from "./ImageUploader";

function Toggle({ label, checked, onChange, disabled }) {
  return (
    <label className="flex items-center gap-3 cursor-pointer select-none">
      <div className="relative">
        <input
          type="checkbox"
          checked={checked}
          onChange={(e) => onChange(e.target.checked)}
          disabled={disabled}
          className="sr-only peer"
        />
        <div className="w-10 h-6 bg-gray-700 rounded-full peer-checked:bg-blue-500 transition-colors" />
        <div className="absolute top-0.5 left-0.5 w-5 h-5 bg-white rounded-full shadow transition-transform peer-checked:translate-x-4" />
      </div>
      <span className="text-sm text-gray-300">{label}</span>
    </label>
  );
}

export default function OptionsPanel({
  removeBg,
  setRemoveBg,
  autoMask,
  setAutoMask,
  onMaskSelect,
  disabled,
}) {
  return (
    <div className="space-y-4 bg-gray-900 rounded-lg p-4">
      <h3 className="text-sm font-semibold text-gray-400 uppercase tracking-wider">
        Options
      </h3>
      <Toggle
        label="Remove Background"
        checked={removeBg}
        onChange={setRemoveBg}
        disabled={disabled}
      />
      <Toggle
        label="Auto Mask (AI body parts)"
        checked={autoMask}
        onChange={setAutoMask}
        disabled={disabled}
      />
      {!autoMask && (
        <ImageUploader
          label="Mask Image"
          onFileSelect={onMaskSelect}
          required
          disabled={disabled}
        />
      )}
    </div>
  );
}
