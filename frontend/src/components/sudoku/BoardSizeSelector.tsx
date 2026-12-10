import { useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Loader2 } from "lucide-react";
import type { SudokuBackend } from "../../api/backend";
import { specFromValidation } from "../../api/backend";
import type { BoardSpec } from "../../types/sudoku";
import { boxLayoutForSize, PRESET_SIZES } from "../../lib/sudoku";
import { cn } from "../ui/cn";

type CheckState = "checking" | "valid" | "invalid";

export interface BoardSizeSelectorProps {
  backend: SudokuBackend;
  initialSize?: number;
  onValidation: (spec: BoardSpec | null) => void;
}

/**
 * Board-size picker: one card per supported size (4×4, 6×6, 9×9 — the only
 * boards with trained RL checkpoints). Every choice is still confirmed by
 * the backend before it is accepted.
 */
export function BoardSizeSelector({
  backend,
  initialSize = 9,
  onValidation,
}: BoardSizeSelectorProps) {
  const supported = PRESET_SIZES as readonly number[];
  const [selected, setSelected] = useState<number>(
    supported.includes(initialSize) ? initialSize : 9,
  );
  const [check, setCheck] = useState<{
    state: CheckState;
    message: string;
  }>({ state: "checking", message: "Checking with server…" });

  const seqRef = useRef(0);
  const onValidationRef = useRef(onValidation);
  onValidationRef.current = onValidation;

  useEffect(() => {
    const seq = (seqRef.current += 1);
    setCheck({ state: "checking", message: "Checking with server…" });
    onValidationRef.current(null);
    void backend
      .validateBoardSize({ size: selected })
      .then((res) => {
        if (seq !== seqRef.current) return;
        if (res.valid) {
          setCheck({
            state: "valid",
            message: res.message ?? "Valid board size.",
          });
          onValidationRef.current(specFromValidation(res));
        } else {
          setCheck({
            state: "invalid",
            message: res.message ?? "Invalid board size.",
          });
          onValidationRef.current(null);
        }
      })
      .catch((err: unknown) => {
        if (seq !== seqRef.current) return;
        setCheck({
          state: "invalid",
          message: err instanceof Error ? err.message : "Validation failed.",
        });
        onValidationRef.current(null);
      });
  }, [selected, backend]);

  return (
    <div>
      <div className="grid grid-cols-3 gap-2" role="radiogroup" aria-label="Board sizes">
        {supported.map((size) => {
          const box = boxLayoutForSize(size);
          const active = selected === size;
          return (
            <button
              key={size}
              type="button"
              role="radio"
              aria-checked={active}
              onClick={() => setSelected(size)}
              className={cn(
                "cursor-pointer rounded-2xl border px-1 py-2.5 text-center transition-all duration-150 outline-none",
                "focus-visible:ring-2 focus-visible:ring-blue-500",
                active
                  ? "border-blue-600 bg-blue-600/[0.07] ring-2 ring-blue-500/25 dark:border-blue-500"
                  : "border-black/10 hover:border-black/30 dark:border-white/15 dark:hover:border-white/35",
              )}
            >
              <span className="block text-[15px] font-bold text-zinc-900 tabular-nums dark:text-white">
                {size}×{size}
              </span>
              <span className="mt-0.5 block text-[11px] font-medium text-zinc-500 tabular-nums dark:text-zinc-400">
                {box ? `${box.rows}×${box.cols}` : "—"}
              </span>
            </button>
          );
        })}
      </div>

      <p
        role={check.state === "invalid" ? "alert" : "status"}
        className={cn(
          "mt-2 flex items-center gap-1.5 text-[13px] leading-5 font-medium",
          check.state === "valid" && "text-emerald-700 dark:text-emerald-300",
          check.state === "invalid" && "text-red-600 dark:text-red-400",
          check.state === "checking" && "text-zinc-500 dark:text-zinc-400",
        )}
      >
        {check.state === "checking" && (
          <Loader2 className="size-4 animate-spin" aria-hidden />
        )}
        {check.state === "valid" && (
          <CheckCircle2 className="size-4" aria-hidden />
        )}
        {check.state === "invalid" && (
          <AlertCircle className="size-4" aria-hidden />
        )}
        {check.message}
      </p>
    </div>
  );
}
