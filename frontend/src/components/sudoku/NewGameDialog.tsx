import { useState } from "react";
import { Play } from "lucide-react";
import type { SudokuBackend } from "../../api/backend";
import type { AgentId } from "../../types/agents";
import type { BoardSpec, Difficulty } from "../../types/sudoku";
import { Button } from "../ui/Button";
import { Dialog } from "../ui/Dialog";
import { Field } from "../ui/Field";
import { AgentSelector } from "./AgentSelector";
import { BoardSizeSelector } from "./BoardSizeSelector";
import { DifficultySelector } from "./DifficultySelector";

export interface NewGameDialogProps {
  open: boolean;
  backend: SudokuBackend;
  starting: boolean;
  defaultSize?: number;
  defaultDifficulty?: Difficulty;
  defaultAgent?: AgentId;
  onClose: () => void;
  onStart: (
    size: number,
    difficulty: Difficulty,
    agentId: AgentId,
  ) => Promise<boolean>;
}

/**
 * New-game setup: size (backend-validated) + difficulty + solving agent.
 * Start stays disabled until the server accepts the board size.
 */
export function NewGameDialog({
  open,
  backend,
  starting,
  defaultSize = 9,
  defaultDifficulty = "medium",
  defaultAgent = "ddqn",
  onClose,
  onStart,
}: NewGameDialogProps) {
  const [difficulty, setDifficulty] = useState<Difficulty>(defaultDifficulty);
  const [agentId, setAgentId] = useState<AgentId>(defaultAgent);
  const [validSpec, setValidSpec] = useState<BoardSpec | null>(null);

  const handleStart = async () => {
    if (!validSpec || starting) return;
    const ok = await onStart(validSpec.size, difficulty, agentId);
    if (ok) onClose();
  };

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="New game"
      description="Pick a board size (4×4, 6×6, or 9×9), difficulty, and agent. Sizes are validated by the server before the puzzle is generated."
      footer={
        <>
          <Button variant="ghost" onClick={onClose} disabled={starting}>
            Cancel
          </Button>
          <Button
            onClick={handleStart}
            disabled={!validSpec || starting}
            loading={starting}
            icon={<Play className="size-4" aria-hidden />}
          >
            {validSpec ? `Start ${validSpec.size}×${validSpec.size}` : "Start"}
          </Button>
        </>
      }
    >
      <div className="space-y-5">
        <BoardSizeSelector
          backend={backend}
          initialSize={defaultSize}
          onValidation={setValidSpec}
        />
        <DifficultySelector value={difficulty} onChange={setDifficulty} />
        <Field label="Solving agent" hint="Which trained RL policy plays this puzzle.">
          <AgentSelector
            value={agentId}
            onChange={setAgentId}
            disabled={starting}
          />
        </Field>
      </div>
    </Dialog>
  );
}
