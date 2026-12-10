import { Grid3x3, Moon, Plus, Sun } from "lucide-react";
import { Badge } from "../ui/Badge";
import { Button, IconButton } from "../ui/Button";
import { cn } from "../ui/cn";

export type AppView = "solve" | "race" | "performance" | "train";

const NAV: Array<{ id: AppView; label: string }> = [
  { id: "solve", label: "Solve" },
  { id: "race", label: "Race" },
  { id: "performance", label: "Performance" },
  { id: "train", label: "Train" },
];

export interface HeaderProps {
  backendId: "mock" | "http";
  theme: "light" | "dark";
  view: AppView;
  onViewChange: (view: AppView) => void;
  onToggleTheme: () => void;
  onNewGame: () => void;
}

/** Sticky app header: brand, view nav, backend badge, theme toggle, new-game. */
export function Header({
  backendId,
  theme,
  view,
  onViewChange,
  onToggleTheme,
  onNewGame,
}: HeaderProps) {
  return (
    <header className="sticky top-0 z-40 border-b border-black/[0.07] bg-white/75 backdrop-blur-xl dark:border-white/10 dark:bg-black/60">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-3 px-4 sm:px-6">
        <div className="flex items-center gap-2.5">
          <span
            aria-hidden
            className="grid size-9 place-items-center rounded-[12px] bg-blue-600 text-white dark:bg-blue-500"
          >
            <Grid3x3 className="size-5" />
          </span>
          <span className="text-[17px] font-bold tracking-tight text-zinc-900 dark:text-white">
            Sudoku
          </span>
          <Badge variant={backendId === "mock" ? "neutral" : "success"} className="hidden sm:inline-flex">
            {backendId === "mock" ? "Mock backend" : "Live backend"}
          </Badge>
        </div>

        <nav
          aria-label="Views"
          className="absolute left-1/2 hidden -translate-x-1/2 items-center gap-1 rounded-full bg-black/[0.05] p-1 md:flex dark:bg-white/10"
        >
          {NAV.map((item) => (
            <button
              key={item.id}
              type="button"
              aria-current={view === item.id ? "page" : undefined}
              onClick={() => onViewChange(item.id)}
              className={cn(
                "cursor-pointer rounded-full px-4 py-1.5 text-[13px] font-semibold transition-all duration-150",
                "outline-none focus-visible:ring-2 focus-visible:ring-blue-500",
                view === item.id
                  ? "bg-white text-zinc-900 shadow-[0_1px_3px_rgba(0,0,0,0.12)] dark:bg-zinc-700 dark:text-white"
                  : "text-zinc-500 hover:text-zinc-800 dark:text-zinc-400 dark:hover:text-zinc-100",
              )}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="flex items-center gap-1.5 sm:gap-2">
          <IconButton
            label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            onClick={onToggleTheme}
          >
            {theme === "dark" ? (
              <Sun className="size-5" aria-hidden />
            ) : (
              <Moon className="size-5" aria-hidden />
            )}
          </IconButton>
          {view === "solve" && (
            <Button size="sm" onClick={onNewGame} icon={<Plus className="size-4" aria-hidden />}>
              <span className="hidden sm:inline">New game</span>
              <span className="sm:hidden">New</span>
            </Button>
          )}
        </div>
      </div>
      {/* Mobile nav sits under the bar since there is no room beside it. */}
      <nav
        aria-label="Views"
        className="flex items-center justify-center gap-1 px-4 pb-2 md:hidden"
      >
        {NAV.map((item) => (
          <button
            key={item.id}
            type="button"
            aria-current={view === item.id ? "page" : undefined}
            onClick={() => onViewChange(item.id)}
            className={cn(
              "cursor-pointer rounded-full px-4 py-1.5 text-[13px] font-semibold transition-all duration-150",
              "outline-none focus-visible:ring-2 focus-visible:ring-blue-500",
              view === item.id
                ? "bg-black/[0.07] text-zinc-900 dark:bg-white/12 dark:text-white"
                : "text-zinc-500 dark:text-zinc-400",
            )}
          >
            {item.label}
          </button>
        ))}
      </nav>
    </header>
  );
}
