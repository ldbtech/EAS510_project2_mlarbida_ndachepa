import random 
import numpy as np
import json
from rule_engine import RuleEngine
from gymnasium import Env, spaces
"""
    The goal of this class to have complete sudoku setup with 
    any parameters.
    - Init state with zeros cell
    - Rules
    - fill_empty_cell
    - steps for reinforcement learning to take 
    - reset the board 
    - action what kind of step will the agent takes.
"""

class Sudoku(Env):
    metadata = {"render_modes": ["human", "ansi"]}
    def __init__(
            self, 
            num_cols: int = 9, 
            num_rows: int = 9,
            num_symbols: int | None = None,
            num_clues: int | None = None,
            max_steps: int | None = None,
            render_mode: str | None = None):

        super().__init__()

        self.num_cols = num_cols
        self.num_rows = num_rows
        self.num_symbols = (
            num_symbols if num_symbols is not None
            else max(num_rows, num_cols)
        )

        if min(num_rows, num_cols, self.num_symbols) <= 0:
            raise ValueError("Dimensions must greater then zero please.")
        
        if self.num_symbols < max(num_rows, num_cols):
            raise ValueError("Number of symbols should be equal to rows or cols numbers")

        self.num_cells = num_rows * num_cols

        self.num_clues = (
            num_clues if num_clues is not None
            else self.num_cells // 2
        )

        self.max_steps = (
            max_steps if max_steps is not None
            else self.num_cells * 4
        )

        if not 0 <= self.num_clues < self.num_cells:
            raise ValueError("Invalid number of clues..")

        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive..")
        
        self.render_mode = render_mode
        self.rule_engine = RuleEngine()
        self.subgrid = self.calculate_subgrid()

        self.board = self.init_state()
        self.step_count = 0
        self._episode_done = True

        self.action_space = spaces.Discrete(
            self.num_cells * self.num_symbols
        )

        self.observation_space = spaces.Box(
            low=0,
            high=self.num_symbols,
            shape=(self.num_rows, self.num_cols),
            dtype=np.int32
        )

    def init_state(self) -> np.ndarray:
        return np.zeros((self.num_rows, self.num_cols), dtype=np.int32)

    def calculate_subgrid(self) -> tuple[int, int]:
        candidates = []

        for br in range(1, self.num_rows + 1):
            for bc in range(1, self.num_cols + 1):

                if (self.num_rows % br == 0 and self.num_cols % bc == 0 and 
                    br * bc == self.num_cols):
                    candidates.append((br, bc))

        if not candidates:
            raise ValueError("Invalid Sudoku dimentions")

        return min(candidates, key=lambda pair: abs(pair[0] - pair[1]))

    def validate_sudoku(self, board: np.ndarray) -> bool:
        """
            - Validate board dimentions 
            - Subgrid dimentions 
            - Sudoku rules : does this board violate any rows, columns, or subgrid constrains 
            
        """

        return self.rule_engine.validate(
                board,
                (self.num_rows, self.num_cols),
                self.num_symbols,
               self.subgrid
       )

        """
            So instead of actually building sudoku without knowing if it has solution or not , we 
            build solution and start removing random values from it. 
        """
    def generate_solution(self) -> np.ndarray:
        br, bc = self.subgrid

        symbols = self.np_random.permutation(
            np.arange(1, self.num_symbols + 1)
        )

        rows = np.concatenate([
            self.np_random.permutation(
                np.arange(start, start + br)
            )
            for start in self.np_random.permutation(
                np.arange(0, self.num_rows, br)
            )
        ])

        cols = np.concatenate([
            self.np_random.permutation(
                np.arange(start, start + bc)
            )
            for start in self.np_random.permutation(
                np.arange(0, self.num_cols, bc)
            )
        ])

        board = self.init_state()

        for i, row in enumerate(rows):
            for j, col in enumerate(cols):
                index = (
                    bc * (row % br)
                    +row // br
                    + col
                ) % self.num_symbols

                board[i, j] = symbols[index]

        if not self.validate_sudoku(board):
            raise ValueError("Generated solution is invalid")

        return board

    # this will start taking off random values from the board that solution generate.
    def generate_puzzle(self) -> np.ndarray:
        # generate solution first 
        board = self.generate_solution()

        num_empty = self.num_cells - self.num_clues

        empty_indices = self.np_random.choice(
            self.num_cells,
            size=num_empty,
            replace=False
        )

        board.flat[empty_indices] = 0
        return board 

    def rules(self) -> dict:
        return {
            "empty_value": 0,
            "num_symbols": self.num_symbols,
            "unique_rows": True,
            "unique_columns": True,
            "unique_subgrids": True,
            "subgrid": self.subgrid,
            "board_shape": (
                self.num_rows,
                self.num_cols
            )
        }

    def step(self, action_id: int):

        if self._episode_done:
            raise RuntimeError("Call reset() before step()")

        row, col, symbol = self.action(action_id)

        self.step_count += 1

        valid_move = self.fill_empty_cell(
            row, col, symbol
        )

        reward = 1.0 if valid_move else -1.0

        mask = self.action_masks()

        solved = self.is_solved()
        dead_end = self.is_dead_end(mask)

        terminated = solved or dead_end

        if solved:
            reward += 10.0

        elif dead_end:
            reward -= 5.0

        truncated = (
            self.step_count >= self.max_steps
            and not terminated
        )

        self._episode_done = terminated or truncated

        info = {
            "valid_move": valid_move,
            "solved": solved,
            "dead_end": dead_end,
            "steps": self.step_count,
            "empty_cells": int(np.count_nonzero(self.board == 0)),
            "action_mask": mask
        }

        if self.render_mode == "human":
            self.render()

        return (
            self.board.copy(),
            reward,
            terminated,
            truncated,
            info
        )

    # reset the board
    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        self.step_count = 0

        if options is not None and "board" in options:

            board = np.asarray(options["board"])

            if not self.validate_sudoku(board):
                raise ValueError("Invalid initial board")

            if np.all(board != 0):
                raise ValueError("Initial board is already solved")

            self.board = board.astype(np.int32).copy()

        else:
            self.board = self.generate_puzzle()

        mask = self.action_masks()

        if self.is_dead_end(mask):
            raise ValueError("Initial board contains a dead end")

        self._episode_done = False

        info = {
            "empty_cells": int(np.count_nonzero(self.board == 0)),
            "action_mask": mask
        }

        if self.render_mode == "human":
            self.render()

        return self.board.copy(), info

    def action(self, action_id: int) -> tuple[int, int, int]:

        if not self.action_space.contains(action_id):
            raise ValueError("Invalid action id")

        action_id = int(action_id)

        row = action_id // (
            self.num_cols * self.num_symbols
        )

        col = (
            action_id // self.num_symbols
        ) % self.num_cols

        symbol = action_id % self.num_symbols + 1

        return row, col, symbol

    def encode_action(self, row: int, col: int, symbol: int) -> int:
        if not (
            0 <= row < self.num_rows
            and 0 <= col < self.num_cols
            and 1 <= symbol <= self.num_symbols
        ):
            raise ValueError("Invalid row, column or symbol")

        return (
            row * self.num_cols * self.num_symbols
            + col * self.num_symbols
            + symbol - 1
        )

    def fill_empty_cell(self, row: int, col:int, symbol:int) -> bool:
        if not (
            0 <= row < self.num_rows
            and 0 <= col < self.num_cols
            and 1 <= symbol <= self.num_symbols
        ):
            return False

        if self.board[row, col] != 0:
            return False

        candidate = self.board.copy()
        candidate[row, col] = symbol

        if not self.validate_sudoku(candidate):
            return False 

        self.board = candidate

        return True 

    """
        Action Mask: let's say we have 9 by 9 matrix that is 729 possible actions
        which in training may be redunant to train rl to take illegal actions instead we use mask
        which shows the agent which action is allow to be performed. 

        We can do it without but that means we have to make the agent have negative reward which can
          slow down the training.

    """
    def action_masks(self) -> np.ndarray:

        mask = np.zeros(
            self.action_space.n,
            dtype=bool
        )

        br, bc = self.subgrid

        for row, col in np.argwhere(self.board == 0):

            start_row = (row // br) * br
            start_col = (col // bc) * bc

            used_symbols = (
                set(self.board[row, :])
                | set(self.board[:, col])
                | set(
                    self.board[
                        start_row:start_row + br,
                        start_col:start_col + bc
                    ].flatten()
                )
            )

            for symbol in range(1, self.num_symbols + 1):

                if symbol not in used_symbols:

                    action_id = self.encode_action(
                        row, col, symbol
                    )

                    mask[action_id] = True

        return mask

    # check functions
    def is_solved(self) -> bool:
        return bool(
            np.all(self.board != 0)
            and self.validate_sudoku(self.board)
        )

    def is_dead_end(self, mask: np.ndarray) -> bool:

        mask = mask.reshape(
            self.num_rows,
            self.num_cols,
            self.num_symbols
        )

        empty_cells = self.board == 0

        no_candidates = ~mask.any(axis=2)

        return bool(
            np.any(empty_cells & no_candidates)
        )

    # cli rendering
    def render(self):

        br, bc = self.subgrid
        width = len(str(self.num_symbols))

        lines = []

        for row in range(self.num_rows):

            groups = []

            for start in range(0, self.num_cols, bc):

                group = " ".join(
                    str(value if value != 0 else ".").rjust(width)
                    for value in self.board[row, start:start + bc]
                )

                groups.append(group)

            line = " | ".join(groups)

            if row > 0 and row % br == 0:
                lines.append("-" * len(line))

            lines.append(line)

        output = "\n".join(lines)

        if self.render_mode == "human":
            print(output)

        elif self.render_mode == "ansi":
            return output
