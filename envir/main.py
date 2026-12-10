from envir import Sudoku
import numpy as np
import argparse
from agents.rl_algo import RLAlgorithms
from pathlib import Path
import json
def main():
    # algorith names#     names = ("double_q", "ddqn", "ppo")

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "evaluate", "play"], nargs="?", default="train")
    parser.add_argument("--algorithm", choices=["all", "random", *RLAlgorithms.names], default="all")
    parser.add_argument("--size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=102400)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--pool-size", type=int, default=128)
    parser.add_argument("--num-clues", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--puzzle-seed", type=int, default=42)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    runner = RLAlgorithms(size=args.size, seed=args.seed, pool_size=args.pool_size,
                          num_clues=args.num_clues, model_dir=args.model_dir)
    names = RLAlgorithms.names if args.algorithm == "all" else (args.algorithm,)
    if args.mode == "play":
        for name in names:
            print(f"\n{name}")
            runner.play(name, args.puzzle_seed)
        return
    if args.mode == "train":
        for name in names:
            if name != "random":
                runner.train(name, args.steps, args.force)
    if args.algorithm == "all":
        names = ("random", *names)
    results = []
    for name in names:
        model = None if name == "random" else runner.load(name)
        for held_out in (False, True):
            result = runner.evaluate(name, model, episodes=args.episodes, held_out=held_out)
            print(json.dumps(result, indent=2))
            results.append(result)
    result_file = "evaluation.json" if args.algorithm == "all" else f"evaluation_{args.algorithm}.json"
    (runner.model_dir / result_file).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    """
        Example of how to run the training 9 by 9: 
            python3 main.py train \
        --size 9 \
        --pool-size 1024 \
        --steps 102400 \
        --episodes 1000 \
        --model-dir models/experiments/9x9_pool_1024
    """
    main()

