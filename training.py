"""
Self-play training using the repository's ORIGINAL mcts_custom.Mcts.

Run from the chessengine repository root:
    python training.py --games 8 --rollouts 64 --train-steps 200

The existing custom search is retained. Two narrow runtime adapters repair its
hard-coded CUDA evaluation path and make its policy helper accept the actual
[batch, 64] outputs produced by net.Net when given [batch, 256] embeddings.
No PUCT search is implemented here.

Value convention:
    The network predicts side-to-move win-equivalent probability. For games
    reaching the ply cap, Stockfish WDL expectation supplies the value target;
    decisive games and genuine terminal draws use the game result. This matches
    mcts_custom.backup(), which changes perspective using 1 - value.
"""

from __future__ import annotations

import argparse
import random
import time
from collections import deque
from pathlib import Path

import chess
import torch
import torch.nn.functional as F
import chess.engine

import autoencoder
import bitboards
import helperfuncs
import mcts_custom
import net


# ---------------------------------------------------------------------------
# Device-safe adapters for the existing custom MCTS
# ---------------------------------------------------------------------------

_ACTIVE_DEVICE = torch.device("cpu")


def custom_evaluate(position, nn, encoder):
    """
    Drop-in replacement for mcts_custom.evaluate.

    The original calls .cuda() unconditionally and adds an extra batch
    dimension before Net.forward(). That extra dimension makes Net.softmax
    normalize across a singleton dimension. Feeding [1, 256] produces the
    intended [1, 64] policy distributions.
    """
    with torch.inference_mode():
        x = bitboards.bitboard_to_cnn_input(
            bitboards.bitboard(position)
        ).unsqueeze(0).to(device=_ACTIVE_DEVICE, dtype=torch.float32)
        embedding = encoder.encode(x).reshape(1, -1)
        value, policy = nn(embedding)
        return value.reshape(-1)[0], policy


def custom_probability_distribution(policy, board):
    """
    Drop-in replacement for helperfuncs.probability_distribution.

    Preserves the repository's move prior definition:
        P(move) = P(from_square) * P(to_square)
    and its exact square indexing convention.
    """
    from_probs = policy[0].detach().reshape(-1, 64)[0].cpu().tolist()
    to_probs = policy[1].detach().reshape(-1, 64)[0].cpu().tolist()

    rank = {"a": 0, "b": 1, "c": 2, "d": 3,
            "e": 4, "f": 5, "g": 6, "h": 7}
    file_index = {"1": 7, "2": 6, "3": 5, "4": 4,
                  "5": 3, "6": 2, "7": 1, "8": 0}

    result = []
    for move in board.legal_moves:
        uci = move.uci()
        from_idx = rank[uci[0]] + 8 * file_index[uci[1]]
        to_idx = rank[uci[2]] + 8 * file_index[uci[3]]
        result.append([uci, float(from_probs[from_idx] * to_probs[to_idx])])

    return result


# Patch only the two dependencies used by mcts_custom.Node.expand().
# The Mcts, Node, Fraction, choose, expand, backup and search algorithms remain
# the repository's own implementations.
mcts_custom.evaluate = custom_evaluate
helperfuncs.probability_distribution = custom_probability_distribution


# ---------------------------------------------------------------------------
# Self-play data
# ---------------------------------------------------------------------------

def encode_position(board: chess.Board) -> torch.Tensor:
    return bitboards.bitboard_to_cnn_input(
        bitboards.bitboard(board)
    ).to(dtype=torch.uint8, device="cpu")


def root_policy_target(root, board: chess.Board) -> torch.Tensor:
    """
    Convert the custom search's Fraction choice probabilities to the existing
    two 64-way policy target format. Uses helperfuncs.policy_from_probability,
    including its square-root factorization convention.
    """
    if root.choiceProbability is None:
        raise RuntimeError(
            "Custom MCTS did not initialize root.choiceProbability. "
            "Use at least one rollout."
        )

    moves = list(board.legal_moves)
    fraction = root.choiceProbability
    if len(moves) != len(fraction.x):
        raise RuntimeError(
            f"Root policy/move mismatch: {len(fraction.x)} weights for "
            f"{len(moves)} legal moves."
        )

    move_distribution = [
        [move.uci(), max(0.0, float(fraction.value(i)))]
        for i, move in enumerate(moves)
    ]

    total = sum(item[1] for item in move_distribution)
    if total <= 1e-12:
        move_distribution = [[move.uci(), 1.0 / len(moves)] for move in moves]
    else:
        move_distribution = [[uci, prob / total] for uci, prob in move_distribution]

    # Returns [2,64] and deliberately mirrors the project's original target
    # decomposition rather than inventing a new policy representation.
    return helperfuncs.policy_from_probability(move_distribution)


def side_to_move_result(board: chess.Board, outcome) -> float:
    if outcome.winner is None:
        return 0.5
    return 1.0 if outcome.winner == board.turn else 0.0


def stockfish_value(engine, board: chess.Board, depth: int) -> float:
    """Return Stockfish WDL expectation from the side-to-move perspective."""
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    score = info["score"].pov(board.turn)
    # The Stockfish WDL model maps centipawn/mate scores to calibrated
    # win/draw/loss probabilities. expectation() is in [0, 1].
    wdl = score.wdl(model="sf", ply=board.ply())
    return float(wdl.expectation())


def play_game(model_net, encoder, device, rollouts, max_plies,
              stockfish_engine=None, stockfish_depth=10, stockfish_every=4):
    board = chess.Board()
    records = []

    for ply in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break

        # Save the pre-move position and use the exact custom MCTS.
        position = encode_position(board)
        tree = mcts_custom.Mcts(board.copy(stack=True), model_net, encoder)
        selected_node = tree.search(rollouts)
        root = tree.root

        target_policy = root_policy_target(root, board)
        records.append((position, board.copy(stack=False), target_policy))

        # mcts_custom.search returns a child Node. Its nodeNum is the index in
        # the root's legal-move ordering used by mcts_custom.expand().
        legal_moves = list(board.legal_moves)
        if selected_node is not None and 0 <= selected_node.nodeNum < len(legal_moves):
            selected_move = legal_moves[selected_node.nodeNum]
        else:
            # Defensive fallback for edge cases where the original search's
            # best-child scan returns None (e.g. all child actionValues == 0).
            weights = [
                max(0.0, float(root.choiceProbability.value(i)))
                for i in range(len(legal_moves))
            ]
            if sum(weights) <= 1e-12:
                selected_move = random.choice(legal_moves)
            else:
                selected_move = random.choices(legal_moves, weights=weights, k=1)[0]

        board.push(selected_move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        # A max-ply cutoff is explicitly treated as a draw.
        result_white = 0.5
        result_text = "max_plies_draw"
    else:
        result_white = (
            0.5 if outcome.winner is None
            else (1.0 if outcome.winner == chess.WHITE else 0.0)
        )
        result_text = outcome.result()

    samples = []
    cutoff_game = outcome is None
    if cutoff_game and stockfish_engine is None:
        raise RuntimeError(
            "A game reached --max-plies but no Stockfish engine is available. "
            "Provide a working --stockfish-path."
        )

    for index, (position, saved_board, policy) in enumerate(records):
        if cutoff_game:
            # Keep a regularly spaced subset to control engine cost. Always
            # include the first position; other positions are selected by stride.
            if index % stockfish_every != 0:
                continue
            value = stockfish_value(stockfish_engine, saved_board, stockfish_depth)
        else:
            # Decisive games and genuine terminal draws retain their actual
            # game-result supervision.
            turn = saved_board.turn
            if result_white == 0.5:
                value = 0.5
            else:
                white_won = result_white == 1.0
                side_to_move_won = white_won if turn == chess.WHITE else not white_won
                value = 1.0 if side_to_move_won else 0.0
        samples.append((position, value, policy))

    return samples, result_text, len(records)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.data = deque(maxlen=capacity)

    def __len__(self):
        return len(self.data)

    def add_many(self, samples):
        self.data.extend(samples)

    def sample(self, batch_size):
        return random.sample(self.data, batch_size)

    def save(self, path):
        torch.save({"capacity": self.data.maxlen, "data": list(self.data)}, path)

    def load(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.data = deque(state["data"], maxlen=state["capacity"])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_batch(model_net, encoder, optimizer, batch, device, amp, scaler, freeze_encoder):
    positions, values, policies = batch
    positions = positions.to(device=device, dtype=torch.float32, non_blocking=True)
    values = values.to(device=device, dtype=torch.float32, non_blocking=True)
    policies = policies.to(device=device, dtype=torch.float32, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)
    use_amp = amp and device.type == "cuda"

    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        embeddings = encoder.encode(positions).reshape(positions.shape[0], -1)
        value_hat, policy_hat = model_net(embeddings)
        value_hat = value_hat.reshape(-1)
        policy_from, policy_to = policy_hat[0], policy_hat[1]

        value_loss = F.mse_loss(value_hat.float(), values)
        # Net.forward returns normalized probabilities; clamp before log.
        log_from = policy_from.float().clamp_min(1e-8).log()
        log_to = policy_to.float().clamp_min(1e-8).log()
        from_loss = -(policies[:, 0] * log_from).sum(dim=-1).mean()
        to_loss = -(policies[:, 1] * log_to).sum(dim=-1).mean()
        policy_loss = 0.5 * (from_loss + to_loss)
        loss = value_loss + policy_loss

    if use_amp and scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        parameters = list(model_net.parameters())
        if not freeze_encoder:
            parameters += list(encoder.parameters())
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        parameters = list(model_net.parameters())
        if not freeze_encoder:
            parameters += list(encoder.parameters())
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()

    return {
        "loss": float(loss.detach()),
        "value": float(value_loss.detach()),
        "policy": float(policy_loss.detach()),
    }


def train_replay(model_net, encoder, optimizer, replay, device, cfg, scaler):
    model_net.train()
    encoder.train()
    totals = {"loss": 0.0, "value": 0.0, "policy": 0.0}
    steps = 0

    for _ in range(cfg["train_steps"]):
        if len(replay) < cfg["batch_size"]:
            break
        samples = replay.sample(cfg["batch_size"])
        batch = (
            torch.stack([x[0] for x in samples]),
            torch.tensor([x[1] for x in samples], dtype=torch.float32),
            torch.stack([x[2] for x in samples]),
        )
        metrics = train_batch(
            model_net, encoder, optimizer, batch, device,
            cfg["amp"], scaler, cfg["freeze_encoder"]
        )
        for key in totals:
            totals[key] += metrics[key]
        steps += 1

    return {key: value / max(steps, 1) for key, value in totals.items()}, steps


# ---------------------------------------------------------------------------
# Setup / checkpointing
# ---------------------------------------------------------------------------

def load_weights(module, path, device):
    if not path:
        return
    path = Path(path)
    if not path.is_file():
        print(f"WARNING: checkpoint not found, keeping initialized weights: {path}")
        return
    state = torch.load(path, map_location=device, weights_only=False)
    if isinstance(state, dict):
        for key in ("state_dict", "model", "encoder", "network"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    module.load_state_dict(state, strict=True)
    print(f"Loaded weights from {path}")


def main():
    parser = argparse.ArgumentParser(description="Self-play training with mcts_custom.py")
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--rollouts", type=int, default=64)
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--max-plies", type=int, default=250)
    parser.add_argument("--stockfish-path", default="/bin/stockfish")
    parser.add_argument("--stockfish-depth", type=int, default=10)
    parser.add_argument("--stockfish-every", type=int, default=4,
                        help="For max-ply games, Stockfish-score every Nth position")
    parser.add_argument("--replay-capacity", type=int, default=100_000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--encoder-checkpoint", default="autoencoderftest2.pt")
    parser.add_argument("--network-checkpoint", default="")
    parser.add_argument("--resume", default="")
    parser.add_argument("--output-dir", default="runs/custom_mcts")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.stockfish_depth < 1 or args.stockfish_every < 1:
        parser.error("--stockfish-depth and --stockfish-every must be >= 1")

    global _ACTIVE_DEVICE
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device != "auto":
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    _ACTIVE_DEVICE = device

    cfg = vars(args)
    cfg["amp"] = not args.no_amp
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    encoder = autoencoder.autoencoder().to(device)
    model_net = net.Net().to(device)
    load_weights(encoder, args.encoder_checkpoint, device)
    load_weights(model_net, args.network_checkpoint, device)

    if args.freeze_encoder:
        encoder.requires_grad_(False)

    groups = [{"params": model_net.parameters(), "lr": args.lr}]
    if not args.freeze_encoder:
        groups.append({"params": encoder.parameters(), "lr": args.encoder_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg["amp"] and device.type == "cuda"))
    replay = ReplayBuffer(args.replay_capacity)
    start_iteration = 0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        encoder.load_state_dict(checkpoint["encoder"])
        model_net.load_state_dict(checkpoint["network"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_iteration = checkpoint["iteration"] + 1
        replay_path = Path(args.resume).with_name("replay_buffer.pt")
        if replay_path.exists():
            replay.load(replay_path)

    print(f"Device: {device}")
    print(f"Custom MCTS: {Path(mcts_custom.__file__).resolve()}")
    print(f"Network parameters: {sum(p.numel() for p in model_net.parameters()):,}")
    print("Value target: side-to-move win-equivalent probability (Stockfish WDL on ply cap)")
    print(
        f"Stockfish: {args.stockfish_path} | depth={args.stockfish_depth} | "
        f"max-ply sampling every {args.stockfish_every} positions"
    )

    try:
        stockfish_engine = chess.engine.SimpleEngine.popen_uci(args.stockfish_path)
    except (OSError, chess.engine.EngineError) as exc:
        raise RuntimeError(
            f"Could not start Stockfish at {args.stockfish_path!r}. "
            "Install Stockfish or pass its executable path with --stockfish-path."
        ) from exc

    try:
        for iteration in range(start_iteration, args.iterations):
            started = time.time()
            encoder.eval()
            model_net.eval()
            new_samples = []
            results = {}

            for game_idx in range(args.games):
                samples, result, plies = play_game(
                    model_net, encoder, device, args.rollouts, args.max_plies,
                    stockfish_engine=stockfish_engine,
                    stockfish_depth=args.stockfish_depth,
                    stockfish_every=args.stockfish_every,
                )
                new_samples.extend(samples)
                results[result] = results.get(result, 0) + 1
                print(
                    f"  game {game_idx + 1}/{args.games}: {result}; "
                    f"{plies} plies; {len(samples)} training positions"
                )

            replay.add_many(new_samples)
            metrics, steps = train_replay(
                model_net, encoder, optimizer, replay, device, cfg, scaler
            )

            print(
                f"Iteration {iteration + 1}/{args.iterations} | "
                f"added={len(new_samples):,} replay={len(replay):,} "
                f"results={results} steps={steps} metrics={metrics} "
                f"elapsed={time.time() - started:.1f}s"
            )

            checkpoint = {
                "iteration": iteration,
                "encoder": encoder.state_dict(),
                "network": model_net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": cfg,
            }
            torch.save(checkpoint, output / "latest.pt")
            replay.save(output / "replay_buffer.pt")
            torch.save(checkpoint, output / f"iteration_{iteration + 1:05d}.pt")

        print(f"Finished. Checkpoints saved in {output.resolve()}")
    finally:
        stockfish_engine.quit()


if __name__ == "__main__":
    main()
