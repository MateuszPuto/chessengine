from enum import Enum
import math

import torch
from torch.utils.data import Dataset
import chess
import chess.engine

import helperfuncs
import bitboards
import alphabeta
import mctsAZ
import mcts_custom


SearchType = Enum('SearchType', 'MINIMAX MCTS CUSTOM')
ReinforcementType = Enum('ReinforcementType', 'MC TD PARAM')

winner_to_num = {
    chess.WHITE: 1.0,
    chess.BLACK: -1.0,
    None: 0
}


class SearchDataset(Dataset):

    def __init__(self, size, transform, reinf, game_generator, *args):
        self.data = game_generator.get_dataset(size, reinf, *args)
        self.transform = transform

    def __getitem__(self, idx):
        item = self.data[idx]

        if self.transform is not None:
            item[0] = self.transform(item[0])

        return item

    def __len__(self):
        return len(self.data)


class GameGenerator:

    def __init__(
        self,
        max_moves,
        draw_cutoff,
        param,
        reinf_type,
        engine,
        stockfish_time=1.0,
        value_scale=400.0
    ):
        """
        max_moves:
            Maximum number of halfmoves.

        draw_cutoff:
            Draw threshold in centipawns.

        param:
            Weight assigned to Monte Carlo targets in PARAM mode.

        reinf_type:
            MC, TD or PARAM.

        engine:
            Initialized python-chess UCI engine.

        stockfish_time:
            Time allocated to each Stockfish evaluation.

        value_scale:
            Centipawn normalization factor for tanh.
        """

        self.MAX_MOVES = max_moves
        self.DRAW_CUTOFF = draw_cutoff
        self.PARAM = param
        self.reinf_type = reinf_type

        self.engine = engine
        self.stockfish_time = stockfish_time
        self.value_scale = value_scale

        if not 0.0 <= param <= 1.0:
            raise ValueError("PARAM must be between 0 and 1.")

        if value_scale <= 0:
            raise ValueError("value_scale must be positive.")

        self.stockfish_limit = chess.engine.Limit(
            time=stockfish_time
        )

    # ---------------------------------------------------------
    # Stockfish evaluation
    # ---------------------------------------------------------

    def score_position(self, board):
        """
        Returns a normalized Stockfish evaluation
        from White's perspective.

        Output range: approximately [-1, 1].
        """

        outcome = board.outcome(claim_draw=False)

        if outcome is not None:
            return winner_to_num[outcome.winner]

        info = self.engine.analyse(
            board,
            self.stockfish_limit
        )

        score = info["score"].pov(chess.WHITE)

        cp = score.score(mate_score=10000)

        return math.tanh(cp / self.value_scale)

    def evaluate_game(self, game):
        """
        Evaluate every position in a generated game.

        All evaluations are White-centric.
        """

        evaluations = []

        for node in game:
            board = self.get_node_board(node)

            evaluations.append(
                self.score_position(board)
            )

        return evaluations

    def determine_winner(self, evaluation):
        """
        Convert a Stockfish evaluation in centipawns
        into a continuous value target in [-1, 1].
        """

        return math.tanh(evaluation / self.value_scale)

    # ---------------------------------------------------------
    # Node utilities
    # ---------------------------------------------------------

    @staticmethod
    def get_node_board(node):
        """
        Extract the board from a search node.

        Alpha-beta uses a wrapper node, while the
        MCTS implementations expose state directly.
        """

        if hasattr(node, "get_node"):
            return node.get_node().state

        return node.state

    # ---------------------------------------------------------
    # Dataset generation
    # ---------------------------------------------------------

    def get_dataset(self, size, reinf, *args):
        """
        Generate a dataset containing at least `size`
        training examples.

        args[3] specifies the search algorithm.
        """

        dataset = []

        search_type = args[3]

        while len(dataset) < size:

            game = self.generate_game(*args)

            if not game:
                continue

            # Stockfish evaluation of every position.
            sf_values = self.evaluate_game(game)

            # Final position determines the game outcome.
            final_evaluation = sf_values[-1]

            # Convert normalized evaluation back to cp
            # for comparison with the draw threshold.
            final_cp = math.atanh(
                max(-0.999999, min(0.999999, final_evaluation))
            ) * self.value_scale

            winner = self.determine_winner(final_cp)
            outcome_value = winner_to_num[winner]

            # -------------------------------------------------
            # Construct value targets
            # -------------------------------------------------

            values = []

            if self.reinf_type == ReinforcementType.MC:

                values = [
                    outcome_value for _ in game
                ]

            elif self.reinf_type == ReinforcementType.TD:

                for i in range(len(game)):

                    if i + 1 < len(game):
                        values.append(sf_values[i + 1])
                    else:
                        values.append(outcome_value)

            elif self.reinf_type == ReinforcementType.PARAM:

                for i in range(len(game)):

                    if i + 1 < len(game):
                        td_value = sf_values[i + 1]

                        value = (
                            self.PARAM * outcome_value
                            + (1.0 - self.PARAM) * td_value
                        )

                    else:
                        value = outcome_value

                    values.append(value)

            else:
                raise ValueError(
                    f"Unknown reinforcement type: {self.reinf_type}"
                )

            # -------------------------------------------------
            # Construct training examples
            # -------------------------------------------------

            for i, node in enumerate(game):

                board = self.get_node_board(node)

                position = bitboards.bitboard_to_cnn_input(
                    bitboards.bitboard(board)
                ).unsqueeze(0)

                if search_type == SearchType.MINIMAX:

                    dataset.append([
                        position,
                        values[i]
                    ])

                elif search_type == SearchType.MCTS:

                    moves = [
                        move.uci() for move in node.moves
                    ]

                    probabilities = [
                        [moves[j], child.actionValue]
                        for j, child in enumerate(node.childNodes)
                    ]

                    policy = helperfuncs.policy_from_probability(
                        probabilities
                    )

                    dataset.append([
                        position,
                        values[i],
                        policy
                    ])

                elif search_type == SearchType.CUSTOM:

                    moves = [
                        move.uci() for move in node.moves
                    ]

                    choice_probability = node.choiceProbability

                    probabilities = [
                        [
                            moves[j],
                            choice_probability.value(j)
                        ]
                        for j in range(len(choice_probability.x))
                    ]

                    policy = helperfuncs.policy_from_probability(
                        probabilities
                    )

                    dataset.append([
                        position,
                        values[i],
                        policy
                    ])

                else:
                    raise ValueError(
                        f"Unknown search type: {search_type}"
                    )

        return dataset

    # ---------------------------------------------------------
    # Game generation
    # ---------------------------------------------------------

    def generate_game(
        self,
        board,
        nnet,
        encoder,
        search_tree,
        *args
    ):
        """
        Generate a game using the selected search algorithm.

        MINIMAX:
            depth, alpha, beta

        MCTS / CUSTOM:
            number of rollouts
        """

        board = board.copy()

        game = []
        moves = 0

        while not self.stop_cond(board, moves):

            if search_tree == SearchType.MINIMAX:

                node = alphabeta.alphabeta(
                    alphabeta.Node(board),
                    args[0],
                    args[1],
                    args[2],
                    nnet,
                    encoder
                )

                board = node.get_node().state

            elif search_tree == SearchType.MCTS:

                tree = mctsAZ.Mcts(
                    board,
                    nnet,
                    encoder
                )

                node = tree.search(args[0])
                board = node.state

            elif search_tree == SearchType.CUSTOM:

                tree = mcts_custom.Mcts(
                    board,
                    nnet,
                    encoder
                )

                node = tree.search(args[0])
                board = node.state

            else:
                raise ValueError(
                    f"Unknown search type: {search_tree}"
                )

            game.append(node)
            moves += 1

        return game

    # ---------------------------------------------------------
    # Termination
    # ---------------------------------------------------------

    def stop_cond(self, board, moves):
        """
        Stop when a terminal position is reached
        or the maximum number of halfmoves is exceeded.
        """

        if board.is_game_over(claim_draw=False):
            return True

        if moves >= self.MAX_MOVES:
            return True

        return False
