import numpy as np
from neural_network import NeuralNetwork
from tictactoe_game import TicTacToe
import random
import os

class TicTacToeAI:
    """Neural network based tic-tac-toe player"""
    def __init__(self, model_path='tictactoe_model.pkl'):
        # Enhanced Network: 9 -> 36 -> 36 -> 18 -> 9 (deeper for better pattern recognition)
        self.nn = NeuralNetwork(
            layer_sizes=[9, 36, 36, 18, 9],
            activations=['relu', 'relu', 'relu', 'linear'],
            loss='mse'
        )
        self.model_path = model_path
        self.game_history = []  # Store current game for learning
        self.games_played = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0
    
    def predict_move(self, board, valid_moves, record=True):
        """Predict best move given board state"""
        # Get move scores from network
        board_input = board.reshape(1, -1)
        move_scores = self.nn.forward(board_input)[0]
        
        # Mask invalid moves
        masked_scores = np.full(9, -np.inf)
        masked_scores[valid_moves] = move_scores[valid_moves]
        
        move = np.argmax(masked_scores)
        
        # Record move for learning
        if record:
            self.game_history.append((board.copy(), move, None))  # player set later
        
        return move
    
    def record_human_move(self, board, move):
        """Record human move for learning"""
        self.game_history.append((board.copy(), move, None))
    
    def start_game(self):
        """Start recording a new game"""
        self.game_history = []
    
    def end_game(self, winner, ai_player):
        """End game and learn from it with improved reward system"""
        if len(self.game_history) == 0:
            return []
        
        # Update stats
        self.games_played += 1
        if winner == ai_player:
            self.wins += 1
        elif winner == -ai_player:
            self.losses += 1
        else:
            self.draws += 1
        
        # Convert game history to training data with temporal credit assignment
        training_data = []
        num_moves = len(self.game_history)
        
        for i, (board, move, _) in enumerate(self.game_history):
            # Determine which player made this move
            num_pieces = np.sum(np.abs(board))
            move_player = 1 if num_pieces % 2 == 0 else -1
            
            # Create target
            target = np.zeros(9)
            
            # Enhanced reward system with temporal discounting
            # Later moves get more credit/blame
            temporal_weight = (i + 1) / num_moves
            
            # Assign reward based on outcome
            if winner == move_player:
                # Winning moves - higher reward for later moves
                target[move] = 0.5 + (0.5 * temporal_weight)
            elif winner == -move_player:
                # Losing moves - higher penalty for later moves
                target[move] = -0.5 - (0.5 * temporal_weight)
            else:
                # Draw - slight positive for defensive play
                target[move] = 0.2
            
            # Bonus for strategic positions (center and corners)
            if move == 4:  # Center
                target[move] += 0.1
            elif move in [0, 2, 6, 8]:  # Corners
                target[move] += 0.05
            
            training_data.append((board, target, winner))
        
        return training_data
    
    def learn_from_game(self, training_data, learning_rate=0.01):
        """Learn from a single game with enhanced training"""
        if len(training_data) == 0:
            return
        
        X = np.array([state for state, _, _ in training_data])
        y = np.array([target for _, target, _ in training_data])
        
        # More intensive training on each game (20 epochs for deeper learning)
        self.nn.train(X, y, epochs=20, learning_rate=learning_rate, verbose=False)
    
    def save_model(self):
        """Save the trained model with stats"""
        model_data = {
            'nn_data': None,  # Will be filled by nn.save
            'games_played': self.games_played,
            'wins': self.wins,
            'losses': self.losses,
            'draws': self.draws
        }
        
        # Save neural network
        self.nn.save(self.model_path)
        
        # Save stats separately
        import pickle
        stats_path = self.model_path.replace('.pkl', '_stats.pkl')
        with open(stats_path, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self):
        """Load a previously trained model with stats"""
        if self.nn.load(self.model_path):
            # Try to load stats
            import pickle
            stats_path = self.model_path.replace('.pkl', '_stats.pkl')
            try:
                with open(stats_path, 'rb') as f:
                    model_data = pickle.load(f)
                    self.games_played = model_data.get('games_played', 0)
                    self.wins = model_data.get('wins', 0)
                    self.losses = model_data.get('losses', 0)
                    self.draws = model_data.get('draws', 0)
            except:
                pass  # Stats file doesn't exist, use defaults
            
            print(f"Model loaded from {self.model_path}")
            return True
        return False
    
    def train_from_games(self, game_data, epochs=100, learning_rate=0.01):
        """Train network from recorded games"""
        if len(game_data) == 0:
            return
        
        X = np.array([state for state, _, _ in game_data])
        y = np.array([target for _, target, _ in game_data])
        
        print(f"\nTraining on {len(game_data)} positions...")
        self.nn.train(X, y, epochs=epochs, learning_rate=learning_rate, verbose=False)
        print("Training complete!")

def generate_training_data(num_games=1000, strategic_ratio=0.9):
    """Generate training data from strategic self-play"""
    game_data = []
    
    for _ in range(num_games):
        game = TicTacToe()
        game_history = []
        
        while not game.is_game_over():
            board_state = game.board.copy()
            valid_moves = game.get_valid_moves()
            
            # Highly strategic play (90% strategic, 10% random for exploration)
            move = strategic_move(game) if random.random() < strategic_ratio else random.choice(valid_moves)
            
            game_history.append((board_state, move, game.current_player))
            game.make_move(move)
        
        # Assign rewards based on outcome with temporal weighting
        winner = game.check_winner()
        num_moves = len(game_history)
        
        for i, (state, move, player) in enumerate(game_history):
            target = np.zeros(9)
            
            # Temporal credit assignment - later moves matter more
            temporal_weight = (i + 1) / num_moves
            
            # Enhanced reward system
            if winner == player:
                target[move] = 0.5 + (0.5 * temporal_weight)  # Winning move
            elif winner == -player:
                target[move] = -0.5 - (0.5 * temporal_weight)  # Losing move
            else:
                target[move] = 0.2  # Draw (defensive play)
            
            # Strategic position bonuses
            if move == 4:  # Center
                target[move] += 0.1
            elif move in [0, 2, 6, 8]:  # Corners
                target[move] += 0.05
            
            game_data.append((state, target, winner))
    
    return game_data

def strategic_move(game):
    """Advanced strategic move selection with fork detection"""
    valid_moves = game.get_valid_moves()
    
    # Priority 1: Win immediately
    for move in valid_moves:
        test_game = TicTacToe()
        test_game.board = game.board.copy()
        test_game.current_player = game.current_player
        test_game.make_move(move)
        if test_game.check_winner() == game.current_player:
            return move
    
    # Priority 2: Block opponent from winning
    for move in valid_moves:
        test_game = TicTacToe()
        test_game.board = game.board.copy()
        test_game.current_player = -game.current_player
        test_game.make_move(move)
        if test_game.check_winner() == -game.current_player:
            return move
    
    # Priority 3: Create a fork (two ways to win)
    fork_moves = []
    for move in valid_moves:
        test_game = TicTacToe()
        test_game.board = game.board.copy()
        test_game.current_player = game.current_player
        test_game.make_move(move)
        
        # Count winning opportunities after this move
        winning_moves = 0
        for next_move in test_game.get_valid_moves():
            test_game2 = TicTacToe()
            test_game2.board = test_game.board.copy()
            test_game2.current_player = game.current_player
            test_game2.make_move(next_move)
            if test_game2.check_winner() == game.current_player:
                winning_moves += 1
        
        if winning_moves >= 2:
            fork_moves.append(move)
    
    if fork_moves:
        return random.choice(fork_moves)
    
    # Priority 4: Block opponent's fork
    for move in valid_moves:
        test_game = TicTacToe()
        test_game.board = game.board.copy()
        test_game.current_player = -game.current_player
        test_game.make_move(move)
        
        # Count opponent's winning opportunities
        winning_moves = 0
        for next_move in test_game.get_valid_moves():
            test_game2 = TicTacToe()
            test_game2.board = test_game.board.copy()
            test_game2.current_player = -game.current_player
            test_game2.make_move(next_move)
            if test_game2.check_winner() == -game.current_player:
                winning_moves += 1
        
        if winning_moves >= 2:
            return move
    
    # Priority 5: Take center if available
    if 4 in valid_moves:
        return 4
    
    # Priority 6: Take opposite corner if opponent is in a corner
    opponent_corners = []
    for corner in [0, 2, 6, 8]:
        if game.board[corner] == -game.current_player:
            opponent_corners.append(corner)
    
    opposite = {0: 8, 2: 6, 6: 2, 8: 0}
    for corner in opponent_corners:
        opp_corner = opposite[corner]
        if opp_corner in valid_moves:
            return opp_corner
    
    # Priority 7: Take any corner
    corners = [0, 2, 6, 8]
    available_corners = [c for c in corners if c in valid_moves]
    if available_corners:
        return random.choice(available_corners)
    
    # Priority 8: Take any edge
    return random.choice(valid_moves)

def play_against_ai(ai, player_symbol='X'):
    """Play tic-tac-toe against the AI in CLI"""
    game = TicTacToe()
    player_value = 1 if player_symbol == 'X' else -1
    ai_value = -player_value
    
    print("\n" + "="*40)
    print("  TIC-TAC-TOE vs Neural Network AI")
    print("="*40)
    print(f"\nYou are {player_symbol}")
    print("Enter position (0-8) to make your move")
    
    # Start recording game
    ai.start_game()
    
    while not game.is_game_over():
        game.display_with_numbers()
        
        if game.current_player == player_value:
            # Human turn
            valid_moves = game.get_valid_moves()
            while True:
                try:
                    move = int(input(f"Your move (choose from {list(valid_moves)}): "))
                    if move in valid_moves:
                        ai.record_human_move(game.board.copy(), move)
                        game.make_move(move)
                        break
                    else:
                        print("Invalid move! Choose an empty square.")
                except (ValueError, KeyboardInterrupt):
                    print("\nGame interrupted!")
                    return None
        else:
            # AI turn
            print("AI is thinking...")
            move = ai.predict_move(game.board, game.get_valid_moves(), record=True)
            game.make_move(move)
            print(f"AI chose position {move}")
    
    # Game over
    game.display()
    winner = game.check_winner()
    if winner == player_value:
        print("🎉 You win!")
    elif winner == ai_value:
        print("🤖 AI wins!")
    else:
        print("🤝 It's a draw!")
    
    # Learn from this game
    print("\n💡 AI is learning from this game...")
    training_data = ai.end_game(winner, ai_value)
    ai.learn_from_game(training_data, learning_rate=0.005)
    ai.save_model()
    print("✓ Learning complete and model saved!")
    
    return winner
