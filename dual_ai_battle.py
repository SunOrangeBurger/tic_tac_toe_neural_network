#!/usr/bin/env python3
"""
Dual AI Battle System
Two neural networks with different architectures train against each other
"""

import numpy as np
from neural_network import NeuralNetwork
from tictactoe_game import TicTacToe
from tictactoe_ai import generate_training_data
import json
import time

class DualAI:
    """Manages two competing AI architectures"""
    
    def __init__(self):
        # AI 1: Very Wide Network (massive parallel processing)
        self.ai1 = NeuralNetwork(
            layer_sizes=[9, 128, 128, 64, 9],
            activations=['relu', 'relu', 'relu', 'linear'],
            loss='mse'
        )
        self.ai1_name = "Titan-Wide"
        self.ai1_stats = {'wins': 0, 'losses': 0, 'draws': 0}
        
        # AI 2: Very Deep Network (hierarchical learning)
        self.ai2 = NeuralNetwork(
            layer_sizes=[9, 64, 64, 64, 64, 64, 9],
            activations=['relu', 'relu', 'relu', 'relu', 'relu', 'linear'],
            loss='mse'
        )
        self.ai2_name = "Titan-Deep"
        self.ai2_stats = {'wins': 0, 'losses': 0, 'draws': 0}
        
        self.battle_history = []
    
    def initial_training(self, games=5000):
        """Train both AIs on MASSIVE amounts of DIFFERENT self-play data"""
        print(f"\n[Initial Training] Training Titan AIs with {games} games each...")
        print("This will take 2-3 minutes for maximum intelligence...\n")
        
        # AI 1: Ultra-Aggressive training
        print(f"{self.ai1_name} - Ultra-Aggressive training...")
        print("  • Generating 5000 highly strategic games...")
        training_data1 = generate_training_data(num_games=games, strategic_ratio=0.98)
        X1 = np.array([state for state, _, _ in training_data1])
        y1 = np.array([target for _, target, _ in training_data1])
        # Massively boost offensive moves
        y1 = y1 * 1.5
        print(f"  • Training on {len(training_data1)} positions (300 epochs)...")
        self.ai1.train(X1, y1, epochs=300, learning_rate=0.02, verbose=False)
        print(f"✓ {self.ai1_name} trained (9→128→128→64→9, ~25K parameters)")
        
        # AI 2: Ultra-Defensive training
        print(f"\n{self.ai2_name} - Ultra-Defensive training...")
        print("  • Generating 5000 defensive games...")
        training_data2 = generate_training_data(num_games=games, strategic_ratio=0.92)
        X2 = np.array([state for state, _, _ in training_data2])
        y2 = np.array([target for _, target, _ in training_data2])
        # Heavily penalize losses, reward draws
        y2 = np.where(y2 > 0, y2 * 0.7, y2 * 1.8)
        print(f"  • Training on {len(training_data2)} positions (300 epochs)...")
        self.ai2.train(X2, y2, epochs=300, learning_rate=0.015, verbose=False)
        print(f"✓ {self.ai2_name} trained (9→64→64→64→64→64→9, ~21K parameters)")
        
        print("\n✓ Both Titan AIs are now highly trained and ready for battle!")
    
    def predict_move(self, ai, board, valid_moves, exploration_rate=0.15):
        """Predict move for given AI with exploration"""
        # Add exploration to create diverse games
        if np.random.random() < exploration_rate:
            # Explore: choose random valid move
            return np.random.choice(valid_moves)
        
        # Exploit: use neural network
        board_input = board.reshape(1, -1)
        move_scores = ai.forward(board_input)[0]
        
        # Add small random noise to break ties and create variety
        noise = np.random.randn(9) * 0.01
        move_scores = move_scores + noise
        
        masked_scores = np.full(9, -np.inf)
        masked_scores[valid_moves] = move_scores[valid_moves]
        
        return np.argmax(masked_scores)
    
    def play_game(self, ai1_first=True, exploration_rate=0.15):
        """Play one game between the two AIs with exploration"""
        game = TicTacToe()
        game_record = {
            'moves': [],
            'boards': [],
            'players': []
        }
        
        # Determine which AI plays X (1) and O (-1)
        if ai1_first:
            ai_x, ai_o = self.ai1, self.ai2
            name_x, name_o = self.ai1_name, self.ai2_name
        else:
            ai_x, ai_o = self.ai2, self.ai1
            name_x, name_o = self.ai2_name, self.ai1_name
        
        while not game.is_game_over():
            current_ai = ai_x if game.current_player == 1 else ai_o
            current_name = name_x if game.current_player == 1 else name_o
            
            move = self.predict_move(current_ai, game.board, game.get_valid_moves(), exploration_rate)
            
            game_record['boards'].append(game.board.copy())
            game_record['moves'].append(int(move))
            game_record['players'].append(current_name)
            
            game.make_move(move)
        
        # Record final board
        game_record['boards'].append(game.board.copy())
        
        winner = game.check_winner()
        
        # Determine winner name
        if winner == 1:
            winner_name = name_x
        elif winner == -1:
            winner_name = name_o
        else:
            winner_name = "Draw"
        
        game_record['winner'] = winner_name
        
        return game_record, winner, ai1_first
    
    def battle_round(self, num_games=10, exploration_rate=0.15):
        """Play multiple games between AIs with exploration"""
        print(f"\n[Battle Round] Playing {num_games} games (exploration: {exploration_rate*100:.0f}%)...")
        
        round_results = []
        
        for i in range(num_games):
            # Alternate who goes first
            ai1_first = (i % 2 == 0)
            
            game_record, winner, ai1_was_x = self.play_game(ai1_first, exploration_rate)
            
            # Update stats
            if winner == 1:  # X wins
                if ai1_was_x:
                    self.ai1_stats['wins'] += 1
                    self.ai2_stats['losses'] += 1
                    result = f"{self.ai1_name} wins"
                else:
                    self.ai2_stats['wins'] += 1
                    self.ai1_stats['losses'] += 1
                    result = f"{self.ai2_name} wins"
            elif winner == -1:  # O wins
                if ai1_was_x:
                    self.ai2_stats['wins'] += 1
                    self.ai1_stats['losses'] += 1
                    result = f"{self.ai2_name} wins"
                else:
                    self.ai1_stats['wins'] += 1
                    self.ai2_stats['losses'] += 1
                    result = f"{self.ai1_name} wins"
            else:  # Draw
                self.ai1_stats['draws'] += 1
                self.ai2_stats['draws'] += 1
                result = "Draw"
            
            round_results.append(game_record)
            
            if (i + 1) % 5 == 0:
                print(f"  Game {i + 1}/{num_games}: {result}")
        
        self.battle_history.extend(round_results)
        return round_results
    
    def learn_from_battles(self, games_data):
        """Intensive adversarial learning - each AI learns deeply to beat the other"""
        print("\n[Intensive Adversarial Learning Phase]")
        
        # Prepare training data for each AI
        ai1_data = []
        ai2_data = []
        
        # Also prepare adversarial data (learn from opponent's winning moves)
        ai1_adversarial = []
        ai2_adversarial = []
        
        for game in games_data:
            winner_name = game['winner']
            
            for i, (board, move, player) in enumerate(zip(
                game['boards'][:-1], 
                game['moves'], 
                game['players']
            )):
                target = np.zeros(9)
                
                # Temporal weighting
                temporal_weight = (i + 1) / len(game['moves'])
                
                # Assign rewards
                if winner_name == player:
                    reward = 0.5 + (0.5 * temporal_weight)
                elif winner_name == "Draw":
                    reward = 0.2
                else:
                    reward = -0.5 - (0.5 * temporal_weight)
                
                # Position bonuses
                if move == 4:
                    reward += 0.1
                elif move in [0, 2, 6, 8]:
                    reward += 0.05
                
                target[move] = reward
                
                if player == self.ai1_name:
                    ai1_data.append((board, target))
                    # If AI1 won, AI2 learns from this position (adversarial)
                    if winner_name == self.ai1_name:
                        adversarial_board = -board
                        ai2_adversarial.append((adversarial_board, target * 0.6))
                else:
                    ai2_data.append((board, target))
                    # If AI2 won, AI1 learns from this position (adversarial)
                    if winner_name == self.ai2_name:
                        adversarial_board = -board
                        ai1_adversarial.append((adversarial_board, target * 0.6))
        
        # Intensive training for AI 1 (own games + learning from opponent)
        if ai1_data:
            X1 = np.array([state for state, _ in ai1_data])
            y1 = np.array([target for _, target in ai1_data])
            self.ai1.train(X1, y1, epochs=40, learning_rate=0.01, verbose=False)
            print(f"  ✓ {self.ai1_name} learned from {len(ai1_data)} own positions (40 epochs)")
        
        if ai1_adversarial:
            X1_adv = np.array([state for state, _ in ai1_adversarial])
            y1_adv = np.array([target for _, target in ai1_adversarial])
            self.ai1.train(X1_adv, y1_adv, epochs=25, learning_rate=0.008, verbose=False)
            print(f"  ✓ {self.ai1_name} learned from {len(ai1_adversarial)} opponent positions (25 epochs, adversarial)")
        
        # Intensive training for AI 2 (own games + learning from opponent)
        if ai2_data:
            X2 = np.array([state for state, _ in ai2_data])
            y2 = np.array([target for _, target in ai2_data])
            self.ai2.train(X2, y2, epochs=40, learning_rate=0.01, verbose=False)
            print(f"  ✓ {self.ai2_name} learned from {len(ai2_data)} own positions (40 epochs)")
        
        if ai2_adversarial:
            X2_adv = np.array([state for state, _ in ai2_adversarial])
            y2_adv = np.array([target for _, target in ai2_adversarial])
            self.ai2.train(X2_adv, y2_adv, epochs=25, learning_rate=0.008, verbose=False)
            print(f"  ✓ {self.ai2_name} learned from {len(ai2_adversarial)} opponent positions (25 epochs, adversarial)")
    
    def print_stats(self):
        """Print current statistics"""
        print("\n" + "="*60)
        print("  TITAN BATTLE STATISTICS")
        print("="*60)
        
        total1 = sum(self.ai1_stats.values())
        total2 = sum(self.ai2_stats.values())
        
        print(f"\n{self.ai1_name} (Ultra-Wide: 9→128→128→64→9)")
        print(f"  Parameters: ~25,000")
        print(f"  Wins: {self.ai1_stats['wins']}")
        print(f"  Losses: {self.ai1_stats['losses']}")
        print(f"  Draws: {self.ai1_stats['draws']}")
        if total1 > 0:
            win_rate = (self.ai1_stats['wins'] / total1) * 100
            print(f"  Win Rate: {win_rate:.1f}%")
        
        print(f"\n{self.ai2_name} (Ultra-Deep: 9→64→64→64→64→64→9)")
        print(f"  Parameters: ~21,000")
        print(f"  Wins: {self.ai2_stats['wins']}")
        print(f"  Losses: {self.ai2_stats['losses']}")
        print(f"  Draws: {self.ai2_stats['draws']}")
        if total2 > 0:
            win_rate = (self.ai2_stats['wins'] / total2) * 100
            print(f"  Win Rate: {win_rate:.1f}%")
        
        print("\n" + "="*60)
    
    def save_battle_data(self, filename='battle_data.json'):
        """Save battle history for visualization"""
        # Convert numpy arrays to lists for JSON serialization
        battles_serializable = []
        for battle in self.battle_history:
            battle_copy = {
                'moves': [int(m) for m in battle['moves']],
                'boards': [board.tolist() for board in battle['boards']],
                'players': battle['players'],
                'winner': battle['winner']
            }
            battles_serializable.append(battle_copy)
        
        data = {
            'ai1': {
                'name': self.ai1_name,
                'architecture': '9→128→128→64→9',
                'stats': self.ai1_stats
            },
            'ai2': {
                'name': self.ai2_name,
                'architecture': '9→64→64→64→64→64→9',
                'stats': self.ai2_stats
            },
            'battles': battles_serializable
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\n✓ Battle data saved to {filename}")

def main():
    print("\n" + "="*60)
    print("  TITAN AI ADVERSARIAL BATTLE SYSTEM")
    print("  Ultra-Powerful Neural Networks Compete")
    print("="*60)
    print("\nNetwork Architectures:")
    print("  • Titan-Wide:  9→128→128→64→9  (~25,000 parameters)")
    print("  • Titan-Deep:  9→64→64→64→64→64→9  (~21,000 parameters)")
    print("\nThis will take 2-3 minutes for maximum intelligence...")
    
    dual_ai = DualAI()
    
    # Massive initial training
    dual_ai.initial_training(games=5000)
    
    # Extended battle rounds with more games
    num_rounds = 7
    games_per_round = 30
    
    print(f"\n{'='*60}")
    print(f"  STARTING {num_rounds} BATTLE ROUNDS")
    print(f"  {games_per_round} games per round = {num_rounds * games_per_round} total battles")
    print(f"{'='*60}")
    
    for round_num in range(1, num_rounds + 1):
        print(f"\n{'='*60}")
        print(f"  ROUND {round_num}/{num_rounds}")
        print(f"{'='*60}")
        
        # Decrease exploration over time (more competitive)
        exploration_rate = 0.25 - (round_num * 0.03)
        
        # Battle with exploration
        round_games = dual_ai.battle_round(
            num_games=games_per_round,
            exploration_rate=max(0.04, exploration_rate)
        )
        
        # Intensive adversarial learning
        dual_ai.learn_from_battles(round_games)
        
        # Show stats
        dual_ai.print_stats()
        
        time.sleep(0.3)
    
    # Save data for visualization
    dual_ai.save_battle_data()
    
    print("\n" + "="*60)
    print("  TITAN ADVERSARIAL TRAINING COMPLETE!")
    print("="*60)
    print(f"\nTotal battles: {num_rounds * games_per_round}")
    print("The Titan AIs have evolved through intense competition!")
    print("\nRun 'python visualize_battles.py' to see the epic battles!")
    print()

if __name__ == "__main__":
    main()
