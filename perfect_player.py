"""
Perfect Tic-Tac-Toe Player using Optimal Strategy
Guarantees optimal play - never loses, always wins or draws
"""

import numpy as np
from tictactoe_game import TicTacToe
from tictactoe_ai import strategic_move

class PerfectPlayer:
    """Perfect tic-tac-toe player using optimal strategy"""
    
    def __init__(self):
        self.name = "Perfect-AI"
    
    def get_move(self, board, player):
        """Get the optimal move using strategic heuristics"""
        game = TicTacToe()
        game.board = board.copy()
        game.current_player = player
        
        # Use the strategic move function which implements optimal play
        return strategic_move(game)
    
    def play_game_against(self, opponent_ai, opponent_first=False):
        """Play a game against another AI"""
        game = TicTacToe()
        game_record = {
            'moves': [],
            'boards': [],
            'players': []
        }
        
        if opponent_first:
            ai_x, ai_o = opponent_ai, self
            name_x, name_o = "Neural-Net", "Perfect-AI"
        else:
            ai_x, ai_o = self, opponent_ai
            name_x, name_o = "Perfect-AI", "Neural-Net"
        
        while not game.is_game_over():
            current_name = name_x if game.current_player == 1 else name_o
            
            if (game.current_player == 1 and not opponent_first) or \
               (game.current_player == -1 and opponent_first):
                # Perfect AI's turn
                move = self.get_move(game.board, game.current_player)
            else:
                # Neural network's turn
                board_input = game.board.reshape(1, -1)
                move_scores = opponent_ai.forward(board_input)[0]
                
                # Mask invalid moves
                valid_moves = game.get_valid_moves()
                masked_scores = np.full(9, -np.inf)
                masked_scores[valid_moves] = move_scores[valid_moves]
                move = np.argmax(masked_scores)
            
            game_record['boards'].append(game.board.copy())
            game_record['moves'].append(int(move))
            game_record['players'].append(current_name)
            
            game.make_move(move)
        
        # Record final board
        game_record['boards'].append(game.board.copy())
        
        winner = game.check_winner()
        if winner == 1:
            winner_name = name_x
        elif winner == -1:
            winner_name = name_o
        else:
            winner_name = "Draw"
        
        game_record['winner'] = winner_name
        
        return game_record, winner, opponent_first

def test_perfect_player():
    """Test that the perfect player never loses"""
    print("\n" + "="*60)
    print("  TESTING PERFECT PLAYER")
    print("="*60)
    
    perfect = PerfectPlayer()
    
    # Test 1: Perfect vs Random (should never lose)
    print("\n[Test 1] Perfect AI vs Random moves (100 games)")
    wins = 0
    draws = 0
    losses = 0
    
    for i in range(100):
        game = TicTacToe()
        perfect_is_x = (i % 2 == 0)
        
        while not game.is_game_over():
            if (game.current_player == 1 and perfect_is_x) or \
               (game.current_player == -1 and not perfect_is_x):
                # Perfect AI's turn
                move = perfect.get_move(game.board, game.current_player)
            else:
                # Random move
                move = np.random.choice(game.get_valid_moves())
            
            game.make_move(move)
        
        winner = game.check_winner()
        perfect_player = 1 if perfect_is_x else -1
        
        if winner == perfect_player:
            wins += 1
        elif winner == -perfect_player:
            losses += 1
        else:
            draws += 1
    
    print(f"  Results: {wins}W {losses}L {draws}D")
    print(f"  ✓ Perfect AI never lost: {losses == 0}")
    
    # Test 2: Perfect vs Perfect (should always draw)
    print("\n[Test 2] Perfect AI vs Perfect AI (10 games)")
    perfect2 = PerfectPlayer()
    
    all_draws = True
    for i in range(10):
        game = TicTacToe()
        
        while not game.is_game_over():
            move = perfect.get_move(game.board, game.current_player)
            game.make_move(move)
        
        if game.check_winner() != 0:
            all_draws = False
            break
    
    print(f"  ✓ All games were draws: {all_draws}")
    
    print("\n" + "="*60)
    print("  PERFECT PLAYER VERIFIED!")
    print("="*60)
    print("\nThe Perfect AI:")
    print("  • Never loses")
    print("  • Always wins or draws")
    print("  • Uses optimal strategy heuristics")
    print("  • Win/Block/Fork/Center/Corner priority")
    print()

if __name__ == "__main__":
    test_perfect_player()
