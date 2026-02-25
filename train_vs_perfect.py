#!/usr/bin/env python3
"""
Train Titan AIs against Perfect Player
The ultimate test - can neural networks learn to match optimal play?
"""

import numpy as np
from dual_ai_battle import DualAI
from perfect_player import PerfectPlayer
import json
import time

def train_against_perfect():
    print("\n" + "="*60)
    print("  TITAN AIs vs PERFECT PLAYER")
    print("  Training Against Optimal Play")
    print("="*60)
    
    # Initialize systems
    dual_ai = DualAI()
    perfect = PerfectPlayer()
    
    # Initial training
    print("\n[Phase 1] Initial Training (5000 self-play games each)")
    dual_ai.initial_training(games=5000)
    
    # Test against perfect before training
    print("\n[Phase 2] Testing against Perfect AI (before training)")
    print("="*60)
    
    stats_before = test_vs_perfect(dual_ai.ai1, "Titan-Wide", perfect, games=20)
    print(f"\nTitan-Wide vs Perfect: {stats_before['wins']}W {stats_before['losses']}L {stats_before['draws']}D")
    
    stats_before2 = test_vs_perfect(dual_ai.ai2, "Titan-Deep", perfect, games=20)
    print(f"Titan-Deep vs Perfect: {stats_before2['wins']}W {stats_before2['losses']}L {stats_before2['draws']}D")
    
    # Train against perfect
    print("\n[Phase 3] Training Against Perfect AI")
    print("="*60)
    
    for round_num in range(1, 6):
        print(f"\n  Round {round_num}/5")
        
        # Titan-Wide vs Perfect
        print(f"    Titan-Wide training...")
        games1 = play_vs_perfect(dual_ai.ai1, perfect, games=30)
        train_from_perfect_games(dual_ai.ai1, games1, "Titan-Wide")
        
        # Titan-Deep vs Perfect
        print(f"    Titan-Deep training...")
        games2 = play_vs_perfect(dual_ai.ai2, perfect, games=30)
        train_from_perfect_games(dual_ai.ai2, games2, "Titan-Deep")
    
    # Test against perfect after training
    print("\n[Phase 4] Testing against Perfect AI (after training)")
    print("="*60)
    
    stats_after = test_vs_perfect(dual_ai.ai1, "Titan-Wide", perfect, games=20)
    print(f"\nTitan-Wide vs Perfect: {stats_after['wins']}W {stats_after['losses']}L {stats_after['draws']}D")
    
    stats_after2 = test_vs_perfect(dual_ai.ai2, "Titan-Deep", perfect, games=20)
    print(f"Titan-Deep vs Perfect: {stats_after2['wins']}W {stats_after2['losses']}L {stats_after2['draws']}D")
    
    # Compare improvement
    print("\n[Phase 5] Improvement Analysis")
    print("="*60)
    
    print(f"\nTitan-Wide:")
    print(f"  Before: {stats_before['draws']/20*100:.0f}% draws, {stats_before['losses']/20*100:.0f}% losses")
    print(f"  After:  {stats_after['draws']/20*100:.0f}% draws, {stats_after['losses']/20*100:.0f}% losses")
    print(f"  Improvement: {(stats_after['draws'] - stats_before['draws'])} more draws!")
    
    print(f"\nTitan-Deep:")
    print(f"  Before: {stats_before2['draws']/20*100:.0f}% draws, {stats_before2['losses']/20*100:.0f}% losses")
    print(f"  After:  {stats_after2['draws']/20*100:.0f}% draws, {stats_after2['losses']/20*100:.0f}% losses")
    print(f"  Improvement: {(stats_after2['draws'] - stats_before2['draws'])} more draws!")
    
    # Final battle between Titans
    print("\n[Phase 6] Final Titan Battle (after Perfect training)")
    print("="*60)
    
    final_games = dual_ai.battle_round(num_games=30, exploration_rate=0.05)
    dual_ai.print_stats()
    
    print("\n" + "="*60)
    print("  TRAINING COMPLETE!")
    print("="*60)
    print("\nThe Titan AIs have learned from the Perfect Player!")
    print("They now play much closer to optimal strategy.")
    print()

def play_vs_perfect(neural_ai, perfect, games=30):
    """Play games between neural AI and perfect player"""
    game_records = []
    
    for i in range(games):
        game_record, winner, nn_first = perfect.play_game_against(neural_ai, opponent_first=(i % 2 == 0))
        game_records.append((game_record, winner, nn_first))
    
    return game_records

def test_vs_perfect(neural_ai, ai_name, perfect, games=20):
    """Test neural AI against perfect player"""
    wins = 0
    losses = 0
    draws = 0
    
    for i in range(games):
        _, winner, nn_first = perfect.play_game_against(neural_ai, opponent_first=(i % 2 == 0))
        
        nn_player = 1 if nn_first else -1
        
        if winner == nn_player:
            wins += 1
        elif winner == -nn_player:
            losses += 1
        else:
            draws += 1
    
    return {'wins': wins, 'losses': losses, 'draws': draws}

def train_from_perfect_games(neural_ai, games, ai_name):
    """Train neural AI from games against perfect player"""
    training_data = []
    
    for game_record, winner, nn_first in games:
        nn_player_name = "Neural-Net"
        
        for i, (board, move, player) in enumerate(zip(
            game_record['boards'][:-1],
            game_record['moves'],
            game_record['players']
        )):
            if player == nn_player_name:
                target = np.zeros(9)
                
                # Temporal weighting
                temporal_weight = (i + 1) / len(game_record['moves'])
                
                # Assign rewards
                if game_record['winner'] == nn_player_name:
                    reward = 0.7 + (0.3 * temporal_weight)
                elif game_record['winner'] == "Draw":
                    reward = 0.5  # Draws against perfect are good!
                else:
                    reward = -0.7 - (0.3 * temporal_weight)
                
                # Position bonuses
                if move == 4:
                    reward += 0.1
                elif move in [0, 2, 6, 8]:
                    reward += 0.05
                
                target[move] = reward
                training_data.append((board, target))
            else:
                # Learn from perfect player's moves (adversarial)
                target = np.zeros(9)
                adversarial_board = -board
                target[move] = 0.8  # Perfect moves are highly valuable
                training_data.append((adversarial_board, target))
    
    if training_data:
        X = np.array([state for state, _ in training_data])
        y = np.array([target for _, target in training_data])
        neural_ai.train(X, y, epochs=50, learning_rate=0.01, verbose=False)
        print(f"      ✓ Learned from {len(training_data)} positions")

if __name__ == "__main__":
    train_against_perfect()
