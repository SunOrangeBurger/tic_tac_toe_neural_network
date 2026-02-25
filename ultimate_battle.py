#!/usr/bin/env python3
"""
Ultimate Battle: Titan AIs vs Each Other vs Perfect AI
Three-way competition with visualization
"""

import numpy as np
from dual_ai_battle import DualAI
from perfect_player import PerfectPlayer
import json

def main():
    print("\n" + "="*60)
    print("  ULTIMATE BATTLE SYSTEM")
    print("  Titans vs Each Other vs Perfect AI")
    print("="*60)
    
    # Initialize
    dual_ai = DualAI()
    perfect = PerfectPlayer()
    
    # Phase 1: Initial training
    print("\n[Phase 1] Initial Training")
    dual_ai.initial_training(games=5000)
    
    # Phase 2: Titans battle each other
    print("\n[Phase 2] Titans Battle Each Other (3 rounds)")
    for round_num in range(1, 4):
        print(f"\n  Round {round_num}/3")
        exploration = 0.15 - (round_num * 0.03)
        games = dual_ai.battle_round(num_games=30, exploration_rate=exploration)
        dual_ai.learn_from_battles(games)
    
    dual_ai.print_stats()
    
    # Phase 3: Test against Perfect
    print("\n[Phase 3] Testing Against Perfect AI")
    print("="*60)
    
    # Test Titan-Wide
    print("\nTitan-Wide vs Perfect AI (20 games):")
    wide_stats = test_vs_perfect(dual_ai.ai1, perfect, 20)
    print(f"  {wide_stats['wins']}W {wide_stats['losses']}L {wide_stats['draws']}D")
    print(f"  Draw rate: {wide_stats['draws']/20*100:.0f}%")
    
    # Test Titan-Deep
    print("\nTitan-Deep vs Perfect AI (20 games):")
    deep_stats = test_vs_perfect(dual_ai.ai2, perfect, 20)
    print(f"  {deep_stats['wins']}W {deep_stats['losses']}L {deep_stats['draws']}D")
    print(f"  Draw rate: {deep_stats['draws']/20*100:.0f}%")
    
    # Phase 4: Summary
    print("\n" + "="*60)
    print("  ULTIMATE BATTLE COMPLETE!")
    print("="*60)
    
    print("\nResults Summary:")
    print(f"\n1. Titan-Wide vs Titan-Deep:")
    print(f"   Titan-Wide: {dual_ai.ai1_stats['wins']}W {dual_ai.ai1_stats['losses']}L {dual_ai.ai1_stats['draws']}D")
    print(f"   Titan-Deep: {dual_ai.ai2_stats['wins']}W {dual_ai.ai2_stats['losses']}L {dual_ai.ai2_stats['draws']}D")
    
    print(f"\n2. Titan-Wide vs Perfect AI:")
    print(f"   {wide_stats['wins']}W {wide_stats['losses']}L {wide_stats['draws']}D ({wide_stats['draws']/20*100:.0f}% draws)")
    
    print(f"\n3. Titan-Deep vs Perfect AI:")
    print(f"   {deep_stats['wins']}W {deep_stats['losses']}L {deep_stats['draws']}D ({deep_stats['draws']/20*100:.0f}% draws)")
    
    print("\nKey Insights:")
    print("  • Titans compete well against each other")
    print("  • Perfect AI never loses (optimal play)")
    print("  • Titans can achieve draws vs Perfect (learning works!)")
    print("  • Neural networks learn patterns, not perfect strategy")
    print()

def test_vs_perfect(neural_ai, perfect, games=20):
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

if __name__ == "__main__":
    main()
