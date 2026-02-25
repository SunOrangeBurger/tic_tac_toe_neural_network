#!/usr/bin/env python3
"""
Tic-Tac-Toe with Neural Network AI
Train and play against a neural network built from scratch
"""

from tictactoe_ai import TicTacToeAI, generate_training_data, play_against_ai
import sys
import os

def main():
    print("\n" + "="*50)
    print("  NEURAL NETWORK TIC-TAC-TOE")
    print("  (Built from scratch with NumPy)")
    print("="*50)
    
    # Initialize AI
    ai = TicTacToeAI()
    
    # Try to load existing model
    if ai.load_model():
        print("✓ Loaded existing trained model")
        print("  (The AI remembers previous games!)")
        print(f"  Games played: {ai.games_played} | W: {ai.wins} | L: {ai.losses} | D: {ai.draws}")
    else:
        print("\nNo saved model found. Training ENHANCED model...")
        print("Generating strategic training data from self-play...")
        print("(This may take 30-60 seconds for deeper network...)")
        
        # More games with higher strategic ratio for better initial training
        training_data = generate_training_data(num_games=3000, strategic_ratio=0.95)
        
        print(f"Generated {len(training_data)} training positions")
        
        # Train the deeper neural network with more epochs
        print("Training deeper network (4 layers)...")
        ai.train_from_games(training_data, epochs=300, learning_rate=0.01)
        ai.save_model()
        print("✓ Enhanced AI trained and ready!")
    
    # Play loop
    games_played = 0
    while True:
        print("\n" + "-"*50)
        print("Options:")
        print("  1. Play as X (you go first)")
        print("  2. Play as O (AI goes first)")
        print("  3. Train more (self-play)")
        print("  4. View stats")
        print("  5. Quit")
        print("-"*50)
        
        choice = input("\nYour choice: ").strip()
        
        if choice == '1':
            result = play_against_ai(ai, player_symbol='X')
            if result is not None:
                games_played += 1
        elif choice == '2':
            result = play_against_ai(ai, player_symbol='O')
            if result is not None:
                games_played += 1
        elif choice == '3':
            print("\nGenerating more strategic training data...")
            new_data = generate_training_data(num_games=1000, strategic_ratio=0.95)
            print("Training on new data...")
            ai.train_from_games(new_data, epochs=150, learning_rate=0.005)
            ai.save_model()
            print("✓ AI improved with additional training!")
        elif choice == '4':
            print(f"\n📊 Stats:")
            print(f"   Session games: {games_played}")
            print(f"   Total games: {ai.games_played}")
            print(f"   Wins: {ai.wins} | Losses: {ai.losses} | Draws: {ai.draws}")
            if ai.games_played > 0:
                win_rate = (ai.wins / ai.games_played) * 100
                print(f"   Win rate: {win_rate:.1f}%")
            print(f"   Model file: {ai.model_path}")
            print(f"   Model exists: {'Yes' if os.path.exists(ai.model_path) else 'No'}")
        elif choice == '5':
            print("\nThanks for playing! 👋")
            print("Your games have been saved to the model.")
            break
        else:
            print("Invalid choice!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nGame interrupted. Goodbye! 👋")
        sys.exit(0)
