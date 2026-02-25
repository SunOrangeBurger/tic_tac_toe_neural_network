# Neural Network Tic-Tac-Toe Battle System

Three-way AI competition system built entirely from scratch using only NumPy. Watch neural networks learn, compete, and face off against perfect play!

## 🎮 What This Does

This project demonstrates three levels of artificial intelligence competing at tic-tac-toe:

1. **Titan-Wide** (9→128→128→64→9, ~25K parameters)
   - Ultra-aggressive neural network
   - Wide architecture for parallel processing
   - Learns offensive strategies

2. **Titan-Deep** (9→64→64→64→64→64→9, ~21K parameters)
   - Ultra-defensive neural network
   - Deep architecture for hierarchical learning
   - Learns defensive strategies

3. **Perfect-AI** (Optimal strategy)
   - Never loses
   - Uses strategic heuristics (win/block/fork/center/corner)
   - Represents the "solved" nature of tic-tac-toe

## ✨ Features

- ✅ **Built from scratch** - No PyTorch, TensorFlow, or ML frameworks
- ✅ **Adversarial training** - AIs learn from competing against each other
- ✅ **Perfect opponent** - Test against optimal play
- ✅ **Interactive visualization** - Beautiful HTML dashboard
- ✅ **Human playable** - Challenge the AIs yourself
- ✅ **Massive networks** - 25K+ parameters, 5000+ training games

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/neural-network-tictactoe.git
cd neural-network-tictactoe

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install numpy
```

### Run the Battles

```bash
# 1. Titan AIs battle each other (210 games, ~3 minutes)
python dual_ai_battle.py

# 2. Generate interactive visualization
python visualize_battles.py

# 3. Open battle_visualization.html in your browser

# 4. Ultimate three-way battle (Titans vs Perfect AI)
python ultimate_battle.py

# 5. Play against the AI yourself
python play.py
```

## 📊 Example Results

### Titans vs Each Other
```
Titan-Wide:  105W 81L 24D (50.0% win rate)
Titan-Deep:  81W 105L 24D (38.6% win rate)
Draws: 11.4% (sophisticated defensive play)
```

### Titans vs Perfect AI
```
Titan-Wide vs Perfect:  0W 20L 0D
Titan-Deep vs Perfect:  0W 20L 0D
Perfect AI never loses (optimal strategy)
```

## 🧠 How It Works

### Neural Networks (From Scratch)

**Forward Propagation:**
```python
z = X · W + b
a = activation(z)
```

**Backpropagation:**
```python
∂L/∂W = X^T · δ
∂L/∂b = Σ δ
```

**Gradient Descent:**
```python
W = W - α · ∂L/∂W
b = b - α · ∂L/∂b
```

### Training Process

1. **Initial Training** (5000 self-play games each)
   - Titan-Wide: Aggressive style (rewards × 1.5)
   - Titan-Deep: Defensive style (losses × 1.8)
   - 300 epochs, strategic move generation

2. **Adversarial Learning** (7 rounds, 30 games each)
   - Learn from own games (40 epochs)
   - Learn from opponent's wins (25 epochs)
   - Exploration decreases (22% → 4%)

3. **Perfect AI Testing**
   - Test against optimal strategy
   - Measure draw rate
   - Understand limits of pattern learning

### Perfect AI Strategy

Priority order:
1. Win if possible
2. Block opponent's win
3. Create fork (two winning threats)
4. Block opponent's fork
5. Take center
6. Take opposite corner
7. Take any corner
8. Take edge

## 📁 Project Structure

```
.
├── neural_network.py          # Core NN implementation (from scratch)
├── tictactoe_game.py          # Game logic and board management
├── tictactoe_ai.py            # AI utilities and training functions
├── dual_ai_battle.py          # Titan vs Titan battles
├── perfect_player.py          # Optimal strategy player
├── ultimate_battle.py         # Three-way competition
├── visualize_battles.py       # HTML visualization generator
├── play.py                    # Human vs AI gameplay
├── requirements.txt           # Dependencies (just NumPy)
├── .gitignore                 # Git ignore rules
└── README.md                  # This file
```

## 🎯 Key Concepts Demonstrated

1. **Neural Networks from Scratch**
   - Manual backpropagation
   - Gradient descent optimization
   - No autograd, pure mathematics

2. **Adversarial Training**
   - GANs-style competitive learning
   - Co-evolution of strategies
   - Opponent modeling

3. **Reinforcement Learning**
   - Reward-based learning
   - Temporal credit assignment
   - Exploration vs exploitation

4. **Perfect Play**
   - Optimal strategy algorithms
   - Limits of pattern learning
   - Learned vs programmed intelligence

## 🔬 Technical Details

### Network Architectures

**Titan-Wide:**
- Layers: 9 → 128 → 128 → 64 → 9
- Parameters: ~25,000
- Activations: ReLU, ReLU, ReLU, Linear
- Style: Aggressive, offensive

**Titan-Deep:**
- Layers: 9 → 64 → 64 → 64 → 64 → 64 → 9
- Parameters: ~21,000
- Activations: ReLU × 5, Linear
- Style: Defensive, cautious

### Training Hyperparameters

```python
# Initial Training
games = 5000
epochs = 300
learning_rate = 0.02 (Wide) / 0.015 (Deep)

# Battle Learning
own_games_epochs = 40
adversarial_epochs = 25
learning_rate = 0.01 / 0.008

# Exploration Schedule
round_1: 22%
round_7: 4%
```

## 📈 Visualization

The HTML dashboard includes:
- **Stats cards** - Win/loss/draw counts, win rates
- **Performance chart** - Cumulative wins over time (Chart.js)
- **Game replay** - Step through 210 battles move-by-move
- **Interactive controls** - Navigate between games and moves

## 🎮 Play Against the AI

```bash
python play.py
```

Options:
1. Play as X (you go first)
2. Play as O (AI goes first)
3. Train more (additional self-play)
4. View stats
5. Quit

The AI learns from every game you play!

## 🧪 Testing

```bash
# Test Perfect AI (never loses)
python perfect_player.py

# Test Titan battles
python dual_ai_battle.py

# Test three-way competition
python ultimate_battle.py
```

## 📚 Learning Resources

This project demonstrates:
- Neural network fundamentals
- Backpropagation algorithm
- Gradient descent optimization
- Adversarial training (GANs-style)
- Reinforcement learning basics
- Game AI concepts
- Optimal strategy algorithms

Perfect for understanding how AI learns to play games!

## 🤔 Why Titans Can't Beat Perfect AI

**Neural Networks (Titans):**
- Learn from patterns and experience
- Approximate optimal play
- Can make mistakes
- Generalize from training data

**Algorithmic AI (Perfect):**
- Uses explicit optimal strategy
- Never makes mistakes
- Guaranteed optimal play
- No learning required

This demonstrates the fundamental difference between **learned intelligence** and **programmed intelligence**!

## 🚧 Future Enhancements

- [ ] Minimax with alpha-beta pruning (true perfect play)
- [ ] Monte Carlo Tree Search integration
- [ ] Experience replay buffer
- [ ] Multiple difficulty levels
- [ ] Different game types (Connect 4, Chess)
- [ ] Real-time battle visualization
- [ ] Elo rating system

## 📝 License

MIT License - Educational project for learning neural networks and game AI.

## 🙏 Acknowledgments

Built with:
- Python 3
- NumPy (only dependency)
- Pure mathematics and determination

No frameworks. No shortcuts. Just neural networks from scratch.

---

**Ready to watch AIs battle?**

```bash
python dual_ai_battle.py
python visualize_battles.py
# Open battle_visualization.html
```

🤖⚔️🤖
