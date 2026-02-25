import numpy as np

class TicTacToe:
    """Tic-tac-toe game logic"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset board to empty state"""
        self.board = np.zeros(9, dtype=int)  # 0=empty, 1=X, -1=O
        self.current_player = 1  # X starts
        return self.board.copy()
    
    def get_valid_moves(self):
        """Return indices of empty squares"""
        return np.where(self.board == 0)[0]
    
    def make_move(self, position):
        """Place current player's mark at position"""
        if self.board[position] != 0:
            return False
        self.board[position] = self.current_player
        self.current_player *= -1
        return True
    
    def check_winner(self):
        """Check if there's a winner. Returns 1 (X wins), -1 (O wins), 0 (no winner yet)"""
        b = self.board.reshape(3, 3)
        
        # Check rows
        for i in range(3):
            if abs(b[i].sum()) == 3:
                return int(np.sign(b[i].sum()))
        
        # Check columns
        for i in range(3):
            if abs(b[:, i].sum()) == 3:
                return int(np.sign(b[:, i].sum()))
        
        # Check diagonals
        if abs(b.diagonal().sum()) == 3:
            return int(np.sign(b.diagonal().sum()))
        if abs(np.fliplr(b).diagonal().sum()) == 3:
            return int(np.sign(np.fliplr(b).diagonal().sum()))
        
        return 0
    
    def is_draw(self):
        """Check if game is a draw"""
        return len(self.get_valid_moves()) == 0 and self.check_winner() == 0
    
    def is_game_over(self):
        """Check if game has ended"""
        return self.check_winner() != 0 or self.is_draw()
    
    def display(self):
        """Display board in CLI"""
        symbols = {0: ' ', 1: 'X', -1: 'O'}
        b = self.board.reshape(3, 3)
        print("\n")
        for i in range(3):
            row = " | ".join([symbols[b[i, j]] for j in range(3)])
            print(f"  {row}  ")
            if i < 2:
                print(" -----------")
        print("\n")
    
    def display_with_numbers(self):
        """Display board with position numbers for empty squares"""
        symbols = {0: ' ', 1: 'X', -1: 'O'}
        b = self.board.reshape(3, 3)
        print("\n")
        for i in range(3):
            row = []
            for j in range(3):
                pos = i * 3 + j
                if b[i, j] == 0:
                    row.append(str(pos))
                else:
                    row.append(symbols[b[i, j]])
            print(f"  {' | '.join(row)}  ")
            if i < 2:
                print(" -----------")
        print("\n")
