#!/usr/bin/env python3
"""
Generate HTML visualization of AI battles
"""

import json
import os

def generate_html_visualization(data_file='battle_data.json', output_file='battle_visualization.html'):
    """Generate interactive HTML visualization"""
    
    # Load battle data
    with open(data_file, 'r') as f:
        data = json.load(f)
    
    ai1 = data['ai1']
    ai2 = data['ai2']
    battles = data['battles']
    
    # Calculate cumulative stats over time
    ai1_wins_over_time = []
    ai2_wins_over_time = []
    draws_over_time = []
    
    ai1_win_count = 0
    ai2_win_count = 0
    draw_count = 0
    
    for battle in battles:
        if battle['winner'] == ai1['name']:
            ai1_win_count += 1
        elif battle['winner'] == ai2['name']:
            ai2_win_count += 1
        else:
            draw_count += 1
        
        ai1_wins_over_time.append(ai1_win_count)
        ai2_wins_over_time.append(ai2_win_count)
        draws_over_time.append(draw_count)
    
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Battle Visualization</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #333;
            padding: 20px;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        
        h1 {{
            text-align: center;
            color: white;
            margin-bottom: 30px;
            font-size: 2.5em;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}
        
        .stats-container {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .ai-card {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        
        .ai-card h2 {{
            color: #667eea;
            margin-bottom: 15px;
            font-size: 1.8em;
        }}
        
        .ai-card.ai1 h2 {{
            color: #3b82f6;
        }}
        
        .ai-card.ai2 h2 {{
            color: #ef4444;
        }}
        
        .architecture {{
            background: #f3f4f6;
            padding: 10px;
            border-radius: 8px;
            margin-bottom: 15px;
            font-family: 'Courier New', monospace;
            font-size: 0.9em;
        }}
        
        .stat-row {{
            display: flex;
            justify-content: space-between;
            padding: 10px 0;
            border-bottom: 1px solid #e5e7eb;
        }}
        
        .stat-row:last-child {{
            border-bottom: none;
        }}
        
        .stat-label {{
            font-weight: 600;
            color: #6b7280;
        }}
        
        .stat-value {{
            font-weight: bold;
            font-size: 1.2em;
        }}
        
        .win-rate {{
            background: linear-gradient(135deg, #10b981 0%, #059669 100%);
            color: white;
            padding: 15px;
            border-radius: 10px;
            text-align: center;
            margin-top: 15px;
            font-size: 1.3em;
            font-weight: bold;
        }}
        
        .chart-container {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            margin-bottom: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        
        .chart-container h3 {{
            color: #667eea;
            margin-bottom: 20px;
            font-size: 1.5em;
        }}
        
        .game-viewer {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        
        .game-controls {{
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }}
        
        button {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px 24px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 1em;
            font-weight: 600;
            transition: transform 0.2s;
        }}
        
        button:hover {{
            transform: translateY(-2px);
        }}
        
        button:active {{
            transform: translateY(0);
        }}
        
        .board {{
            display: grid;
            grid-template-columns: repeat(3, 100px);
            grid-template-rows: repeat(3, 100px);
            gap: 5px;
            margin: 20px auto;
            width: fit-content;
        }}
        
        .cell {{
            background: #f3f4f6;
            border: 2px solid #d1d5db;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 3em;
            font-weight: bold;
            transition: all 0.3s;
        }}
        
        .cell.x {{
            color: #3b82f6;
        }}
        
        .cell.o {{
            color: #ef4444;
        }}
        
        .game-info {{
            text-align: center;
            margin-top: 20px;
            font-size: 1.2em;
        }}
        
        .winner {{
            background: linear-gradient(135deg, #10b981 0%, #059669 100%);
            color: white;
            padding: 15px;
            border-radius: 10px;
            margin-top: 15px;
            font-weight: bold;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 Neural Network Battle Arena 🤖</h1>
        
        <div class="stats-container">
            <div class="ai-card ai1">
                <h2>{ai1['name']}</h2>
                <div class="architecture">Architecture: {ai1['architecture']}</div>
                <div class="stat-row">
                    <span class="stat-label">Wins</span>
                    <span class="stat-value" style="color: #10b981;">{ai1['stats']['wins']}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Losses</span>
                    <span class="stat-value" style="color: #ef4444;">{ai1['stats']['losses']}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Draws</span>
                    <span class="stat-value" style="color: #6b7280;">{ai1['stats']['draws']}</span>
                </div>
                <div class="win-rate">
                    Win Rate: {(ai1['stats']['wins'] / sum(ai1['stats'].values()) * 100):.1f}%
                </div>
            </div>
            
            <div class="ai-card ai2">
                <h2>{ai2['name']}</h2>
                <div class="architecture">Architecture: {ai2['architecture']}</div>
                <div class="stat-row">
                    <span class="stat-label">Wins</span>
                    <span class="stat-value" style="color: #10b981;">{ai2['stats']['wins']}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Losses</span>
                    <span class="stat-value" style="color: #ef4444;">{ai2['stats']['losses']}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Draws</span>
                    <span class="stat-value" style="color: #6b7280;">{ai2['stats']['draws']}</span>
                </div>
                <div class="win-rate">
                    Win Rate: {(ai2['stats']['wins'] / sum(ai2['stats'].values()) * 100):.1f}%
                </div>
            </div>
        </div>
        
        <div class="chart-container">
            <h3>📊 Performance Over Time</h3>
            <canvas id="performanceChart"></canvas>
        </div>
        
        <div class="game-viewer">
            <h3 style="color: #667eea; margin-bottom: 20px;">🎮 Game Replay</h3>
            <div class="game-controls">
                <button onclick="prevGame()">⏮ Previous Game</button>
                <button onclick="prevMove()">⏪ Previous Move</button>
                <button onclick="nextMove()">⏩ Next Move</button>
                <button onclick="nextGame()">⏭ Next Game</button>
            </div>
            
            <div class="board" id="board">
                <div class="cell" id="cell0"></div>
                <div class="cell" id="cell1"></div>
                <div class="cell" id="cell2"></div>
                <div class="cell" id="cell3"></div>
                <div class="cell" id="cell4"></div>
                <div class="cell" id="cell5"></div>
                <div class="cell" id="cell6"></div>
                <div class="cell" id="cell7"></div>
                <div class="cell" id="cell8"></div>
            </div>
            
            <div class="game-info">
                <div id="gameNumber">Game 1 of {len(battles)}</div>
                <div id="moveNumber">Move 0</div>
                <div id="currentPlayer"></div>
                <div id="winner" class="winner" style="display: none;"></div>
            </div>
        </div>
    </div>
    
    <script>
        const battles = {json.dumps(battles)};
        const ai1Name = "{ai1['name']}";
        const ai2Name = "{ai2['name']}";
        
        let currentGame = 0;
        let currentMove = 0;
        
        // Performance chart
        const ctx = document.getElementById('performanceChart').getContext('2d');
        const chart = new Chart(ctx, {{
            type: 'line',
            data: {{
                labels: Array.from({{length: {len(battles)}}}, (_, i) => i + 1),
                datasets: [
                    {{
                        label: ai1Name + ' Wins',
                        data: {ai1_wins_over_time},
                        borderColor: '#3b82f6',
                        backgroundColor: 'rgba(59, 130, 246, 0.1)',
                        tension: 0.4
                    }},
                    {{
                        label: ai2Name + ' Wins',
                        data: {ai2_wins_over_time},
                        borderColor: '#ef4444',
                        backgroundColor: 'rgba(239, 68, 68, 0.1)',
                        tension: 0.4
                    }},
                    {{
                        label: 'Draws',
                        data: {draws_over_time},
                        borderColor: '#6b7280',
                        backgroundColor: 'rgba(107, 114, 128, 0.1)',
                        tension: 0.4
                    }}
                ]
            }},
            options: {{
                responsive: true,
                plugins: {{
                    legend: {{
                        position: 'top',
                    }},
                    title: {{
                        display: false
                    }}
                }},
                scales: {{
                    y: {{
                        beginAtZero: true
                    }}
                }}
            }}
        }});
        
        function displayBoard() {{
            const battle = battles[currentGame];
            const board = currentMove < battle.boards.length ? battle.boards[currentMove] : battle.boards[battle.boards.length - 1];
            
            for (let i = 0; i < 9; i++) {{
                const cell = document.getElementById('cell' + i);
                cell.className = 'cell';
                if (board[i] === 1) {{
                    cell.textContent = 'X';
                    cell.classList.add('x');
                }} else if (board[i] === -1) {{
                    cell.textContent = 'O';
                    cell.classList.add('o');
                }} else {{
                    cell.textContent = '';
                }}
            }}
            
            document.getElementById('gameNumber').textContent = `Game ${{currentGame + 1}} of ${{battles.length}}`;
            document.getElementById('moveNumber').textContent = `Move ${{currentMove}} of ${{battle.moves.length}}`;
            
            if (currentMove < battle.players.length) {{
                document.getElementById('currentPlayer').textContent = `Current: ${{battle.players[currentMove]}}`;
            }} else {{
                document.getElementById('currentPlayer').textContent = 'Game Over';
            }}
            
            const winnerDiv = document.getElementById('winner');
            if (currentMove >= battle.moves.length) {{
                winnerDiv.style.display = 'block';
                winnerDiv.textContent = `Winner: ${{battle.winner}}`;
            }} else {{
                winnerDiv.style.display = 'none';
            }}
        }}
        
        function nextMove() {{
            const battle = battles[currentGame];
            if (currentMove < battle.moves.length) {{
                currentMove++;
                displayBoard();
            }}
        }}
        
        function prevMove() {{
            if (currentMove > 0) {{
                currentMove--;
                displayBoard();
            }}
        }}
        
        function nextGame() {{
            if (currentGame < battles.length - 1) {{
                currentGame++;
                currentMove = 0;
                displayBoard();
            }}
        }}
        
        function prevGame() {{
            if (currentGame > 0) {{
                currentGame--;
                currentMove = 0;
                displayBoard();
            }}
        }}
        
        // Initialize
        displayBoard();
    </script>
</body>
</html>"""
    
    with open(output_file, 'w') as f:
        f.write(html_content)
    
    print(f"\n✓ Visualization generated: {output_file}")
    print(f"\nOpen {output_file} in your browser to view the battles!")

if __name__ == "__main__":
    if not os.path.exists('battle_data.json'):
        print("Error: battle_data.json not found!")
        print("Run 'python dual_ai_battle.py' first to generate battle data.")
    else:
        generate_html_visualization()
