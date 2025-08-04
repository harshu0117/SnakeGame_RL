# 🐍 Snake Game with Reinforcement Learning

A Python implementation of the classic Snake game using Deep Q-Learning (DQN) with PyTorch. The AI agent learns to play Snake through reinforcement learning, avoiding collisions and maximizing food collection.

![Snake Game RL](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)
![Pygame](https://img.shields.io/badge/Pygame-2.0+-green.svg)

## 🎯 Features

### Core Game Features
- **Classic Snake Gameplay**: Traditional snake mechanics with food collection and growth
- **Real-time Visualization**: Pygame-based graphical interface with score display
- **Collision Detection**: Boundary and self-collision detection
- **Dynamic Food Placement**: Random food spawning with collision avoidance

### AI/ML Features
- **Deep Q-Learning (DQN)**: Neural network-based Q-learning implementation
- **Enhanced State Representation**: 14-dimensional state space with safety features
- **Safety Mechanisms**: Automatic override of dangerous moves
- **Dead End Detection**: Intelligent pathfinding to avoid traps
- **Food Accessibility Analysis**: Determines if food is reachable without collision
- **Adaptive Exploration**: Epsilon-greedy strategy with minimum exploration rate

### Technical Improvements
- **Multi-layer Neural Network**: 3-layer architecture (256 → 128 → 3 neurons)
- **Improved Reward Structure**: Differentiated penalties for collisions vs timeouts
- **Memory Management**: Experience replay with 100,000 sample capacity
- **Stable Learning**: Optimized hyperparameters for better convergence

## 🏗️ Architecture

### Neural Network Structure
```
Input Layer (14 features) → Hidden Layer 1 (256 neurons) → Hidden Layer 2 (128 neurons) → Output Layer (3 actions)
```

### State Representation (14 features)
1. **Danger Detection** (3 features):
   - Danger straight ahead
   - Danger to the right
   - Danger to the left

2. **Direction Encoding** (4 features):
   - Current direction (LEFT, RIGHT, UP, DOWN)

3. **Food Location** (4 features):
   - Food position relative to snake head

4. **Safety Features** (3 features):
   - Dead end detection
   - Food accessibility check
   - Normalized snake length

### Action Space
- **Straight**: Continue in current direction
- **Right Turn**: Turn 90° clockwise
- **Left Turn**: Turn 90° counter-clockwise

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- PyTorch
- Pygame
- NumPy
- Matplotlib

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/harshu0117/SnakeGame_RL.git
   cd SnakeGame_RL
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the AI training**
   ```bash
   python agent.py
   ```

4. **Play manually** (optional)
   ```bash
   python snakegame_human.py
   ```

## 📊 Training Process

### Hyperparameters
- **Learning Rate**: 0.0005
- **Discount Factor (γ)**: 0.9
- **Batch Size**: 500
- **Memory Size**: 100,000
- **Minimum Exploration Rate**: 20%

### Reward Structure
- **Food Collection**: +10 points
- **Collision**: -10 points
- **Timeout**: -5 points
- **Regular Move**: -0.1 points (efficiency penalty)

### Training Features
- **Experience Replay**: Stores and samples from past experiences
- **Target Network**: Stable learning with separate target network
- **Epsilon Decay**: Exploration rate decreases with training progress
- **Model Checkpointing**: Saves best performing models automatically

## 🎮 Game Controls

### AI Mode
- The AI agent plays automatically
- Training progress is displayed in real-time
- Performance metrics are plotted after each game

### Human Mode
- **Arrow Keys**: Control snake direction
- **ESC**: Quit game
- **R**: Reset game

## 📈 Performance Metrics

The training process tracks:
- **Current Score**: Points in the current game
- **Record Score**: Highest score achieved
- **Average Score**: Mean score across all games
- **Learning Progress**: Visualized through matplotlib plots

![Training Progress](training.png)

*Live training visualization showing the AI agent learning to play Snake. The plot displays real-time score progression and learning curves.*

## 🔧 Technical Implementation

### Key Files
- `agent.py`: Main training script with DQN agent
- `snakegame_ai.py`: Game environment for AI training
- `snakegame_human.py`: Human-playable version
- `model.py`: Neural network architecture and training logic
- `helper.py`: Visualization and plotting utilities

### Safety Mechanisms
1. **Immediate Collision Prevention**: Overrides dangerous moves
2. **Dead End Detection**: Identifies trapped positions
3. **Path Validation**: Ensures food accessibility
4. **Timeout Protection**: Prevents infinite loops

## 🎯 Results

The AI agent typically achieves:
- **Initial Learning**: Basic collision avoidance within 50-100 games
- **Intermediate Performance**: Consistent scores of 5-10 within 200-500 games
- **Advanced Play**: Scores of 15+ with strategic pathfinding after 1000+ games

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### Development Setup
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

### Special Thanks
- **[Patrick Loeber](https://www.youtube.com/@patloeber)** - Original code implementation and tutorial
- **YouTube Channel**: [Patrick Loeber's AI/ML Tutorials](https://www.youtube.com/@patloeber)

The original implementation and tutorial were created by Patrick Loeber, whose excellent YouTube channel provides comprehensive guides on machine learning and AI projects. This project builds upon his foundational work with additional improvements and enhancements.

### Credits
- **Game Concept**: Classic Snake game
- **AI Implementation**: Deep Q-Learning with PyTorch
- **Graphics**: Pygame library
- **Visualization**: Matplotlib

## 📞 Contact

- **Repository**: [https://github.com/harshu0117/SnakeGame_RL](https://github.com/harshu0117/SnakeGame_RL)
- **Issues**: [GitHub Issues](https://github.com/harshu0117/SnakeGame_RL/issues)

---

⭐ **Star this repository if you found it helpful!**
