import torch
import random
import numpy as np
from collections import deque
from snakegame_ai import SnakeGameAI, Direction, Point
from model import Linear_QNet, QTrainer

# Test the improved agent
def test_safety_features():
    print("Testing safety features...")
    
    # Create a simple test game
    game = SnakeGameAI()
    
    # Test the improved state representation
    from agent import Agent
    agent = Agent()
    
    # Get initial state
    state = agent.get_state(game)
    print(f"State shape: {state.shape}")
    print(f"State values: {state}")
    
    # Test safety check
    dangerous_action = [1, 0, 0]  # Straight
    safe_action = agent._safety_check(state, dangerous_action)
    print(f"Original action: {dangerous_action}")
    print(f"After safety check: {safe_action}")
    
    # Test a few moves
    for i in range(10):
        state = agent.get_state(game)
        action = agent.get_action(state)
        reward, done, score = game.play_step(action)
        print(f"Move {i+1}: Action={action}, Reward={reward}, Score={score}, Done={done}")
        if done:
            game.reset()
            break
    
    print("Safety features test completed!")

if __name__ == "__main__":
    test_safety_features() 