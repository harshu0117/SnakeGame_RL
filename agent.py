import torch
import random
import numpy as np
from collections import deque
from snakegame_ai import SnakeGameAI, Direction, Point
from model import Linear_QNet, QTrainer
from helper import plot

MAX_MEMORY = 100_000
BATCH_SIZE = 500  # Reduced batch size for more frequent updates
LR = 0.0005  # Reduced learning rate for more stable learning

class Agent:

    def __init__(self):
        self.n_games = 0
        self.epsilon = 0 # randomness
        self.gamma = 0.9 # discount rate
        self.memory = deque(maxlen=MAX_MEMORY) # popleft()
        self.model = Linear_QNet(14, 256, 3)  # Updated input size from 11 to 14
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)


    def get_state(self, game):
        head = game.snake[0]
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.x, head.y - 20)
        point_d = Point(head.x, head.y + 20)
        
        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Danger straight
            (dir_r and game.is_collision(point_r)) or 
            (dir_l and game.is_collision(point_l)) or 
            (dir_u and game.is_collision(point_u)) or 
            (dir_d and game.is_collision(point_d)),

            # Danger right
            (dir_u and game.is_collision(point_r)) or 
            (dir_d and game.is_collision(point_l)) or 
            (dir_l and game.is_collision(point_u)) or 
            (dir_r and game.is_collision(point_d)),

            # Danger left
            (dir_d and game.is_collision(point_r)) or 
            (dir_u and game.is_collision(point_l)) or 
            (dir_r and game.is_collision(point_u)) or 
            (dir_l and game.is_collision(point_d)),
            
            # Move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            
            # Food location 
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y,  # food down
            
            # Additional safety features
            # Check if moving in current direction would lead to a dead end
            self._is_dead_end(game, point_r) if dir_r else 
            self._is_dead_end(game, point_l) if dir_l else 
            self._is_dead_end(game, point_u) if dir_u else 
            self._is_dead_end(game, point_d),
            
            # Check if food is accessible (not blocked by snake body)
            self._is_food_accessible(game),
            
            # Snake length (normalized)
            len(game.snake) / 20.0  # Normalize to 0-1 range
            ]

        return np.array(state, dtype=float)

    def _is_dead_end(self, game, point):
        """Check if a point leads to a dead end (surrounded by snake body)"""
        if game.is_collision(point):
            return True
        
        # Check if the point is surrounded by snake body
        surrounding_points = [
            Point(point.x + 20, point.y),
            Point(point.x - 20, point.y),
            Point(point.x, point.y + 20),
            Point(point.x, point.y - 20)
        ]
        
        blocked_count = sum(1 for p in surrounding_points if game.is_collision(p))
        return blocked_count >= 3  # Consider dead end if 3+ sides are blocked

    def _is_food_accessible(self, game):
        """Check if food is accessible without hitting snake body"""
        head = game.snake[0]
        food = game.food
        
        # Simple check: if food is in same row/column and no snake body in between
        if head.x == food.x:  # Same column
            min_y, max_y = min(head.y, food.y), max(head.y, food.y)
            for segment in game.snake[1:]:  # Skip head
                if segment.x == head.x and min_y < segment.y < max_y:
                    return False
        elif head.y == food.y:  # Same row
            min_x, max_x = min(head.x, food.x), max(head.x, food.x)
            for segment in game.snake[1:]:  # Skip head
                if segment.y == head.y and min_x < segment.x < max_x:
                    return False
        return True

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done)) # popleft if MAX_MEMORY is reached

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE) # list of tuples
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)
        #for state, action, reward, nexrt_state, done in mini_sample:
        #    self.trainer.train_step(state, action, reward, next_state, done)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        # random moves: tradeoff exploration / exploitation
        # Improved epsilon decay with minimum exploration rate
        self.epsilon = max(20, 80 - self.n_games)  # Minimum 20% exploration
        final_move = [0,0,0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        # Safety check: override dangerous moves
        final_move = self._safety_check(state, final_move)
        
        return final_move

    def _safety_check(self, state, action):
        """Override dangerous moves to prevent immediate death"""
        # state[0] = danger straight, state[1] = danger right, state[2] = danger left
        
        # If moving straight is dangerous, try to turn
        if state[0] and action == [1, 0, 0]:  # Straight move but dangerous
            if not state[1]:  # Right is safe
                return [0, 1, 0]
            elif not state[2]:  # Left is safe
                return [0, 0, 1]
            # If both turns are dangerous, keep straight (less bad option)
        
        # If turning right is dangerous, try left
        if state[1] and action == [0, 1, 0]:  # Right turn but dangerous
            if not state[2]:  # Left is safe
                return [0, 0, 1]
            elif not state[0]:  # Straight is safe
                return [1, 0, 0]
        
        # If turning left is dangerous, try right
        if state[2] and action == [0, 0, 1]:  # Left turn but dangerous
            if not state[1]:  # Right is safe
                return [0, 1, 0]
            elif not state[0]:  # Straight is safe
                return [1, 0, 0]
        
        return action


def train():
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = Agent()
    game = SnakeGameAI()
    while True:
        # get old state
        state_old = agent.get_state(game)

        # get move
        final_move = agent.get_action(state_old)

        # perform move and get new state
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)

        # train short memory
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # remember
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            # train long memory, plot result
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                agent.model.save()

            print('Game', agent.n_games, 'Score', score, 'Record:', record)

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            plot(plot_scores, plot_mean_scores)


if __name__ == '__main__':
    train()