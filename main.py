import gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

# 1. Create a custom environment (or use a built-in one)
# For demonstration, we'll use a simple CartPole environment
# In a real project, this would be your custom environment definition

def create_cartpole_env():
    env = gym.make("CartPole-v1")
    return env

if __name__ == "__main__":
    # Create vectorized environment
    vec_env = make_vec_env(create_cartpole_env, n_envs=1)

    # 2. Define and train an RL agent
    # Using Proximal Policy Optimization (PPO) algorithm
    model = PPO("MlpPolicy", vec_env, verbose=1)
    print("Training PPO agent...")
    model.learn(total_timesteps=10000)
    print("Training complete.")

    # 3. Test the trained agent
    print("Testing trained agent...")
    obs = vec_env.reset()
    for i in range(1000):
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, dones, info = vec_env.step(action)
        vec_env.render("human")
        if dones:
            obs = vec_env.reset()

    vec_env.close()
    print("Agent testing complete.")

# This script demonstrates a basic setup for Reinforcement Learning.
# It includes:
# - Environment creation using OpenAI Gym.
# - Agent definition and training using Stable Baselines3 (PPO algorithm).
# - Basic testing loop for the trained agent.
#
# To run this:
# 1. Ensure you have the required packages installed (gym, stable-baselines3, tensorflow/pytorch).
# 2. Execute `python main.py`.
#
# Further development would involve:
# - Defining more complex custom environments.
# - Implementing different RL algorithms.
# - Hyperparameter tuning and advanced training strategies.
# - Integration with experiment tracking tools like MLflow or TensorBoard.
