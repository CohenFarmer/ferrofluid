import numpy as np
import jax.numpy as jnp
import pygame
import jax
from functools import partial

key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)

M = 1
G = 0.1

def draw(screen, positions):
    pts = np.asarray(positions, dtype=int)
    for p in pts:
        pygame.draw.circle(screen, (100, 100, 100), (p[0], p[1]), 5)
    
@jax.jit
def step(positions, velocities):
    velocities = velocities.at[:, 1].add(G)         
    positions = positions + velocities    

    #broadcast, [100, 1, 2] and [1, 100, 2], creates, [100, 100, 2]
    #with distance of x and y
    diff = positions[:, None, :] - positions[None, :, :]

    #next dist, square each x, y, sum them, then sqrt them
    dist = jnp.sqrt(jnp.sum(diff**2, axis=2))
    dist = dist + jnp.eye(100) * 1e6

    hit = positions[:, 1] > 600                       
    positions = positions.at[:, 1].set(jnp.where(hit, 600.0, positions[:, 1]))   
    velocities = velocities.at[:, 1].set(jnp.where(hit, velocities[:, 1] * -0.9, velocities[:, 1]))
    return positions, velocities

def main():
    positions = jax.random.uniform(subkey, (100, 2)) * jnp.array([800, 600])
    velocities = jnp.zeros((100, 2))

    pygame.init()
    screen = pygame.display.set_mode((800, 600))
    clock = pygame.time.Clock()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
        positions, velocities = step(positions, velocities)
        screen.fill((0,0,0))
        draw(screen, positions)
        pygame.display.flip()
        dt = clock.tick(60) 

if __name__ == "__main__":
    main()
