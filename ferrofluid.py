import numpy as np
import jax.numpy as jnp
import pygame
import jax
from functools import partial

key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)

M = 1
G = 0.1
epsilon = 1.0
sigma = 10.0

def draw(screen, positions):
    pts = np.asarray(positions, dtype=int)
    for p in pts:
        pygame.draw.circle(screen, (100, 100, 100), (int(p[0]), int(p[1])), 1)
    
@jax.jit
def step(positions, velocities):
    #velocities = velocities.at[:, 1].add(G)         
    positions = positions + velocities    

    #broadcast, [100, 1, 2] and [1, 100, 2], creates, [100, 100, 2]
    #with distance of x and y
    diff = positions[:, None, :] - positions[None, :, :]

    #next dist, square each x, y, sum them, then sqrt them
    dist = jnp.sqrt(jnp.sum(diff**2, axis=2))
    n = positions.shape[0]
    dist = dist + jnp.eye(n) * 1e6
    dist = jnp.maximum(dist, 1.0)

    F = 24 * epsilon / dist * (2 * (sigma / dist)**12 - (sigma / dist)**6)
    F = jnp.clip(F, -100.0, 100.0)
    unit = diff / dist[:, :, None]
    Fvec = F[:, :, None] * unit
    netForce = jnp.sum(Fvec, axis = 1)

    velocities = velocities + netForce * 0.001
    velocities = velocities * 0.999

    hitx = (positions[:, 0] <= 0) | (positions[:, 0] >= 800)
    velocities = velocities.at[:, 0].set(jnp.where(hitx, velocities[:, 0] * -1, velocities[:, 0])) 

    hity = (positions[:, 1] <= 0) | (positions[:, 1] >= 600)
    velocities = velocities.at[:, 1].set(jnp.where(hity, velocities[:, 1] * -1, velocities[:, 1]))

    positions = jnp.clip(positions, jnp.array([0.0, 0.0]), jnp.array([800.0, 600.0]))

    return positions, velocities

def main():
    positions = jax.random.uniform(subkey, (1000, 2)) * jnp.array([800, 600])
    velocities = jnp.zeros((1000, 2))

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
