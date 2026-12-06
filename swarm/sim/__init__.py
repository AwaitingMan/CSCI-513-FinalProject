"""2.5D search-and-rescue swarm simulator (port of spikes/simulator/sim25d.py).

Kept import-free on purpose: `import swarm.sim` must never pull in swarm.sim.truth (ground truth),
because perception code may import public pieces such as swarm.sim.camera or swarm.sim.scenario.
Entry point: `python -m swarm.sim.run --seed 0 --size small --out runs/sim_demo`. See README.md.
"""
